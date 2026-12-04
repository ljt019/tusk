//! Weight and activation quantization (per-row FP8; INT8 after a block-diagonal Hadamard
//! rotation) and the INT8/FP32 accumulator -> bf16 rescale used by the cuBLASLt GEMM path.

use crate::common::*;
use core::ptr::addr_of_mut;
use cuda_device::{DynamicSharedArray, SharedArray, kernel, launch_bounds, warp};

#[repr(C, align(16))]
#[derive(Clone, Copy)]
struct F4([f32; 4]);

/// 8 bf16 values from a 16-byte load, as f32.
#[inline(always)]
unsafe fn load8(p: *const u16) -> [f32; 8] {
    let r = unsafe { ld4(p) };
    [
        lo_bf(r[0]),
        hi_bf(r[0]),
        lo_bf(r[1]),
        hi_bf(r[1]),
        lo_bf(r[2]),
        hi_bf(r[2]),
        lo_bf(r[3]),
        hi_bf(r[3]),
    ]
}

#[inline(always)]
fn amax8(mut amax: f32, v: &[f32; 8]) -> f32 {
    let mut p = 0;
    while p < 4 {
        amax = fmaxf(amax, fmaxf(v[2 * p].abs(), v[2 * p + 1].abs()));
        p += 1;
    }
    amax
}

/// One e4m3 byte (`__nv_fp8_e4m3(v)`), for the scalar fallback paths.
#[inline(always)]
fn to_e4m3(v: f32) -> u8 {
    (to_e4m3x2(v, 0.0) & 0xff) as u8
}

/// Zeroes padding row `row` of an 8-bit [rows, k] matrix and its scale.
#[inline(always)]
unsafe fn zero_row(q: *mut u8, scales: *mut f32, row: i32, k: i32) {
    unsafe {
        if tid() == 0 {
            *scales.add(row as usize) = 0.0;
        }
        let q_row = q.add(row as usize * k as usize);
        if (k & 7) == 0 {
            let vec = k >> 3;
            let mut i = tid();
            while i < vec {
                st2(q_row.add(8 * i as usize), (0, 0));
                i += ntid();
            }
        } else {
            let mut i = tid();
            while i < k {
                *q_row.add(i as usize) = 0;
                i += ntid();
            }
        }
    }
}

/// Deterministic per-row FP8 weight quantization (qev/fp8.py:quantize_rows):
/// scale = max(amax|w|, 1e-12) / 448, q = e4m3(clamp(w / scale)). Grid N, block 256.
#[kernel]
pub unsafe fn quantize_rows_fp8_kernel(
    w: *const u16,
    q: *mut u8,
    scales: *mut f32,
    n: i32,
    k: i32,
) {
    static mut SMEM: SharedArray<f32, 32> = SharedArray::UNINIT;
    let row = bid_x();
    if row >= n {
        return;
    }
    unsafe {
        let smem = addr_of_mut!(SMEM) as *mut f32;
        let w_row = w.add(row as usize * k as usize);
        let mut amax = 0.0f32;
        if (k & 7) == 0 {
            let vec = k >> 3;
            let mut i = tid();
            while i < vec {
                amax = amax8(amax, &load8(w_row.add(8 * i as usize)));
                i += ntid();
            }
        } else {
            let mut i = tid();
            while i < k {
                amax = fmaxf(amax, bf(*w_row.add(i as usize)).abs());
                i += ntid();
            }
        }
        amax = block_max(amax, smem);
        let scale = fmaxf(amax, 1e-12) * (1.0 / FP8_E4M3_MAX);
        if tid() == 0 {
            *scales.add(row as usize) = scale;
        }
        let q_row = q.add(row as usize * k as usize);
        if (k & 7) == 0 {
            let vec = k >> 3;
            let mut i = tid();
            while i < vec {
                let f = load8(w_row.add(8 * i as usize));
                // Exact IEEE division `w / scale`, as qev/fp8.py:quantize_rows.
                let mut vals = [0.0f32; 8];
                let mut j = 0;
                while j < 8 {
                    vals[j] = f[j] / scale;
                    j += 1;
                }
                st2(
                    q_row.add(8 * i as usize),
                    quantize_pack8(QUANT_FP8, &vals, 1.0),
                );
                i += ntid();
            }
        } else {
            let mut i = tid();
            while i < k {
                let v = clamp(bf(*w_row.add(i as usize)) / scale, FP8_E4M3_MAX);
                *q_row.add(i as usize) = to_e4m3(v);
                i += ntid();
            }
        }
    }
}

/// Dynamic per-token FP8 activation quantization; padding rows [M, M_pad) are zeroed in place.
/// Grid M_pad, block 256.
#[kernel]
pub unsafe fn quantize_tokens_fp8_kernel(
    x: *const u16,
    xq: *mut u8,
    scales: *mut f32,
    m: i32,
    m_pad: i32,
    k: i32,
) {
    static mut SMEM: SharedArray<f32, 32> = SharedArray::UNINIT;
    let row = bid_x();
    if row >= m_pad {
        return;
    }
    unsafe {
        if row >= m {
            zero_row(xq, scales, row, k);
            return;
        }
        let smem = addr_of_mut!(SMEM) as *mut f32;
        let x_row = x.add(row as usize * k as usize);
        let q_row = xq.add(row as usize * k as usize);

        // Register-resident single pass for K <= 4096 (at most two 8-value groups per thread).
        if (k & 7) == 0 && k <= 4096 && ntid() == 256 {
            let vec = k >> 3;
            let mut reg = [[0.0f32; 8]; 2];
            let mut amax = 0.0f32;
            let mut u = 0;
            while u < 2 {
                let idx = tid() + u as i32 * 256;
                if idx < vec {
                    reg[u] = load8(x_row.add(8 * idx as usize));
                    amax = amax8(amax, &reg[u]);
                }
                u += 1;
            }
            amax = block_max(amax, smem);
            let scale = fmaxf(amax, 1e-12) * (1.0 / FP8_E4M3_MAX);
            let inv_scale = 1.0 / scale;
            if tid() == 0 {
                *scales.add(row as usize) = scale;
            }
            let mut u = 0;
            while u < 2 {
                let idx = tid() + u as i32 * 256;
                if idx < vec {
                    st2(
                        q_row.add(8 * idx as usize),
                        quantize_pack8(QUANT_FP8, &reg[u], inv_scale),
                    );
                }
                u += 1;
            }
            return;
        }

        let mut amax = 0.0f32;
        if (k & 7) == 0 {
            let vec = k >> 3;
            let mut i = tid();
            while i < vec {
                amax = amax8(amax, &load8(x_row.add(8 * i as usize)));
                i += ntid();
            }
        } else {
            let mut i = tid();
            while i < k {
                amax = fmaxf(amax, bf(*x_row.add(i as usize)).abs());
                i += ntid();
            }
        }
        amax = block_max(amax, smem);
        let scale = fmaxf(amax, 1e-12) * (1.0 / FP8_E4M3_MAX);
        let inv_scale = 1.0 / scale;
        if tid() == 0 {
            *scales.add(row as usize) = scale;
        }
        if (k & 7) == 0 {
            let vec = k >> 3;
            let mut i = tid();
            while i < vec {
                let vals = load8(x_row.add(8 * i as usize));
                st2(
                    q_row.add(8 * i as usize),
                    quantize_pack8(QUANT_FP8, &vals, inv_scale),
                );
                i += ntid();
            }
        } else {
            let mut i = tid();
            while i < k {
                let v = clamp(bf(*x_row.add(i as usize)) * inv_scale, FP8_E4M3_MAX);
                *q_row.add(i as usize) = to_e4m3(v);
                i += ntid();
            }
        }
    }
}

/// In-place fast Walsh-Hadamard transform of one block of `b` floats in shared memory.
#[inline(always)]
unsafe fn fwht_block_smem(row_buf: *mut f32, b: i32) {
    unsafe {
        let pairs = b >> 1;
        let mut h = 1;
        while h < b {
            let mut p = tid();
            while p < pairs {
                let a = ((p / h) * (2 * h) + (p % h)) as usize;
                let u = *row_buf.add(a);
                let v = *row_buf.add(a + h as usize);
                *row_buf.add(a) = u + v;
                *row_buf.add(a + h as usize) = u - v;
                p += ntid();
            }
            sync();
            h <<= 1;
        }
    }
}

/// INT8 after a Hadamard rotation (QuaRot-style), generic K: each row is multiplied by a
/// block-diagonal orthonormal Hadamard matrix (blocks of `block` along K), then quantized per
/// row. One block per row, staging one `block`-wide slice at a time in dynamic shared memory
/// (`block * 4` bytes, so any K works); fixed butterfly order, deterministic and batch-independent.
/// Padding rows `[m, m_pad)` are zeroed.
#[kernel]
pub unsafe fn hadamard_quantize_rows_int8_kernel(
    x: *const u16,
    q: *mut i8,
    scales: *mut f32,
    m: i32,
    m_pad: i32,
    k: i32,
    block: i32,
) {
    static mut RED: SharedArray<f32, 32> = SharedArray::UNINIT;
    let row = bid_x();
    if row >= m_pad {
        return;
    }
    unsafe {
        let row_buf: *mut f32 = DynamicSharedArray::<f32>::get();
        let red = addr_of_mut!(RED) as *mut f32;
        let q_row = q.add(row as usize * k as usize);
        if row >= m {
            if tid() == 0 {
                *scales.add(row as usize) = 0.0;
            }
            let mut i = tid();
            while i < k {
                *q_row.add(i as usize) = 0;
                i += ntid();
            }
            return;
        }
        let x_row = x.add(row as usize * k as usize);
        let b = block;
        let num_blocks = k / b;
        // 1/sqrt(B): exact when B is a power of four (1024 -> 1/32, 4096 -> 1/64).
        let norm = 1.0 / (b as f32).sqrt();

        // Pass 1: rotate each block in shared memory and collect the row-wide amax.
        let mut amax = 0.0f32;
        let mut blk = 0;
        while blk < num_blocks {
            let base = (blk * b) as usize;
            let mut i = tid();
            while i < b {
                *row_buf.add(i as usize) = bf(*x_row.add(base + i as usize));
                i += ntid();
            }
            sync();
            fwht_block_smem(row_buf, b);
            let mut i = tid();
            while i < b {
                amax = fmaxf(amax, (*row_buf.add(i as usize) * norm).abs());
                i += ntid();
            }
            if num_blocks > 1 {
                sync();
            }
            blk += 1;
        }
        amax = block_max(amax, red);
        let scale = fmaxf(amax, 1e-12) * (1.0 / INT8_MAX_F);
        let inv_scale = 1.0 / scale;
        if tid() == 0 {
            *scales.add(row as usize) = scale;
        }

        // Pass 2: quantize directly from row_buf if K == block, otherwise rotate & quantize per block.
        if num_blocks == 1 {
            let mut i = tid();
            while i < b {
                let v = clamp(*row_buf.add(i as usize) * norm * inv_scale, INT8_MAX_F);
                *q_row.add(i as usize) = f2i_rn(v) as i8;
                i += ntid();
            }
            return;
        }
        let mut blk = 0;
        while blk < num_blocks {
            let base = (blk * b) as usize;
            let mut i = tid();
            while i < b {
                *row_buf.add(i as usize) = bf(*x_row.add(base + i as usize));
                i += ntid();
            }
            sync();
            fwht_block_smem(row_buf, b);
            let mut i = tid();
            while i < b {
                let v = clamp(*row_buf.add(i as usize) * norm * inv_scale, INT8_MAX_F);
                *q_row.add(base + i as usize) = f2i_rn(v) as i8;
                i += ntid();
            }
            sync();
            blk += 1;
        }
    }
}

/// Fast path of the same rotation for K = NB * 4096 (every elephant-1 GEMM input), 256 threads
/// per row. Per 4096-block each thread loads 16 consecutive values and runs the butterfly stages
/// over index bits 0-3 in registers and bits 4-8 with warp shuffles; one transpose through padded
/// (bank-conflict-free) shared memory then gives each thread two groups of 8 values 512 apart, so
/// bits 9-11 also run in registers. Same stages, order and operations as the generic kernel:
/// bit-identical to it.
macro_rules! hadamard4096_kernel {
    ($name:ident, $nb:literal) => {
        #[kernel]
        #[launch_bounds(256)]
        pub unsafe fn $name(x: *const u16, q: *mut i8, scales: *mut f32, m: i32, m_pad: i32) {
            const NB: usize = $nb;
            const K: usize = NB * 4096;
            // Index i stored at i + i/32 (no bank conflicts).
            static mut XBUF: SharedArray<f32, { 4096 + 128 }> = SharedArray::UNINIT;
            static mut RED: SharedArray<f32, 32> = SharedArray::UNINIT;
            let row = bid_x();
            if row >= m_pad {
                return;
            }
            let t = tid() as usize;
            unsafe {
                let xbuf = addr_of_mut!(XBUF) as *mut f32;
                let red = addr_of_mut!(RED) as *mut f32;
                let q_row = q.add(row as usize * K);
                if row >= m {
                    if t == 0 {
                        *scales.add(row as usize) = 0.0;
                    }
                    #[unroll]
                    for nb in 0..NB {
                        *(q_row.add(nb * 4096) as *mut U4).add(t) = U4([0; 4]);
                    }
                    return;
                }
                let lane = (t & 31) as u32;
                let x_row = x.add(row as usize * K);
                // After the transpose: out[nb][g * 8 + j] holds element (t + 256 g) + 512 j of block nb.
                let mut out = [[0.0f32; 16]; NB];
                #[unroll]
                for nb in 0..NB {
                    let mut v = [0.0f32; 16];
                    let src = x_row.add(nb * 4096 + t * 16);
                    #[unroll]
                    for half in 0..2 {
                        let raw = ld4(src.add(half * 8));
                        #[unroll]
                        for p in 0..4 {
                            v[half * 8 + 2 * p] = lo_bf(raw[p]);
                            v[half * 8 + 2 * p + 1] = hi_bf(raw[p]);
                        }
                    }
                    // Index bits 0-3: within the thread.
                    #[unroll]
                    for s in 0..4 {
                        let h = 1usize << s;
                        #[unroll]
                        for j in 0..16 {
                            if (j & h) == 0 {
                                let a = v[j];
                                let b = v[j + h];
                                v[j] = a + b;
                                v[j + h] = a - b;
                            }
                        }
                    }
                    // Index bits 4-8: lane bits 0-4. The lower element of a pair keeps a + b,
                    // the upper a - b.
                    #[unroll]
                    for s in 0..5 {
                        let mm = 1u32 << s;
                        #[unroll]
                        for j in 0..16 {
                            let other = warp::shuffle_xor_f32(v[j], mm);
                            v[j] = if (lane & mm) != 0 {
                                other - v[j]
                            } else {
                                v[j] + other
                            };
                        }
                    }
                    // Transpose through shared memory (the previous block's reads must finish first).
                    if nb > 0 {
                        sync();
                    }
                    #[unroll]
                    for j in 0..16 {
                        let i = t * 16 + j;
                        *xbuf.add(i + (i >> 5)) = v[j];
                    }
                    sync();
                    #[unroll]
                    for g in 0..2 {
                        #[unroll]
                        for j in 0..8 {
                            let i = t + 256 * g + 512 * j;
                            out[nb][g * 8 + j] = *xbuf.add(i + (i >> 5));
                        }
                        // Index bits 9-11: bits 0-2 of j, now within the thread.
                        #[unroll]
                        for s in 0..3 {
                            let h = 1usize << s;
                            #[unroll]
                            for j in 0..8 {
                                if (j & h) == 0 {
                                    let a = out[nb][g * 8 + j];
                                    let b = out[nb][g * 8 + j + h];
                                    out[nb][g * 8 + j] = a + b;
                                    out[nb][g * 8 + j + h] = a - b;
                                }
                            }
                        }
                    }
                }

                const NORM: f32 = 1.0 / 64.0; // 1/sqrt(4096), exact
                let mut amax = 0.0f32;
                #[unroll]
                for nb in 0..NB {
                    #[unroll]
                    for j in 0..16 {
                        amax = fmaxf(amax, (out[nb][j] * NORM).abs());
                    }
                }
                amax = block_max(amax, red);
                let scale = fmaxf(amax, 1e-12) * (1.0 / INT8_MAX_F);
                let inv_scale = 1.0 / scale;
                if t == 0 {
                    *scales.add(row as usize) = scale;
                }
                #[unroll]
                for nb in 0..NB {
                    #[unroll]
                    for g in 0..2 {
                        #[unroll]
                        for j in 0..8 {
                            let val = clamp(out[nb][g * 8 + j] * NORM * inv_scale, INT8_MAX_F);
                            *q_row.add(nb * 4096 + t + 256 * g + 512 * j) = f2i_rn(val) as i8;
                        }
                    }
                }
            }
        }
    };
}

hadamard4096_kernel!(hadamard4096x1_quantize_rows_int8_kernel, 1);
hadamard4096_kernel!(hadamard4096x2_quantize_rows_int8_kernel, 2);
hadamard4096_kernel!(hadamard4096x3_quantize_rows_int8_kernel, 3);

/// Fast path for K = NB * 2048 (`joey-1` K=2048/6144, `mammoth-1` K=6144), 256 threads per row
/// (8 elements per thread, bit-identical to the generic kernel).
macro_rules! hadamard2048_kernel {
    ($name:ident, $nb:literal) => {
        #[kernel]
        #[launch_bounds(256)]
        pub unsafe fn $name(x: *const u16, q: *mut i8, scales: *mut f32, m: i32, m_pad: i32) {
            const NB: usize = $nb;
            const K: usize = NB * 2048;
            static mut XBUF: SharedArray<f32, { 2048 + 64 }> = SharedArray::UNINIT;
            static mut RED: SharedArray<f32, 32> = SharedArray::UNINIT;
            let row = bid_x();
            if row >= m_pad {
                return;
            }
            let t = tid() as usize;
            unsafe {
                let xbuf = addr_of_mut!(XBUF) as *mut f32;
                let red = addr_of_mut!(RED) as *mut f32;
                let q_row = q.add(row as usize * K);
                if row >= m {
                    if t == 0 {
                        *scales.add(row as usize) = 0.0;
                    }
                    #[unroll]
                    for nb in 0..NB {
                        *(q_row.add(nb * 2048) as *mut U2).add(t) = U2([0; 2]);
                    }
                    return;
                }
                let lane = (t & 31) as u32;
                let x_row = x.add(row as usize * K);
                let mut out = [[0.0f32; 8]; NB];
                #[unroll]
                for nb in 0..NB {
                    let mut v = load8(x_row.add(nb * 2048 + t * 8));
                    // Index bits 0-2: within thread.
                    #[unroll]
                    for s in 0..3 {
                        let h = 1usize << s;
                        #[unroll]
                        for j in 0..8 {
                            if (j & h) == 0 {
                                let a = v[j];
                                let b = v[j + h];
                                v[j] = a + b;
                                v[j + h] = a - b;
                            }
                        }
                    }
                    // Index bits 3-7: lane bits 0-4 via warp shuffles.
                    #[unroll]
                    for s in 0..5 {
                        let mm = 1u32 << s;
                        #[unroll]
                        for j in 0..8 {
                            let other = warp::shuffle_xor_f32(v[j], mm);
                            v[j] = if (lane & mm) != 0 {
                                other - v[j]
                            } else {
                                v[j] + other
                            };
                        }
                    }
                    if nb > 0 {
                        sync();
                    }
                    #[unroll]
                    for j in 0..8 {
                        let i = t * 8 + j;
                        *xbuf.add(i + (i >> 5)) = v[j];
                    }
                    sync();
                    #[unroll]
                    for j in 0..8 {
                        let i = t + 256 * j;
                        out[nb][j] = *xbuf.add(i + (i >> 5));
                    }
                    // Index bits 8-10: bits 0-2 of j, within thread.
                    #[unroll]
                    for s in 0..3 {
                        let h = 1usize << s;
                        #[unroll]
                        for j in 0..8 {
                            if (j & h) == 0 {
                                let a = out[nb][j];
                                let b = out[nb][j + h];
                                out[nb][j] = a + b;
                                out[nb][j + h] = a - b;
                            }
                        }
                    }
                }

                let norm = 1.0f32 / (2048.0f32).sqrt();
                let mut amax = 0.0f32;
                #[unroll]
                for nb in 0..NB {
                    #[unroll]
                    for j in 0..8 {
                        amax = fmaxf(amax, (out[nb][j] * norm).abs());
                    }
                }
                amax = block_max(amax, red);
                let scale = fmaxf(amax, 1e-12) * (1.0 / INT8_MAX_F);
                let inv_scale = 1.0 / scale;
                if t == 0 {
                    *scales.add(row as usize) = scale;
                }
                #[unroll]
                for nb in 0..NB {
                    #[unroll]
                    for j in 0..8 {
                        let val = clamp(out[nb][j] * norm * inv_scale, INT8_MAX_F);
                        *q_row.add(nb * 2048 + t + 256 * j) = f2i_rn(val) as i8;
                    }
                }
            }
        }
    };
}

hadamard2048_kernel!(hadamard2048x1_quantize_rows_int8_kernel, 1);
hadamard2048_kernel!(hadamard2048x3_quantize_rows_int8_kernel, 3);

/// Requests full unrolling of the enclosing loop inside non-`#[kernel]` helper functions.
macro_rules! unroll_helper {
    () => {
        ::cuda_device::thread::__unroll_config(const { ::cuda_device::thread::__unroll_factor(0) });
    };
}

/// Rotates one 1024-element block with 128 threads (8 values/thread). Output `out[g * 4 + k]`
/// holds element `t + 128 * g + 256 * k` (`g in 0..2`, `k in 0..4`).
#[inline(always)]
unsafe fn hadamard1024_block(
    src: *const u16,
    xbuf: *mut f32,
    t: usize,
    lane: u32,
    pre_sync: bool,
) -> [f32; 8] {
    unsafe {
        let mut v = load8(src.add(t * 8));
        // Index bits 0-2: within thread.
        for s in 0..3 {
            unroll_helper!();
            let h = 1usize << s;
            for j in 0..8 {
                unroll_helper!();
                if (j & h) == 0 {
                    let a = v[j];
                    let b = v[j + h];
                    v[j] = a + b;
                    v[j + h] = a - b;
                }
            }
        }
        // Index bits 3-7: lane bits 0-4 via warp shuffles.
        for s in 0..5 {
            unroll_helper!();
            let mm = 1u32 << s;
            for j in 0..8 {
                unroll_helper!();
                let other = warp::shuffle_xor_f32(v[j], mm);
                v[j] = if (lane & mm) != 0 {
                    other - v[j]
                } else {
                    v[j] + other
                };
            }
        }
        if pre_sync {
            sync();
        }
        for j in 0..8 {
            unroll_helper!();
            let i = t * 8 + j;
            *xbuf.add(i + (i >> 5)) = v[j];
        }
        sync();
        let mut out = [0.0f32; 8];
        for g in 0..2 {
            unroll_helper!();
            for k in 0..4 {
                unroll_helper!();
                let i = t + 128 * g + 256 * k;
                out[g * 4 + k] = *xbuf.add(i + (i >> 5));
            }
            // Index bits 8-9: bits 0-1 of k, within thread.
            for s in 0..2 {
                unroll_helper!();
                let h = 1usize << s;
                for k in 0..4 {
                    unroll_helper!();
                    if (k & h) == 0 {
                        let a = out[g * 4 + k];
                        let b = out[g * 4 + k + h];
                        out[g * 4 + k] = a + b;
                        out[g * 4 + k + h] = a - b;
                    }
                }
            }
        }
        out
    }
}

/// Fast single-pass path for K = 5120 (`mammoth-1` hidden_size = 5 * 1024), 128 threads per row.
#[kernel]
#[launch_bounds(128)]
pub unsafe fn hadamard1024x5_quantize_rows_int8_kernel(
    x: *const u16,
    q: *mut i8,
    scales: *mut f32,
    m: i32,
    m_pad: i32,
) {
    const NB: usize = 5;
    const K: usize = NB * 1024;
    static mut XBUF: SharedArray<f32, { 1024 + 32 }> = SharedArray::UNINIT;
    static mut RED: SharedArray<f32, 32> = SharedArray::UNINIT;
    let row = bid_x();
    if row >= m_pad {
        return;
    }
    let t = tid() as usize;
    unsafe {
        let xbuf = addr_of_mut!(XBUF) as *mut f32;
        let red = addr_of_mut!(RED) as *mut f32;
        let q_row = q.add(row as usize * K);
        if row >= m {
            if t == 0 {
                *scales.add(row as usize) = 0.0;
            }
            #[unroll]
            for nb in 0..NB {
                *(q_row.add(nb * 1024) as *mut U2).add(t) = U2([0; 2]);
            }
            return;
        }
        let lane = (t & 31) as u32;
        let x_row = x.add(row as usize * K);
        let mut out = [[0.0f32; 8]; NB];
        #[unroll]
        for nb in 0..NB {
            out[nb] = hadamard1024_block(x_row.add(nb * 1024), xbuf, t, lane, nb > 0);
        }
        const NORM: f32 = 1.0 / 32.0; // 1/sqrt(1024), exact
        let mut amax = 0.0f32;
        #[unroll]
        for nb in 0..NB {
            #[unroll]
            for j in 0..8 {
                amax = fmaxf(amax, (out[nb][j] * NORM).abs());
            }
        }
        amax = block_max(amax, red);
        let scale = fmaxf(amax, 1e-12) * (1.0 / INT8_MAX_F);
        let inv_scale = 1.0 / scale;
        if t == 0 {
            *scales.add(row as usize) = scale;
        }
        #[unroll]
        for nb in 0..NB {
            #[unroll]
            for g in 0..2 {
                #[unroll]
                for k in 0..4 {
                    let val = clamp(out[nb][g * 4 + k] * NORM * inv_scale, INT8_MAX_F);
                    *q_row.add(nb * 1024 + t + 128 * g + 256 * k) = f2i_rn(val) as i8;
                }
            }
        }
    }
}

/// Fast 2-pass L1-cached path for arbitrary K = nb_blocks * 1024 (`mammoth-1` inter=17408 = 17*1024),
/// 128 threads per row, 4.2 KiB smem. Bit-identical to the generic kernel.
#[kernel]
#[launch_bounds(128)]
pub unsafe fn hadamard1024_multi_quantize_rows_int8_kernel(
    x: *const u16,
    q: *mut i8,
    scales: *mut f32,
    m: i32,
    m_pad: i32,
    nb_blocks: i32,
) {
    static mut XBUF: SharedArray<f32, { 1024 + 32 }> = SharedArray::UNINIT;
    static mut RED: SharedArray<f32, 32> = SharedArray::UNINIT;
    let row = bid_x();
    if row >= m_pad {
        return;
    }
    let t = tid() as usize;
    let nbs = nb_blocks as usize;
    let k_tot = nbs * 1024;
    unsafe {
        let xbuf = addr_of_mut!(XBUF) as *mut f32;
        let red = addr_of_mut!(RED) as *mut f32;
        let q_row = q.add(row as usize * k_tot);
        if row >= m {
            if t == 0 {
                *scales.add(row as usize) = 0.0;
            }
            let mut nb = 0usize;
            while nb < nbs {
                *(q_row.add(nb * 1024) as *mut U2).add(t) = U2([0; 2]);
                nb += 1;
            }
            return;
        }
        let lane = (t & 31) as u32;
        let x_row = x.add(row as usize * k_tot);
        const NORM: f32 = 1.0 / 32.0; // 1/sqrt(1024), exact
        let mut amax = 0.0f32;
        let mut nb = 0usize;
        while nb < nbs {
            let out = hadamard1024_block(x_row.add(nb * 1024), xbuf, t, lane, nb > 0);
            #[unroll]
            for j in 0..8 {
                amax = fmaxf(amax, (out[j] * NORM).abs());
            }
            nb += 1;
        }
        amax = block_max(amax, red);
        let scale = fmaxf(amax, 1e-12) * (1.0 / INT8_MAX_F);
        let inv_scale = 1.0 / scale;
        if t == 0 {
            *scales.add(row as usize) = scale;
        }
        let mut nb = 0usize;
        while nb < nbs {
            let out = hadamard1024_block(x_row.add(nb * 1024), xbuf, t, lane, nb > 0);
            #[unroll]
            for g in 0..2 {
                #[unroll]
                for k in 0..4 {
                    let val = clamp(out[g * 4 + k] * NORM * inv_scale, INT8_MAX_F);
                    *q_row.add(nb * 1024 + t + 128 * g + 256 * k) = f2i_rn(val) as i8;
                }
            }
            nb += 1;
        }
    }
}

/// C[m, n] -> bf16(float(C) * sx[m] * sw[n]), 4 columns per thread. Grid (M, ceil(N/4/256)),
/// block 256. `acc` is i32 (`ACC_I32`) or f32.
macro_rules! dequant_vec4_kernel {
    ($name:ident, $acc:ty) => {
        #[kernel]
        pub unsafe fn $name(
            acc: *const $acc,
            sx: *const f32,
            sw: *const f32,
            out: *mut u16,
            m: i32,
            n: i32,
        ) {
            let mm = bid_x();
            let n4 = bid_y() * ntid() + tid();
            let n_vec = n >> 2;
            if mm >= m || n4 >= n_vec {
                return;
            }
            unsafe {
                let s_m = *sx.add(mm as usize);
                let w4 = (*(sw as *const F4).add(n4 as usize)).0;
                let base4 = mm as usize * n_vec as usize + n4 as usize;
                let a4 = *(acc as *const [$acc; 4] as *const U4).add(base4);
                let a: [$acc; 4] = core::mem::transmute(a4.0);
                let p0 = pack_bf2(a[0] as f32 * s_m * w4[0], a[1] as f32 * s_m * w4[1]);
                let p1 = pack_bf2(a[2] as f32 * s_m * w4[2], a[3] as f32 * s_m * w4[3]);
                *(out as *mut U2).add(base4) = U2([p0, p1]);
            }
        }
    };
}

/// Scalar fallback of the rescale for N % 4 != 0. Grid (M, ceil(N/256)), block 256.
macro_rules! dequant_scalar_kernel {
    ($name:ident, $acc:ty) => {
        #[kernel]
        pub unsafe fn $name(
            acc: *const $acc,
            sx: *const f32,
            sw: *const f32,
            out: *mut u16,
            m: i32,
            n: i32,
        ) {
            let mm = bid_x();
            let nn = bid_y() * ntid() + tid();
            if mm >= m || nn >= n {
                return;
            }
            unsafe {
                let idx = mm as usize * n as usize + nn as usize;
                *out.add(idx) =
                    to_bf(*acc.add(idx) as f32 * *sx.add(mm as usize) * *sw.add(nn as usize));
            }
        }
    };
}

dequant_vec4_kernel!(dequant_i32_to_bf16_vec4_kernel, i32);
dequant_vec4_kernel!(dequant_f32_to_bf16_vec4_kernel, f32);
dequant_scalar_kernel!(dequant_i32_to_bf16_scalar_kernel, i32);
dequant_scalar_kernel!(dequant_f32_to_bf16_scalar_kernel, f32);
