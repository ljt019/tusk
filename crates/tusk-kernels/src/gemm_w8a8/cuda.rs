//! W8A8 GEMM with the dequantization fused into the epilogue:
//!   y[m, n] = bf16(float(sum_k x_q[m, k] * w_q[n, k]) * sx[m] * sw[n])
//! x_q [M, K] and w_q [N, K] are both K-contiguous 8-bit (INT8, or FP8 e4m3 on sm_89+), which is
//! exactly mma.sync's "row.col" operand layout, so tiles load with ldmatrix and no transposes.
//!
//! - mma.sync m16n8k32 (s8 x s8 -> s32, or e4m3 x e4m3 -> f32), Ampere-style: multi-stage cp.async
//!   pipeline over 64-byte K steps, XOR-swizzled shared memory so ldmatrix is bank-conflict free.
//! - Tile shapes are compile-time configurations (CTA BM x BN, warp WM x WN); `gemm_configs!`
//!   emits one kernel per configuration (`gemm_w8a8_{i8,f8}_c{ID}`), and the host
//!   (src/cuda/gemm_w8a8.rs) picks one per call.
//! - Every output element is accumulated by one thread over K in the same fixed order (32-wide
//!   mma steps, ascending) whatever the tile shape or M, so every configuration produces
//!   bit-identical results and none depends on the batch. For INT8 the int32 sum is exact and the
//!   epilogue matches the separate rescale pass bit for bit.
//! - FP8: the tensor cores accumulate e4m3 products with reduced internal precision, so each
//!   64-wide K step accumulates into a zeroed partial that is then added to an fp32 master
//!   accumulator with ordinary float adds (as cuBLASLt does without FAST_ACCUM). The interval is
//!   fixed, so the accumulation order is still independent of tile shape and M.

use crate::common::pack_bf2;
use cuda_device::async_copy::{cp_async_commit_group, cp_async_wait_group};
use cuda_device::shared::cvta_generic_to_shared_u32;
use cuda_device::wmma::{ldmatrix_x4_shared_u32, mma_m16n8k32_s32_s8};
use cuda_device::{DynamicSharedArray, kernel, launch_bounds, ptx_asm, thread};

/// FP8 promotion interval (bytes = elements of K); also the narrow stage width.
const BK: u32 = 64;

/// One tile configuration. Derived quantities are associated constants so they reach the
/// device compiler as literals.
pub trait Cfg {
    const BM: u32;
    const BN: u32;
    const WM: u32;
    const WN: u32;
    const STAGES: u32;
    /// Stage width in bytes of K (64 or 128).
    const BKS: u32;
    const WARPS_N: u32 = Self::BN / Self::WN;
    const THREADS: u32 = (Self::BM / Self::WM) * Self::WARPS_N * 32;
    const CHUNKS: u32 = Self::BKS / 16;
    const A_STAGE: u32 = Self::BM * Self::BKS;
    const B_STAGE: u32 = Self::BN * Self::BKS;
    const A_CHUNKS: u32 = Self::BM * Self::CHUNKS;
    const B_CHUNKS: u32 = Self::BN * Self::CHUNKS;
    const A_ITERS: u32 = Self::A_CHUNKS.div_ceil(Self::THREADS);
    const B_ITERS: u32 = Self::B_CHUNKS.div_ceil(Self::THREADS);
    const A_EVEN: bool = Self::A_CHUNKS % Self::THREADS == 0;
    const B_EVEN: bool = Self::B_CHUNKS % Self::THREADS == 0;
    const HALVES: u32 = Self::BKS / BK;
}

/// Accumulator element: exact int32 for INT8, fp32 for FP8.
pub trait Acc: Copy {
    const ZERO: Self;
    const FP8: bool;
    fn mma(c: [Self; 4], a: [u32; 4], b0: u32, b1: u32) -> [Self; 4];
    fn add(self, o: Self) -> Self;
    fn to_f32(self) -> f32;
}

impl Acc for i32 {
    const ZERO: Self = 0;
    const FP8: bool = false;
    #[inline(always)]
    fn mma(c: [i32; 4], a: [u32; 4], b0: u32, b1: u32) -> [i32; 4] {
        unsafe { mma_m16n8k32_s32_s8(c, a, [b0, b1]) }
    }
    #[inline(always)]
    fn add(self, o: Self) -> Self {
        self + o
    }
    #[inline(always)]
    fn to_f32(self) -> f32 {
        self as f32
    }
}

impl Acc for f32 {
    const ZERO: Self = 0.0;
    const FP8: bool = true;
    #[cfg(feature = "fp8")]
    #[inline(always)]
    fn mma(c: [f32; 4], a: [u32; 4], b0: u32, b1: u32) -> [f32; 4] {
        let (mut c0, mut c1, mut c2, mut c3) = (c[0], c[1], c[2], c[3]);
        unsafe {
            ptx_asm!(
                "mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};",
                inout("+f") c0,
                inout("+f") c1,
                inout("+f") c2,
                inout("+f") c3,
                in("r") a[0],
                in("r") a[1],
                in("r") a[2],
                in("r") a[3],
                in("r") b0,
                in("r") b1,
            );
        }
        [c0, c1, c2, c3]
    }
    #[cfg(not(feature = "fp8"))]
    #[inline(always)]
    fn mma(c: [f32; 4], _a: [u32; 4], _b0: u32, _b1: u32) -> [f32; 4] {
        unsafe { ptx_asm!("trap;") };
        c
    }
    #[inline(always)]
    fn add(self, o: Self) -> Self {
        self + o
    }
    #[inline(always)]
    fn to_f32(self) -> f32 {
        self
    }
}

/// `cp.async.cg` of 16 bytes into shared address `smem`; zero-fills when `!valid` (rows past M).
#[inline(always)]
unsafe fn cp_async16(smem: u32, gmem: *const i8, valid: bool) {
    let src_bytes: u32 = if valid { 16 } else { 0 };
    unsafe {
        ptx_asm!(
            "cp.async.cg.shared.global [%0], [%1], 16, %2;",
            in("r") smem,
            in("l") gmem as u64,
            in("r") src_bytes,
        );
    }
}

/// Byte offset of (row, 16-byte chunk) in a [rows, BKS-byte] stage: chunks are XOR-swizzled by
/// row so the 8 rows an ldmatrix reads land in 8 distinct bank groups.
#[inline(always)]
fn swz<C: Cfg>(row: u32, chunk: u32) -> u32 {
    if C::BKS == 64 {
        row * 64 + ((chunk ^ ((row >> 1) & 3)) << 4)
    } else {
        row * 128 + ((chunk ^ (row & 7)) << 4)
    }
}

/// `cp.async.wait_group STAGES - 2` (the count must be an immediate).
#[inline(always)]
unsafe fn wait_stages<C: Cfg>() {
    unsafe {
        match C::STAGES {
            3 => cp_async_wait_group(1),
            4 => cp_async_wait_group(2),
            6 => cp_async_wait_group(4),
            _ => cp_async_wait_group(6),
        }
    }
}

/// One kernel: `gemm_kernel!(name, config, accumulator type, MI, NI, THREADS)`. The body is
/// expanded inline (rather than a shared generic function) so `#[kernel]` sees its `#[unroll]`
/// loops and the whole thing compiles as one function with its accumulators in registers.
macro_rules! gemm_kernel {
    ($name:ident, $cfg:ty, $acc:ty, $mi:literal, $ni:literal, $threads:literal) => {
        #[kernel]
        #[launch_bounds($threads, 1)]
        pub unsafe fn $name(
            x: *const i8,
            sx: *const f32,
            w: *const i8,
            sw: *const f32,
            y: *mut u16,
            m: i32,
            n: i32,
            k: i32,
        ) {
            type C = $cfg;
            type A = $acc;
            const MI: usize = $mi;
            const NI: usize = $ni;
            let tid = thread::threadIdx_x();
            let lane = tid & 31;
            let warp = tid >> 5;
            let wm = warp / C::WARPS_N;
            let wn = warp % C::WARPS_N;
            // M-fastest rasterization: CTAs that run together share a weight tile.
            let m0 = thread::blockIdx_x() * C::BM;
            let n0 = thread::blockIdx_y() * C::BN;
            let k_tiles = (k as u32) / C::BKS;
            let kk64 = k as isize;

            let a_base =
                unsafe { cvta_generic_to_shared_u32(DynamicSharedArray::<u8, 128>::get_raw()) };
            let b_base = a_base + C::STAGES * C::A_STAGE;

            let mut acc = [[[A::ZERO; 4]; NI]; MI];

            let mut s = 0u32;
            #[unroll]
            while s < C::STAGES - 1 {
                if s < k_tiles {
                    // load_stage(s, s)
                    let k0 = s * C::BKS;
                    let mut r = 0u32;
                    #[unroll]
                    while r < C::A_ITERS {
                        let i = tid + r * C::THREADS;
                        if C::A_EVEN || i < C::A_CHUNKS {
                            let row = i / C::CHUNKS;
                            let chunk = i % C::CHUNKS;
                            let gm = m0 + row;
                            let valid = (gm as i32) < m;
                            let src = unsafe {
                                x.offset(
                                    (if valid { gm as isize } else { 0 }) * kk64
                                        + (k0 + chunk * 16) as isize,
                                )
                            };
                            unsafe {
                                cp_async16(
                                    a_base + s * C::A_STAGE + swz::<C>(row, chunk),
                                    src,
                                    valid,
                                )
                            };
                        }
                        r += 1;
                    }
                    let mut r = 0u32;
                    #[unroll]
                    while r < C::B_ITERS {
                        let i = tid + r * C::THREADS;
                        if C::B_EVEN || i < C::B_CHUNKS {
                            let row = i / C::CHUNKS;
                            let chunk = i % C::CHUNKS;
                            let src = unsafe {
                                w.offset((n0 + row) as isize * kk64 + (k0 + chunk * 16) as isize)
                            };
                            unsafe {
                                cp_async16(
                                    b_base + s * C::B_STAGE + swz::<C>(row, chunk),
                                    src,
                                    true,
                                )
                            };
                        }
                        r += 1;
                    }
                }
                unsafe { cp_async_commit_group() };
                s += 1;
            }

            let mut kt = 0u32;
            while kt < k_tiles {
                unsafe { wait_stages::<C>() };
                thread::sync_threads();
                // Refill the stage every warp finished reading in the previous iteration.
                let next = kt + C::STAGES - 1;
                if next < k_tiles {
                    let st = next % C::STAGES;
                    let k0 = next * C::BKS;
                    let mut r = 0u32;
                    #[unroll]
                    while r < C::A_ITERS {
                        let i = tid + r * C::THREADS;
                        if C::A_EVEN || i < C::A_CHUNKS {
                            let row = i / C::CHUNKS;
                            let chunk = i % C::CHUNKS;
                            let gm = m0 + row;
                            let valid = (gm as i32) < m;
                            let src = unsafe {
                                x.offset(
                                    (if valid { gm as isize } else { 0 }) * kk64
                                        + (k0 + chunk * 16) as isize,
                                )
                            };
                            unsafe {
                                cp_async16(
                                    a_base + st * C::A_STAGE + swz::<C>(row, chunk),
                                    src,
                                    valid,
                                )
                            };
                        }
                        r += 1;
                    }
                    let mut r = 0u32;
                    #[unroll]
                    while r < C::B_ITERS {
                        let i = tid + r * C::THREADS;
                        if C::B_EVEN || i < C::B_CHUNKS {
                            let row = i / C::CHUNKS;
                            let chunk = i % C::CHUNKS;
                            let src = unsafe {
                                w.offset((n0 + row) as isize * kk64 + (k0 + chunk * 16) as isize)
                            };
                            unsafe {
                                cp_async16(
                                    b_base + st * C::B_STAGE + swz::<C>(row, chunk),
                                    src,
                                    true,
                                )
                            };
                        }
                        r += 1;
                    }
                }
                unsafe { cp_async_commit_group() };

                let stage = kt % C::STAGES;
                let a_st = a_base + stage * C::A_STAGE;
                let b_st = b_base + stage * C::B_STAGE;
                let mut half = 0u32;
                #[unroll]
                while half < C::HALVES {
                    let mut part = [[[A::ZERO; 4]; NI]; MI];
                    if !A::FP8 {
                        part = acc;
                    }
                    // One 64-wide K step (chunks half*4 .. half*4+3 of the stage) into `part`.
                    let mut kk = 0u32;
                    #[unroll]
                    while kk < BK {
                        let c0 = half * 4 + (kk >> 4);
                        let mut a = [[0u32; 4]; MI];
                        let mut i = 0usize;
                        #[unroll]
                        while i < MI {
                            // x4: (rows 0-7, k 0-15), (rows 8-15, k 0-15), (rows 0-7, k 16-31), (rows 8-15, k 16-31)
                            let row =
                                wm * C::WM + (i as u32) * 16 + (lane & 7) + ((lane >> 3) & 1) * 8;
                            a[i] = unsafe {
                                ldmatrix_x4_shared_u32(a_st + swz::<C>(row, c0 + (lane >> 4)))
                            };
                            i += 1;
                        }
                        let mut b = [[0u32; 2]; NI];
                        let mut j = 0usize;
                        #[unroll]
                        while j < NI {
                            // x4: (n 0-7, k 0-15), (n 0-7, k 16-31), (n 8-15, k 0-15), (n 8-15, k 16-31)
                            let row = wn * C::WN + (j as u32) * 8 + (lane & 7) + (lane >> 4) * 8;
                            let r = unsafe {
                                ldmatrix_x4_shared_u32(b_st + swz::<C>(row, c0 + ((lane >> 3) & 1)))
                            };
                            b[j] = [r[0], r[1]];
                            b[j + 1] = [r[2], r[3]];
                            j += 2;
                        }
                        let mut i = 0usize;
                        #[unroll]
                        while i < MI {
                            let mut j = 0usize;
                            #[unroll]
                            while j < NI {
                                part[i][j] = A::mma(part[i][j], a[i], b[j][0], b[j][1]);
                                j += 1;
                            }
                            i += 1;
                        }
                        kk += 32;
                    }
                    if A::FP8 {
                        // Promote every 64 K whatever the stage width, so all configurations agree.
                        let mut i = 0usize;
                        #[unroll]
                        while i < MI {
                            let mut j = 0usize;
                            #[unroll]
                            while j < NI {
                                let mut e = 0usize;
                                #[unroll]
                                while e < 4 {
                                    acc[i][j][e] = acc[i][j][e].add(part[i][j][e]);
                                    e += 1;
                                }
                                j += 1;
                            }
                            i += 1;
                        }
                    } else {
                        acc = part;
                    }
                    half += 1;
                }
                kt += 1;
            }
            unsafe { cp_async_wait_group(0) };

            // Epilogue: y = bf16(float(acc) * sx[m] * sw[n]) -- the same expression as the rescale pass.
            let group = lane >> 2;
            let tid4 = lane & 3;
            let mut j = 0usize;
            #[unroll]
            while j < NI {
                let col = n0 + wn * C::WN + (j as u32) * 8 + tid4 * 2;
                let w0 = unsafe { *sw.add(col as usize) };
                let w1 = unsafe { *sw.add(col as usize + 1) };
                let mut i = 0usize;
                #[unroll]
                while i < MI {
                    let mut h = 0usize;
                    #[unroll]
                    while h < 2 {
                        let row = m0 + wm * C::WM + (i as u32) * 16 + group + (h as u32) * 8;
                        if (row as i32) < m {
                            let s = unsafe { *sx.add(row as usize) };
                            let out = pack_bf2(
                                acc[i][j][2 * h].to_f32() * s * w0,
                                acc[i][j][2 * h + 1].to_f32() * s * w1,
                            );
                            unsafe {
                                *(y.offset(row as isize * n as isize + col as isize) as *mut u32) =
                                    out
                            };
                        }
                        h += 1;
                    }
                    i += 1;
                }
                j += 1;
            }
        }
    };
}

/// Emits a configuration type and its INT8 (and, with `fp8`, FP8) kernels.
/// (config, i8 kernel, f8 kernel, BM, BN, WM, WN, STAGES, BKS, THREADS, MI, NI)
macro_rules! gemm_configs {
    ($( ($cfg:ident, $i8:ident, $f8:ident, $bm:literal, $bn:literal, $wm:literal, $wn:literal,
        $st:literal, $bks:literal, $threads:literal, $mi:literal, $ni:literal) ),* $(,)?) => {
        $(
            pub enum $cfg {}
            impl Cfg for $cfg {
                const BM: u32 = $bm;
                const BN: u32 = $bn;
                const WM: u32 = $wm;
                const WN: u32 = $wn;
                const STAGES: u32 = $st;
                const BKS: u32 = $bks;
            }
            const _: () = assert!(
                <$cfg as Cfg>::THREADS == $threads && $wm / 16 == $mi && $wn / 8 == $ni && $ni % 2 == 0
            );

            gemm_kernel!($i8, $cfg, i32, $mi, $ni, $threads);
            #[cfg(feature = "fp8")]
            gemm_kernel!($f8, $cfg, f32, $mi, $ni, $threads);
        )*
    };
}

// Keep in step with CONFIGS in src/cuda/gemm_w8a8.rs. All produce bit-identical results.
gemm_configs! {
    (C0, gemm_w8a8_i8_c0, gemm_w8a8_f8_c0, 64, 128, 64, 32, 4, 64, 128, 4, 4),
    (C1, gemm_w8a8_i8_c1, gemm_w8a8_f8_c1, 128, 128, 64, 32, 4, 64, 256, 4, 4),
    (C2, gemm_w8a8_i8_c2, gemm_w8a8_f8_c2, 128, 256, 64, 64, 3, 64, 256, 4, 8),
    (C3, gemm_w8a8_i8_c3, gemm_w8a8_f8_c3, 256, 128, 64, 64, 3, 64, 256, 4, 8),
    (C4, gemm_w8a8_i8_c4, gemm_w8a8_f8_c4, 128, 128, 64, 64, 4, 64, 128, 4, 8),
    (C5, gemm_w8a8_i8_c5, gemm_w8a8_f8_c5, 64, 64, 32, 32, 4, 64, 128, 2, 4),
    (C6, gemm_w8a8_i8_c6, gemm_w8a8_f8_c6, 32, 64, 32, 16, 4, 64, 128, 2, 2),
    (C7, gemm_w8a8_i8_c7, gemm_w8a8_f8_c7, 64, 256, 64, 64, 4, 64, 128, 4, 8),
    (C8, gemm_w8a8_i8_c8, gemm_w8a8_f8_c8, 32, 128, 32, 32, 4, 64, 128, 2, 4),
    (C9, gemm_w8a8_i8_c9, gemm_w8a8_f8_c9, 128, 64, 64, 32, 4, 64, 128, 4, 4),
    (C10, gemm_w8a8_i8_c10, gemm_w8a8_f8_c10, 64, 64, 32, 32, 4, 128, 128, 2, 4),
    (C11, gemm_w8a8_i8_c11, gemm_w8a8_f8_c11, 32, 64, 32, 16, 6, 128, 128, 2, 2),
    (C12, gemm_w8a8_i8_c12, gemm_w8a8_f8_c12, 64, 32, 32, 16, 6, 128, 128, 2, 2),
    (C13, gemm_w8a8_i8_c13, gemm_w8a8_f8_c13, 64, 128, 64, 32, 3, 128, 128, 4, 4),
    (C14, gemm_w8a8_i8_c14, gemm_w8a8_f8_c14, 128, 128, 64, 32, 3, 128, 256, 4, 4),
    (C15, gemm_w8a8_i8_c15, gemm_w8a8_f8_c15, 32, 32, 16, 16, 8, 128, 128, 1, 2),
    (C16, gemm_w8a8_i8_c16, gemm_w8a8_f8_c16, 256, 64, 64, 32, 4, 64, 256, 4, 4),
    (C17, gemm_w8a8_i8_c17, gemm_w8a8_f8_c17, 128, 64, 64, 32, 4, 128, 128, 4, 4),
}
