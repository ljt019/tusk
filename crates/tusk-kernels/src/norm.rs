//! Normalization kernels: zero-centered RMSNorm (+ residual add, + per-token FP8/INT8
//! quantization), gated RMSNorm, LayerNorm, and the bf16 add / bias-add helpers.

use crate::common::*;
use core::ptr::addr_of_mut;
use cuda_device::{SharedArray, kernel};

/// Zeroes padding row `row` (in `[M, M_pad)`) of a quantized output and its scale.
#[inline(always)]
pub unsafe fn zero_pad_row(out_q: *mut u8, out_scales: *mut f32, row: i32, h: i32) {
    unsafe {
        if tid() == 0 {
            *out_scales.add(row as usize) = 0.0;
        }
        let q_row = out_q.add(row as usize * h as usize);
        if (h & 7) == 0 {
            let vec = h >> 3;
            let mut i = tid();
            while i < vec {
                st2(q_row.add(8 * i as usize), (0, 0));
                i += ntid();
            }
        } else {
            let mut i = tid();
            while i < h {
                *q_row.add(i as usize) = 0;
                i += ntid();
            }
        }
    }
}

/// Unpacks 8 bf16 values (one 16-byte vector) to f32.
#[inline(always)]
pub fn unpack8(v: [u32; 4]) -> [f32; 8] {
    [
        lo_bf(v[0]),
        hi_bf(v[0]),
        lo_bf(v[1]),
        hi_bf(v[1]),
        lo_bf(v[2]),
        hi_bf(v[2]),
        lo_bf(v[3]),
        hi_bf(v[3]),
    ]
}

/// Stores one quantized value (FP8 e4m3 or INT8) of `y * inv_scale`, clamped to the range.
#[inline(always)]
pub unsafe fn store_q1(mode: i32, q_row: *mut u8, i: i32, y: f32, inv_scale: f32) {
    unsafe {
        if mode == QUANT_FP8 {
            let v = clamp(y * inv_scale, FP8_E4M3_MAX);
            *q_row.add(i as usize) = (to_e4m3x2(v, 0.0) & 0xff) as u8;
        } else {
            let v = clamp(y * inv_scale, INT8_MAX_F);
            *q_row.add(i as usize) = f2i_rn(v) as i8 as u8;
        }
    }
}

/// out = bf16((x * rsqrt(mean(x^2) + eps)) * (1 + w)), with optional fused residual add
/// (`residual += delta` in place) and per-token quantization; also zeroes padding rows
/// [M, M_pad) of the quantized output. Grid M_pad, block 256.
#[kernel]
pub unsafe fn rmsnorm_zc_fused_kernel(
    residual: *mut u16,
    delta: *const u16,
    weight: *const u16,
    out_bf16: *mut u16,
    out_q: *mut u8,
    out_scales: *mut f32,
    m: i32,
    m_pad: i32,
    h: i32,
    eps: f32,
    quant_mode: i32,
) {
    static mut SMEM: SharedArray<f32, 32> = SharedArray::UNINIT;
    let row = bid_x();
    if row >= m_pad {
        return;
    }
    unsafe {
        if row >= m {
            if quant_mode != QUANT_BF16 {
                zero_pad_row(out_q, out_scales, row, h);
            }
            return;
        }
        let smem = addr_of_mut!(SMEM) as *mut f32;
        let roff = row as usize * h as usize;
        let r_row = residual.add(roff);
        let d_row = if delta.is_null() {
            core::ptr::null()
        } else {
            delta.add(roff)
        };
        let o_row = if out_bf16.is_null() {
            core::ptr::null_mut()
        } else {
            out_bf16.add(roff)
        };

        // Single-pass register-resident path (H <= 6144, 256 threads -> up to 24 values each).
        if (h & 7) == 0 && h <= 6144 && ntid() == 256 {
            let vec = h >> 3;
            let mut x_reg = [[0.0f32; 8]; 3];
            let mut sum_sq = 0.0f32;
            let mut u = 0;
            #[unroll]
            while u < 3 {
                let idx = tid() + u * 256;
                if idx < vec {
                    let mut rv = ld4(r_row.add(8 * idx as usize));
                    if !d_row.is_null() {
                        let dv = ld4(d_row.add(8 * idx as usize));
                        let mut p = 0;
                        #[unroll]
                        while p < 4 {
                            let s2 =
                                pack_bf2(lo_bf(rv[p]) + lo_bf(dv[p]), hi_bf(rv[p]) + hi_bf(dv[p]));
                            rv[p] = s2;
                            let (fx, fy) = (lo_bf(s2), hi_bf(s2));
                            x_reg[u as usize][2 * p] = fx;
                            x_reg[u as usize][2 * p + 1] = fy;
                            sum_sq += fx * fx + fy * fy;
                            p += 1;
                        }
                        st4(r_row.add(8 * idx as usize), rv);
                    } else {
                        let mut p = 0;
                        #[unroll]
                        while p < 4 {
                            let (fx, fy) = (lo_bf(rv[p]), hi_bf(rv[p]));
                            x_reg[u as usize][2 * p] = fx;
                            x_reg[u as usize][2 * p + 1] = fy;
                            sum_sq += fx * fx + fy * fy;
                            p += 1;
                        }
                    }
                }
                u += 1;
            }

            let inv_rms = rsqrtf(block_sum(sum_sq, smem) / h as f32 + eps);

            let mut amax = 0.0f32;
            let mut u = 0;
            #[unroll]
            while u < 3 {
                let idx = tid() + u * 256;
                if idx < vec {
                    let wv = ld4(weight.add(8 * idx as usize));
                    let mut ov = [0u32; 4];
                    let mut p = 0;
                    #[unroll]
                    while p < 4 {
                        let y0 = (x_reg[u as usize][2 * p] * inv_rms) * (1.0 + lo_bf(wv[p]));
                        let y1 = (x_reg[u as usize][2 * p + 1] * inv_rms) * (1.0 + hi_bf(wv[p]));
                        let y2 = pack_bf2(y0, y1);
                        ov[p] = y2;
                        if quant_mode != QUANT_BF16 {
                            let (fx, fy) = (lo_bf(y2), hi_bf(y2));
                            x_reg[u as usize][2 * p] = fx;
                            x_reg[u as usize][2 * p + 1] = fy;
                            amax = fmaxf(amax, fmaxf(fx.abs(), fy.abs()));
                        }
                        p += 1;
                    }
                    if !o_row.is_null() {
                        st4(o_row.add(8 * idx as usize), ov);
                    }
                }
                u += 1;
            }

            if quant_mode == QUANT_BF16 {
                return;
            }

            let amax = block_max(amax, smem);
            let qmax = if quant_mode == QUANT_FP8 {
                FP8_E4M3_MAX
            } else {
                INT8_MAX_F
            };
            let scale = fmaxf(amax, 1e-12) * (1.0 / qmax);
            let inv_scale = 1.0 / scale;
            if tid() == 0 {
                *out_scales.add(row as usize) = scale;
            }
            let q_row = out_q.add(roff);
            let mut u = 0;
            #[unroll]
            while u < 3 {
                let idx = tid() + u * 256;
                if idx < vec {
                    st2(
                        q_row.add(8 * idx as usize),
                        quantize_pack8(quant_mode, &x_reg[u as usize], inv_scale),
                    );
                }
                u += 1;
            }
            return;
        }

        // Generic fallback for H > 6144 or H % 8 != 0.
        let mut sum_sq = 0.0f32;
        let mut i = tid();
        while i < h {
            let mut x = bf(*r_row.add(i as usize));
            if !d_row.is_null() {
                let s = to_bf(x + bf(*d_row.add(i as usize)));
                *r_row.add(i as usize) = s;
                x = bf(s);
            }
            sum_sq += x * x;
            i += ntid();
        }
        let inv_rms = rsqrtf(block_sum(sum_sq, smem) / h as f32 + eps);

        if quant_mode == QUANT_BF16 {
            let mut i = tid();
            while i < h {
                let y =
                    (bf(*r_row.add(i as usize)) * inv_rms) * (1.0 + bf(*weight.add(i as usize)));
                *o_row.add(i as usize) = to_bf(y);
                i += ntid();
            }
            return;
        }

        let mut amax = 0.0f32;
        let mut i = tid();
        while i < h {
            let y_bf =
                to_bf((bf(*r_row.add(i as usize)) * inv_rms) * (1.0 + bf(*weight.add(i as usize))));
            if !o_row.is_null() {
                *o_row.add(i as usize) = y_bf;
            }
            amax = fmaxf(amax, bf(y_bf).abs());
            i += ntid();
        }
        let amax = block_max(amax, smem);
        let qmax = if quant_mode == QUANT_FP8 {
            FP8_E4M3_MAX
        } else {
            INT8_MAX_F
        };
        let scale = fmaxf(amax, 1e-12) * (1.0 / qmax);
        let inv_scale = 1.0 / scale;
        if tid() == 0 {
            *out_scales.add(row as usize) = scale;
        }
        let q_row = out_q.add(roff);
        let mut i = tid();
        while i < h {
            let y = if !o_row.is_null() {
                bf(*o_row.add(i as usize))
            } else {
                round_bf(
                    (bf(*r_row.add(i as usize)) * inv_rms) * (1.0 + bf(*weight.add(i as usize))),
                )
            };
            store_q1(quant_mode, q_row, i, y, inv_scale);
            i += ntid();
        }
    }
}

/// Qwen3_5RMSNormGated: per-head RMSNorm with plain `weight` (not 1 + w), times SiLU(z), plus
/// optional per-token quantization (results staged in shared memory when H <= 6144).
/// Grid M_pad, block 256.
#[kernel]
pub unsafe fn rmsnorm_gated_quant_kernel(
    x: *const u16,
    z: *const u16,
    weight: *const u16,
    out_bf16: *mut u16,
    out_q: *mut u8,
    out_scales: *mut f32,
    m: i32,
    m_pad: i32,
    num_v_heads: i32,
    head_v_dim: i32,
    eps: f32,
    quant_mode: i32,
) {
    static mut SMEM: SharedArray<f32, 32> = SharedArray::UNINIT;
    static mut S_Y: SharedArray<u16, 6144, 16> = SharedArray::UNINIT;
    let row = bid_x();
    if row >= m_pad {
        return;
    }
    let h = num_v_heads * head_v_dim;
    unsafe {
        if row >= m {
            if quant_mode != QUANT_BF16 {
                zero_pad_row(out_q, out_scales, row, h);
            }
            return;
        }
        let smem = addr_of_mut!(SMEM) as *mut f32;
        let s_y = addr_of_mut!(S_Y) as *mut u16;
        let roff = row as usize * h as usize;
        let x_row = x.add(roff);
        let z_row = z.add(roff);
        let o_row = if out_bf16.is_null() {
            core::ptr::null_mut()
        } else {
            out_bf16.add(roff)
        };
        let use_smem = quant_mode != QUANT_BF16 && h <= 6144;

        let wid = tid() >> 5;
        let lane = tid() & 31;
        let nwarps = ntid() >> 5;

        let mut row_amax = 0.0f32;
        let mut hh = wid;
        while hh < num_v_heads {
            let base = hh * head_v_dim;
            let mut sq = 0.0f32;
            let mut d = lane;
            while d < head_v_dim {
                let xv = bf(*x_row.add((base + d) as usize));
                sq += xv * xv;
                d += 32;
            }
            let inv_rms = rsqrtf(warp_sum(sq) / head_v_dim as f32 + eps);
            let mut d = lane;
            while d < head_v_dim {
                let xv = bf(*x_row.add((base + d) as usize));
                let normed = round_bf(xv * inv_rms);
                let w = bf(*weight.add(d as usize));
                let zv = bf(*z_row.add((base + d) as usize));
                let y_bf = to_bf(round_bf(w * normed) * silu(zv));
                if !o_row.is_null() {
                    *o_row.add((base + d) as usize) = y_bf;
                }
                if use_smem {
                    *s_y.add((base + d) as usize) = y_bf;
                }
                row_amax = fmaxf(row_amax, bf(y_bf).abs());
                d += 32;
            }
            hh += nwarps;
        }

        if quant_mode == QUANT_BF16 {
            return;
        }

        // block_max has two barriers, so s_y is visible to every warp afterwards.
        let row_amax = block_max(row_amax, smem);
        let qmax = if quant_mode == QUANT_FP8 {
            FP8_E4M3_MAX
        } else {
            INT8_MAX_F
        };
        let scale = fmaxf(row_amax, 1e-12) * (1.0 / qmax);
        let inv_scale = 1.0 / scale;
        if tid() == 0 {
            *out_scales.add(row as usize) = scale;
        }

        let src_y: *const u16 = if use_smem { s_y } else { o_row };
        let q_row = out_q.add(roff);
        if (h & 7) == 0 {
            let vec = h >> 3;
            let mut i = tid();
            while i < vec {
                let vals = unpack8(ld4(src_y.add(8 * i as usize)));
                st2(
                    q_row.add(8 * i as usize),
                    quantize_pack8(quant_mode, &vals, inv_scale),
                );
                i += ntid();
            }
        } else {
            let mut i = tid();
            while i < h {
                store_q1(quant_mode, q_row, i, bf(*src_y.add(i as usize)), inv_scale);
                i += ntid();
            }
        }
    }
}

/// LayerNorm with weight and bias (vision blocks, H = 1152 and 4608). Grid M, block 256.
#[kernel]
pub unsafe fn layernorm_bf16_kernel(
    x: *const u16,
    weight: *const u16,
    bias: *const u16,
    out: *mut u16,
    m: i32,
    h: i32,
    eps: f32,
) {
    static mut SMEM: SharedArray<f32, 32> = SharedArray::UNINIT;
    let row = bid_x();
    if row >= m {
        return;
    }
    unsafe {
        let smem = addr_of_mut!(SMEM) as *mut f32;
        let x_row = x.add(row as usize * h as usize);
        let o_row = out.add(row as usize * h as usize);

        let mut sum = 0.0f32;
        if (h & 7) == 0 {
            let vec = h >> 3;
            let mut i = tid();
            while i < vec {
                let v = ld4(x_row.add(8 * i as usize));
                let mut p = 0;
                #[unroll]
                while p < 4 {
                    sum += lo_bf(v[p]) + hi_bf(v[p]);
                    p += 1;
                }
                i += ntid();
            }
        } else {
            let mut i = tid();
            while i < h {
                sum += bf(*x_row.add(i as usize));
                i += ntid();
            }
        }
        let mean = block_sum(sum, smem) / h as f32;

        let mut var_sum = 0.0f32;
        if (h & 7) == 0 {
            let vec = h >> 3;
            let mut i = tid();
            while i < vec {
                let v = ld4(x_row.add(8 * i as usize));
                let mut p = 0;
                #[unroll]
                while p < 4 {
                    let d0 = lo_bf(v[p]) - mean;
                    let d1 = hi_bf(v[p]) - mean;
                    var_sum += d0 * d0 + d1 * d1;
                    p += 1;
                }
                i += ntid();
            }
        } else {
            let mut i = tid();
            while i < h {
                let d = bf(*x_row.add(i as usize)) - mean;
                var_sum += d * d;
                i += ntid();
            }
        }
        let inv_std = rsqrtf(block_sum(var_sum, smem) / h as f32 + eps);

        if (h & 7) == 0 {
            let vec = h >> 3;
            let mut i = tid();
            while i < vec {
                let off = 8 * i as usize;
                let xv = ld4(x_row.add(off));
                let wv = ld4(weight.add(off));
                let bv = ld4(bias.add(off));
                let mut ov = [0u32; 4];
                let mut p = 0;
                #[unroll]
                while p < 4 {
                    ov[p] = pack_bf2(
                        (lo_bf(xv[p]) - mean) * inv_std * lo_bf(wv[p]) + lo_bf(bv[p]),
                        (hi_bf(xv[p]) - mean) * inv_std * hi_bf(wv[p]) + hi_bf(bv[p]),
                    );
                    p += 1;
                }
                st4(o_row.add(off), ov);
                i += ntid();
            }
        } else {
            let mut i = tid();
            while i < h {
                let n = (bf(*x_row.add(i as usize)) - mean) * inv_std;
                *o_row.add(i as usize) =
                    to_bf(n * bf(*weight.add(i as usize)) + bf(*bias.add(i as usize)));
                i += ntid();
            }
        }
    }
}

/// dst[i] = bf16(dst[i] + src[i]). Block 256.
#[kernel]
pub unsafe fn add_inplace_bf16_kernel(dst: *mut u16, src: *const u16, n: i64) {
    let i = bid_x() as i64 * ntid() as i64 + tid() as i64;
    if i < n {
        unsafe {
            let p = dst.add(i as usize);
            *p = to_bf(bf(*p) + bf(*src.add(i as usize)));
        }
    }
}

/// x[m, :] += bias, 8 columns per thread. Grid (M, ceil(N/8/256)), block 256.
#[kernel]
pub unsafe fn add_bias_bf16_vec8_kernel(x: *mut u16, bias: *const u16, m: i32, n: i32) {
    let row = bid_x();
    let col8 = bid_y() * ntid() + tid();
    let n_vec = n >> 3;
    if row >= m || col8 >= n_vec {
        return;
    }
    unsafe {
        let xp = x.add(row as usize * n as usize + 8 * col8 as usize);
        let mut xv = ld4(xp);
        let bv = ld4(bias.add(8 * col8 as usize));
        let mut p = 0;
        #[unroll]
        while p < 4 {
            xv[p] = pack_bf2(lo_bf(xv[p]) + lo_bf(bv[p]), hi_bf(xv[p]) + hi_bf(bv[p]));
            p += 1;
        }
        st4(xp, xv);
    }
}

/// x[m, n] += bias[n]. Grid (M, ceil(N/256)), block 256.
#[kernel]
pub unsafe fn add_bias_bf16_scalar_kernel(x: *mut u16, bias: *const u16, m: i32, n: i32) {
    let row = bid_x();
    let col = bid_y() * ntid() + tid();
    if row >= m || col >= n {
        return;
    }
    unsafe {
        let p = x.add(row as usize * n as usize + col as usize);
        *p = to_bf(bf(*p) + bf(*bias.add(col as usize)));
    }
}
