//! MLP and embedding kernels: SwiGLU (+ per-token quantization), vision GELU + bias, embedding
//! gather, vision-embedding scatter, final-norm gather and the fp32 slot readout.

use crate::common::*;
use crate::norm::{store_q1, zero_pad_row};
use core::ptr::addr_of_mut;
use cuda_device::{SharedArray, kernel};

/// y = silu(gate) * up from concatenated `gate_up` [M, 2 * inter], with optional per-token
/// quantization and zeroed padding rows [M, M_pad). Grid M_pad; block 512 when
/// inter % 8 == 0 and inter <= 12288 (single register-resident pass), else 256.
#[kernel]
pub unsafe fn swiglu_quant_kernel(
    gate_up: *const u16,
    out_bf16: *mut u16,
    out_q: *mut u8,
    out_scales: *mut f32,
    m: i32,
    m_pad: i32,
    inter: i32,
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
                zero_pad_row(out_q, out_scales, row, inter);
            }
            return;
        }
        let smem = addr_of_mut!(SMEM) as *mut f32;
        let g_row = gate_up.add(row as usize * (2 * inter) as usize);
        let u_row = g_row.add(inter as usize);
        let roff = row as usize * inter as usize;
        let o_row = if out_bf16.is_null() {
            core::ptr::null_mut()
        } else {
            out_bf16.add(roff)
        };

        if (inter & 7) == 0 && inter <= 20480 && ntid() == 512 {
            let vec = inter >> 3;
            let mut y_reg = [[0.0f32; 8]; 5];
            let mut amax = 0.0f32;
            let mut s = 0;
            #[unroll]
            while s < 5 {
                let idx = tid() + s * 512;
                if idx < vec {
                    let gv = ld4(g_row.add(8 * idx as usize));
                    let uv = ld4(u_row.add(8 * idx as usize));
                    let mut ov = [0u32; 4];
                    let mut p = 0;
                    #[unroll]
                    while p < 4 {
                        let y2 = pack_bf2(
                            silu(lo_bf(gv[p])) * lo_bf(uv[p]),
                            silu(hi_bf(gv[p])) * hi_bf(uv[p]),
                        );
                        ov[p] = y2;
                        if quant_mode != QUANT_BF16 {
                            let (fx, fy) = (lo_bf(y2), hi_bf(y2));
                            y_reg[s as usize][2 * p] = fx;
                            y_reg[s as usize][2 * p + 1] = fy;
                            amax = fmaxf(amax, fmaxf(fx.abs(), fy.abs()));
                        }
                        p += 1;
                    }
                    if !o_row.is_null() {
                        st4(o_row.add(8 * idx as usize), ov);
                    }
                }
                s += 1;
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
            let mut s = 0;
            #[unroll]
            while s < 5 {
                let idx = tid() + s * 512;
                if idx < vec {
                    st2(
                        q_row.add(8 * idx as usize),
                        quantize_pack8(quant_mode, &y_reg[s as usize], inv_scale),
                    );
                }
                s += 1;
            }
            return;
        }

        // Generic fallback for inter > 20480 or inter % 8 != 0.
        if quant_mode == QUANT_BF16 {
            let mut i = tid();
            while i < inter {
                *o_row.add(i as usize) =
                    to_bf(silu(bf(*g_row.add(i as usize))) * bf(*u_row.add(i as usize)));
                i += ntid();
            }
            return;
        }

        let mut amax = 0.0f32;
        let mut i = tid();
        while i < inter {
            let y_bf = to_bf(silu(bf(*g_row.add(i as usize))) * bf(*u_row.add(i as usize)));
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
        while i < inter {
            let y = if !o_row.is_null() {
                bf(*o_row.add(i as usize))
            } else {
                round_bf(silu(bf(*g_row.add(i as usize))) * bf(*u_row.add(i as usize)))
            };
            store_q1(quant_mode, q_row, i, y, inv_scale);
            i += ntid();
        }
    }
}

#[inline(always)]
fn gelu_tanh(v: f32) -> f32 {
    const K_SQRT_2_OVER_PI: f32 = 0.797_884_560_802_865_4;
    0.5 * v * (1.0 + (K_SQRT_2_OVER_PI * (v + 0.044715 * v * v * v)).tanh())
}

#[inline(always)]
fn gelu_exact(v: f32) -> f32 {
    const INV_SQRT2: f32 = 0.707_106_781_186_547_5;
    0.5 * v * (1.0 + libm::erff(v * INV_SQRT2))
}

#[inline(always)]
fn gelu(exact: bool, v: f32) -> f32 {
    if exact { gelu_exact(v) } else { gelu_tanh(v) }
}

#[inline(always)]
unsafe fn gelu_bias_vec8(exact: bool, x: *mut u16, bias: *const u16, m: i32, n: i32) {
    let row = bid_x();
    let col8 = bid_y() * ntid() + tid();
    let n_vec = n >> 3;
    if row >= m || col8 >= n_vec {
        return;
    }
    unsafe {
        let xp = x.add(row as usize * n as usize + 8 * col8 as usize);
        let mut xv = ld4(xp);
        let bv = if bias.is_null() {
            [0u32; 4]
        } else {
            ld4(bias.add(8 * col8 as usize))
        };
        let mut p = 0;
        while p < 4 {
            let mut fx = lo_bf(xv[p]);
            let mut fy = hi_bf(xv[p]);
            if !bias.is_null() {
                fx += lo_bf(bv[p]);
                fy += hi_bf(bv[p]);
            }
            xv[p] = pack_bf2(gelu(exact, fx), gelu(exact, fy));
            p += 1;
        }
        st4(xp, xv);
    }
}

#[inline(always)]
unsafe fn gelu_bias_scalar(exact: bool, x: *mut u16, bias: *const u16, m: i32, n: i32) {
    let row = bid_x();
    let col = bid_y() * ntid() + tid();
    if row >= m || col >= n {
        return;
    }
    unsafe {
        let p = x.add(row as usize * n as usize + col as usize);
        let v = bf(*p)
            + if bias.is_null() {
                0.0
            } else {
                bf(*bias.add(col as usize))
            };
        *p = to_bf(gelu(exact, v));
    }
}

/// Vision GELU (tanh approximation) + optional bias, 8 columns per thread.
/// Grid (M, ceil(N/8/256)), block 256.
#[kernel]
pub unsafe fn gelu_tanh_bias_vec8_kernel(x: *mut u16, bias: *const u16, m: i32, n: i32) {
    unsafe { gelu_bias_vec8(false, x, bias, m, n) }
}
#[kernel]
pub unsafe fn gelu_exact_bias_vec8_kernel(x: *mut u16, bias: *const u16, m: i32, n: i32) {
    unsafe { gelu_bias_vec8(true, x, bias, m, n) }
}
/// Scalar variants. Grid (M, ceil(N/256)), block 256.
#[kernel]
pub unsafe fn gelu_tanh_bias_scalar_kernel(x: *mut u16, bias: *const u16, m: i32, n: i32) {
    unsafe { gelu_bias_scalar(false, x, bias, m, n) }
}
#[kernel]
pub unsafe fn gelu_exact_bias_scalar_kernel(x: *mut u16, bias: *const u16, m: i32, n: i32) {
    unsafe { gelu_bias_scalar(true, x, bias, m, n) }
}

/// Copies `n` bf16 values (16 bytes at a time when n % 8 == 0), block-strided.
#[inline(always)]
unsafe fn copy_row(dst: *mut u16, src: *const u16, n: i32) {
    unsafe {
        if (n & 7) == 0 {
            let vec = n >> 3;
            let mut i = tid();
            while i < vec {
                st4(dst.add(8 * i as usize), ld4(src.add(8 * i as usize)));
                i += ntid();
            }
        } else {
            let mut i = tid();
            while i < n {
                *dst.add(i as usize) = *src.add(i as usize);
                i += ntid();
            }
        }
    }
}

/// out[t] = table[token_ids[t]] (zeros for out-of-vocab ids). Grid T, block 256.
#[kernel]
pub unsafe fn embed_gather_bf16_kernel(
    table: *const u16,
    token_ids: *const u32,
    out: *mut u16,
    t_count: i32,
    h: i32,
    vocab_size: i32,
) {
    let t = bid_x();
    if t >= t_count {
        return;
    }
    unsafe {
        let id = *token_ids.add(t as usize);
        let dst = out.add(t as usize * h as usize);
        if id >= vocab_size as u32 {
            let zero = to_bf(0.0);
            let mut i = tid();
            while i < h {
                *dst.add(i as usize) = zero;
                i += ntid();
            }
            return;
        }
        copy_row(dst, table.add(id as usize * h as usize), h);
    }
}

/// prefix_embeds[vis_positions[i]] = vis_embeds[i]. Grid N_vis, block 256.
#[kernel]
pub unsafe fn scatter_vision_embeds_kernel(
    prefix_embeds: *mut u16,
    vis_embeds: *const u16,
    vis_positions: *const i32,
    n_vis: i32,
    h: i32,
) {
    let i = bid_x();
    if i >= n_vis {
        return;
    }
    unsafe {
        let dst_pos = *vis_positions.add(i as usize);
        copy_row(
            prefix_embeds.add(dst_pos as usize * h as usize),
            vis_embeds.add(i as usize * h as usize),
            h,
        );
    }
}

/// Gathers readout rows `end_indices[b]` (optional residual add, then the final zero-centered
/// RMSNorm) into fp32 [B, H]. Grid B, block 256.
#[kernel]
pub unsafe fn gather_final_norm_f32_kernel(
    residual: *const u16,
    delta: *const u16,
    norm_w: *const u16,
    end_indices: *const i32,
    out_f32: *mut f32,
    b_count: i32,
    h: i32,
    eps: f32,
) {
    static mut SMEM: SharedArray<f32, 32> = SharedArray::UNINIT;
    let b = bid_x();
    if b >= b_count {
        return;
    }
    unsafe {
        let smem = addr_of_mut!(SMEM) as *mut f32;
        let pos = *end_indices.add(b as usize);
        let r_row = residual.add(pos as usize * h as usize);
        let d_row = if delta.is_null() {
            core::ptr::null()
        } else {
            delta.add(pos as usize * h as usize)
        };
        let o_row = out_f32.add(b as usize * h as usize);

        let mut sum_sq = 0.0f32;
        let mut i = tid();
        while i < h {
            let mut x = bf(*r_row.add(i as usize));
            if !d_row.is_null() {
                x = round_bf(x + bf(*d_row.add(i as usize)));
            }
            sum_sq += x * x;
            i += ntid();
        }
        let inv_rms = rsqrtf(block_sum(sum_sq, smem) / h as f32 + eps);

        let mut i = tid();
        while i < h {
            let mut x = bf(*r_row.add(i as usize));
            if !d_row.is_null() {
                x = round_bf(x + bf(*d_row.add(i as usize)));
            }
            let w = bf(*norm_w.add(i as usize));
            *o_row.add(i as usize) = round_bf((x * inv_rms) * (1.0 + w));
            i += ntid();
        }
    }
}

const READOUT_BTILE: i32 = 4;

#[repr(C, align(16))]
#[derive(Clone, Copy)]
struct F4([f32; 4]);

/// Batch-invariant fp32 slot readout, logits[b, s] = dot(h[b], slot_w[s]), reading each slot_w
/// row once for up to 4 branches with a fixed per-branch reduction order.
/// Grid (N_slots, ceil(B / 4)), block 128.
#[kernel]
pub unsafe fn slot_readout_f32_kernel(
    h: *const f32,
    slot_w: *const f32,
    logits: *mut f32,
    b_count: i32,
    n_slots: i32,
    hdim: i32,
) {
    static mut SMEM: SharedArray<f32, 16> = SharedArray::UNINIT;
    let s = bid_x();
    let b0 = bid_y() * READOUT_BTILE;
    if s >= n_slots || b0 >= b_count {
        return;
    }
    unsafe {
        let smem = addr_of_mut!(SMEM) as *mut f32;
        let nb = READOUT_BTILE.min(b_count - b0);
        let w_row = slot_w.add(s as usize * hdim as usize);
        let mut acc = [0.0f32; 4];

        if (hdim & 3) == 0 {
            let vec = hdim >> 2;
            let mut i = tid();
            while i < vec {
                let wv = (*(w_row.add(4 * i as usize) as *const F4)).0;
                let mut k = 0;
                #[unroll]
                while k < 4 {
                    if (k as i32) < nb {
                        let hv = (*(h.add((b0 as usize + k) * hdim as usize + 4 * i as usize)
                            as *const F4))
                            .0;
                        acc[k] += (hv[0] * wv[0] + hv[1] * wv[1]) + (hv[2] * wv[2] + hv[3] * wv[3]);
                    }
                    k += 1;
                }
                i += ntid();
            }
        } else {
            let mut i = tid();
            while i < hdim {
                let wv = *w_row.add(i as usize);
                let mut k = 0;
                #[unroll]
                while k < 4 {
                    if (k as i32) < nb {
                        acc[k] += *h.add((b0 as usize + k) * hdim as usize + i as usize) * wv;
                    }
                    k += 1;
                }
                i += ntid();
            }
        }

        let wid = tid() >> 5;
        let lane = tid() & 31;
        let mut k = 0;
        #[unroll]
        while k < 4 {
            if (k as i32) < nb {
                let v = warp_sum(acc[k]);
                if lane == 0 {
                    *smem.add(k * 4 + wid as usize) = v;
                }
            }
            k += 1;
        }
        sync();

        if tid() < nb {
            let k = tid() as usize;
            *logits.add((b0 as usize + k) * n_slots as usize + s as usize) = (*smem.add(k * 4)
                + *smem.add(k * 4 + 1))
                + (*smem.add(k * 4 + 2) + *smem.add(k * 4 + 3));
        }
    }
}

/// dst[i] = bf16(src[i]). Block 256.
#[kernel]
pub unsafe fn f32_to_bf16_kernel(src: *const f32, dst: *mut u16, n: i64) {
    let i = bid_x() as i64 * ntid() as i64 + tid() as i64;
    if i < n {
        unsafe { *dst.add(i as usize) = to_bf(*src.add(i as usize)) };
    }
}
