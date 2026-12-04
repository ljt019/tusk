//! Attention QKV preparation (zero-centered RMSNorm + interleaved 3D M-RoPE) and the vision
//! tower's position embedding / 2D RoPE. Inverse frequencies arrive in a small device buffer the
//! host fills once (it was `__constant__` memory in the C++ version).

use crate::common::*;
use core::ptr::addr_of_mut;
use cuda_device::{SharedArray, kernel};

/// Zero-centered RMSNorm of one head vector followed by partial interleaved M-RoPE; thread `d`
/// returns element `d` of the result. Every thread of the block must call it (it has barriers).
#[inline(always)]
unsafe fn norm_and_mrope_head(
    src: *const u16,
    norm_w: *const u16,
    inv_freq: *const f32,
    pt: i32,
    ph: i32,
    pw: i32,
    d: i32,
    head_dim: i32,
    rotary_dim: i32,
    sec1: i32,
    sec2: i32,
    eps: f32,
    smem: *mut f32,
    s_head: *mut f32,
    s_cos: *mut f32,
    s_sin: *mut f32,
) -> f32 {
    unsafe {
        let v = bf(*src.add(d as usize));
        let inv_rms = rsqrtf(block_sum(v * v, smem) / head_dim as f32 + eps);
        let vn = round_bf((v * inv_rms) * (1.0 + bf(*norm_w.add(d as usize))));
        *s_head.add(d as usize) = vn;

        let half_rot = rotary_dim >> 1;
        if d < half_rot {
            let mut pos = pt;
            if d % 3 == 1 && d < sec1 * 3 {
                pos = ph;
            } else if d % 3 == 2 && d < sec2 * 3 {
                pos = pw;
            }
            let angle = pos as f32 * *inv_freq.add(d as usize);
            let (s_val, c_val) = sincosf_approx(angle);
            // Qwen3_5TextRotaryEmbedding casts cos/sin to bf16 before apply_rotary_pos_emb.
            *s_cos.add(d as usize) = round_bf(c_val);
            *s_sin.add(d as usize) = round_bf(s_val);
        }
        sync();

        if d < rotary_dim {
            let j = if d < half_rot { d } else { d - half_rot };
            let partner = if d < half_rot {
                -*s_head.add((d + half_rot) as usize)
            } else {
                *s_head.add((d - half_rot) as usize)
            };
            return vn * *s_cos.add(j as usize) + partner * *s_sin.add(j as usize);
        }
        vn
    }
}

/// Grid (T, q_heads + kv_heads), blockDim.x = head_dim (<= 256).
/// `qkv_raw` rows are [q_heads * (q, gate) | kv_heads * k | kv_heads * v].
#[kernel]
pub unsafe fn attn_qkv_prep_kernel(
    qkv_raw: *const u16,
    q_norm_w: *const u16,
    k_norm_w: *const u16,
    inv_freq: *const f32,
    pos_t: *const i32,
    pos_h: *const i32,
    pos_w: *const i32,
    q_out: *mut u16,
    gate_out: *mut u16,
    k_out: *mut u16,
    v_out: *mut u16,
    t_count: i32,
    num_q_heads: i32,
    num_kv_heads: i32,
    head_dim: i32,
    rotary_dim: i32,
    sec1: i32,
    sec2: i32,
    eps: f32,
    kv_head_major: i32,
) {
    static mut SMEM: SharedArray<f32, 32> = SharedArray::UNINIT;
    static mut S_HEAD: SharedArray<f32, 256> = SharedArray::UNINIT;
    static mut S_COS: SharedArray<f32, 64> = SharedArray::UNINIT;
    static mut S_SIN: SharedArray<f32, 64> = SharedArray::UNINIT;

    let t = bid_x();
    let h = bid_y();
    let d = tid();
    if t >= t_count || d >= head_dim {
        return;
    }
    unsafe {
        let smem = addr_of_mut!(SMEM) as *mut f32;
        let s_head = addr_of_mut!(S_HEAD) as *mut f32;
        let s_cos = addr_of_mut!(S_COS) as *mut f32;
        let s_sin = addr_of_mut!(S_SIN) as *mut f32;

        let q_stride = num_q_heads * 2 * head_dim;
        let kv_stride = num_kv_heads * head_dim;
        let total_stride = q_stride + 2 * kv_stride;
        let row = qkv_raw.add(t as usize * total_stride as usize);

        let pt = *pos_t.add(t as usize);
        let ph = *pos_h.add(t as usize);
        let pw = *pos_w.add(t as usize);

        if h < num_q_heads {
            let q_src = row.add((h * 2 * head_dim) as usize);
            let g_src = q_src.add(head_dim as usize);
            let o =
                ((t as usize) * num_q_heads as usize + h as usize) * head_dim as usize + d as usize;
            *gate_out.add(o) = *g_src.add(d as usize);
            let out_v = norm_and_mrope_head(
                q_src, q_norm_w, inv_freq, pt, ph, pw, d, head_dim, rotary_dim, sec1, sec2, eps,
                smem, s_head, s_cos, s_sin,
            );
            *q_out.add(o) = to_bf(out_v);
        } else {
            let kh = h - num_q_heads;
            if kh >= num_kv_heads {
                return;
            }
            let k_src = row.add((q_stride + kh * head_dim) as usize);
            let v_src = row.add((q_stride + kv_stride + kh * head_dim) as usize);
            let out_k = norm_and_mrope_head(
                k_src, k_norm_w, inv_freq, pt, ph, pw, d, head_dim, rotary_dim, sec1, sec2, eps,
                smem, s_head, s_cos, s_sin,
            );
            let dst = if kv_head_major != 0 {
                ((kh as usize) * t_count as usize + t as usize) * head_dim as usize + d as usize
            } else {
                ((t as usize) * num_kv_heads as usize + kh as usize) * head_dim as usize
                    + d as usize
            };
            *k_out.add(dst) = to_bf(out_k);
            *v_out.add(dst) = *v_src.add(d as usize);
        }
    }
}

/// Ragged multi-prefix QKV preparation: writes contiguous `q_out`/`gate_out` `[total_t, q_heads, D]`
/// and scatters head-major K/V `[kv_heads, P_b, D]` into per-prefix buffers `k_ptrs[b]`/`v_ptrs[b]`.
/// Grid (total_t, q_heads + kv_heads), blockDim.x = head_dim (<= 256).
#[kernel]
pub unsafe fn attn_qkv_prep_ragged_kernel(
    qkv_raw: *const u16,
    q_norm_w: *const u16,
    k_norm_w: *const u16,
    inv_freq: *const f32,
    pos_t: *const i32,
    pos_h: *const i32,
    pos_w: *const i32,
    cu_seqlens: *const i32,
    token_to_branch: *const i32,
    q_out: *mut u16,
    gate_out: *mut u16,
    k_ptrs: *const *mut u16,
    v_ptrs: *const *mut u16,
    total_t: i32,
    num_q_heads: i32,
    num_kv_heads: i32,
    head_dim: i32,
    rotary_dim: i32,
    sec1: i32,
    sec2: i32,
    eps: f32,
) {
    static mut SMEM: SharedArray<f32, 32> = SharedArray::UNINIT;
    static mut S_HEAD: SharedArray<f32, 256> = SharedArray::UNINIT;
    static mut S_COS: SharedArray<f32, 64> = SharedArray::UNINIT;
    static mut S_SIN: SharedArray<f32, 64> = SharedArray::UNINIT;

    let t_glob = bid_x();
    let h = bid_y();
    let d = tid();
    if t_glob >= total_t || d >= head_dim {
        return;
    }
    unsafe {
        let smem = addr_of_mut!(SMEM) as *mut f32;
        let s_head = addr_of_mut!(S_HEAD) as *mut f32;
        let s_cos = addr_of_mut!(S_COS) as *mut f32;
        let s_sin = addr_of_mut!(S_SIN) as *mut f32;

        let q_stride = num_q_heads * 2 * head_dim;
        let kv_stride = num_kv_heads * head_dim;
        let total_stride = q_stride + 2 * kv_stride;
        let row = qkv_raw.add(t_glob as usize * total_stride as usize);

        let pt = *pos_t.add(t_glob as usize);
        let ph = *pos_h.add(t_glob as usize);
        let pw = *pos_w.add(t_glob as usize);

        if h < num_q_heads {
            let q_src = row.add((h * 2 * head_dim) as usize);
            let g_src = q_src.add(head_dim as usize);
            let o = ((t_glob as usize) * num_q_heads as usize + h as usize) * head_dim as usize
                + d as usize;
            *gate_out.add(o) = *g_src.add(d as usize);
            let out_v = norm_and_mrope_head(
                q_src, q_norm_w, inv_freq, pt, ph, pw, d, head_dim, rotary_dim, sec1, sec2, eps,
                smem, s_head, s_cos, s_sin,
            );
            *q_out.add(o) = to_bf(out_v);
        } else {
            let kh = h - num_q_heads;
            if kh >= num_kv_heads {
                return;
            }
            let b = *token_to_branch.add(t_glob as usize);
            let b_start = *cu_seqlens.add(b as usize);
            let b_len = *cu_seqlens.add(b as usize + 1) - b_start;
            let t_loc = t_glob - b_start;

            let k_src = row.add((q_stride + kh * head_dim) as usize);
            let v_src = row.add((q_stride + kv_stride + kh * head_dim) as usize);
            let out_k = norm_and_mrope_head(
                k_src, k_norm_w, inv_freq, pt, ph, pw, d, head_dim, rotary_dim, sec1, sec2, eps,
                smem, s_head, s_cos, s_sin,
            );
            let dst =
                ((kh as usize) * b_len as usize + t_loc as usize) * head_dim as usize + d as usize;
            *(*k_ptrs.add(b as usize)).add(dst) = to_bf(out_k);
            *(*v_ptrs.add(b as usize)).add(dst) = *v_src.add(d as usize);
        }
    }
}

/// hidden[p, d] += sum_k weights[p, k] * pos_embed[indices[p, k], d]. Grid N, block 256.
#[kernel]
pub unsafe fn vision_pos_embed_add_kernel(
    hidden: *mut u16,
    pos_embed: *const u16,
    indices: *const i32,
    weights: *const f32,
    n: i32,
    h: i32,
) {
    let p = bid_x();
    if p >= n {
        return;
    }
    unsafe {
        let p4 = 4 * p as usize;
        let i0 = *indices.add(p4) as usize;
        let i1 = *indices.add(p4 + 1) as usize;
        let i2 = *indices.add(p4 + 2) as usize;
        let i3 = *indices.add(p4 + 3) as usize;
        let w0 = *weights.add(p4);
        let w1 = *weights.add(p4 + 1);
        let w2 = *weights.add(p4 + 2);
        let w3 = *weights.add(p4 + 3);
        let hu = h as usize;
        let h_row = hidden.add(p as usize * hu);
        let mut d = tid();
        while d < h {
            let du = d as usize;
            let pe = w0 * bf(*pos_embed.add(i0 * hu + du))
                + w1 * bf(*pos_embed.add(i1 * hu + du))
                + w2 * bf(*pos_embed.add(i2 * hu + du))
                + w3 * bf(*pos_embed.add(i3 * hu + du));
            *h_row.add(du) = to_bf(bf(*h_row.add(du)) + round_bf(pe));
            d += ntid();
        }
    }
}

/// Vision QKV split + 2D axial RoPE. Grid (N, num_heads), block = head_dim rounded up to a warp.
#[kernel]
pub unsafe fn vision_qkv_rope_kernel(
    qkv: *const u16,
    pos_hw: *const i32,
    inv_freq: *const f32,
    q_out: *mut u16,
    k_out: *mut u16,
    v_out: *mut u16,
    n: i32,
    num_heads: i32,
    head_dim: i32,
) {
    static mut S_Q: SharedArray<f32, 128> = SharedArray::UNINIT;
    static mut S_K: SharedArray<f32, 128> = SharedArray::UNINIT;
    static mut S_COS: SharedArray<f32, 64> = SharedArray::UNINIT;
    static mut S_SIN: SharedArray<f32, 64> = SharedArray::UNINIT;

    let p = bid_x();
    let h = bid_y();
    let d = tid();
    if p >= n || h >= num_heads {
        return;
    }
    unsafe {
        let s_q = addr_of_mut!(S_Q) as *mut f32;
        let s_k = addr_of_mut!(S_K) as *mut f32;
        let s_cos = addr_of_mut!(S_COS) as *mut f32;
        let s_sin = addr_of_mut!(S_SIN) as *mut f32;

        let dim = num_heads * head_dim;
        let base = qkv.add(p as usize * 3 * dim as usize);
        let half = head_dim >> 1;
        let quarter = head_dim >> 2;

        let mut qv = 0.0f32;
        let mut kv = 0.0f32;
        let mut vv = to_bf(0.0);
        if d < head_dim {
            let off = (h * head_dim + d) as usize;
            qv = bf(*base.add(off));
            kv = bf(*base.add(dim as usize + off));
            vv = *base.add(2 * dim as usize + off);
            *s_q.add(d as usize) = qv;
            *s_k.add(d as usize) = kv;
        }
        if d < half {
            let freq_idx = if d < quarter { d } else { d - quarter };
            let coord = if d < quarter {
                *pos_hw.add(2 * p as usize)
            } else {
                *pos_hw.add(2 * p as usize + 1)
            };
            let angle = coord as f32 * *inv_freq.add(freq_idx as usize);
            let (sv, cv) = sincosf_approx(angle);
            *s_cos.add(d as usize) = cv;
            *s_sin.add(d as usize) = sv;
        }
        sync();

        if d < head_dim {
            let j = (if d < half { d } else { d - half }) as usize;
            let c = *s_cos.add(j);
            let s = *s_sin.add(j);
            let (qp, kp) = if d < half {
                (
                    -*s_q.add((d + half) as usize),
                    -*s_k.add((d + half) as usize),
                )
            } else {
                (*s_q.add((d - half) as usize), *s_k.add((d - half) as usize))
            };
            let out_idx =
                ((p as usize) * num_heads as usize + h as usize) * head_dim as usize + d as usize;
            *q_out.add(out_idx) = to_bf(qv * c + qp * s);
            *k_out.add(out_idx) = to_bf(kv * c + kp * s);
            *v_out.add(out_idx) = vv;
        }
    }
}
