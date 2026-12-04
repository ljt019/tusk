//! GatedDeltaNet kernels (Qwen3_5GatedDeltaNet, transformers modeling_qwen3_5.py): the fused
//! batch-invariant a/b gate projections, the causal depthwise conv1d (+ SiLU + QKV split) for a
//! prefix and for ragged multi-branch suffixes, and the exact fp32 gated-delta recurrence.

use crate::common::*;
use core::ptr::addr_of_mut;
use cuda_device::{SharedArray, kernel};

/// out_a[t, v] = x[t] . wa[v], out_b[t, v] = x[t] . wb[v] with a fixed-order fp32 reduction.
/// Grid (T, V), block 128 (4 warps).
#[kernel]
pub unsafe fn gdn_ab_proj_bf16_kernel(
    x: *const u16,
    wa: *const u16,
    wb: *const u16,
    out_a: *mut u16,
    out_b: *mut u16,
    t_count: i32,
    v: i32,
    h: i32,
) {
    static mut SA: SharedArray<f32, 4> = SharedArray::UNINIT;
    static mut SB: SharedArray<f32, 4> = SharedArray::UNINIT;

    let t = bid_x();
    let vh = bid_y();
    if t >= t_count || vh >= v {
        return;
    }
    unsafe {
        let x_row = x.add(t as usize * h as usize);
        let wa_row = wa.add(vh as usize * h as usize);
        let wb_row = wb.add(vh as usize * h as usize);

        let mut acc_a = 0.0f32;
        let mut acc_b = 0.0f32;
        if (h & 7) == 0 {
            let vec = h >> 3;
            let mut i = tid();
            while i < vec {
                let xv = ld4(x_row.add(8 * i as usize));
                let av = ld4(wa_row.add(8 * i as usize));
                let bv = ld4(wb_row.add(8 * i as usize));
                let mut p = 0;
                while p < 4 {
                    let (fx0, fx1) = (lo_bf(xv[p]), hi_bf(xv[p]));
                    let (fa0, fa1) = (lo_bf(av[p]), hi_bf(av[p]));
                    let (fb0, fb1) = (lo_bf(bv[p]), hi_bf(bv[p]));
                    acc_a += fx0 * fa0 + fx1 * fa1;
                    acc_b += fx0 * fb0 + fx1 * fb1;
                    p += 1;
                }
                i += ntid();
            }
        } else {
            let mut i = tid();
            while i < h {
                let fx = bf(*x_row.add(i as usize));
                acc_a += fx * bf(*wa_row.add(i as usize));
                acc_b += fx * bf(*wb_row.add(i as usize));
                i += ntid();
            }
        }

        let wid = (tid() >> 5) as usize;
        let lane = tid() & 31;
        acc_a = warp_sum(acc_a);
        acc_b = warp_sum(acc_b);

        let sa = addr_of_mut!(SA) as *mut f32;
        let sb = addr_of_mut!(SB) as *mut f32;
        if lane == 0 {
            *sa.add(wid) = acc_a;
            *sb.add(wid) = acc_b;
        }
        sync();

        if tid() == 0 {
            let o = t as usize * v as usize + vh as usize;
            *out_a.add(o) = to_bf((*sa + *sa.add(1)) + (*sa.add(2) + *sa.add(3)));
            *out_b.add(o) = to_bf((*sb + *sb.add(1)) + (*sb.add(2) + *sb.add(3)));
        }
    }
}

/// Writes one conv output channel `c` of token `t` to its q/k/v destination.
#[inline(always)]
unsafe fn store_qkv(
    y_bf: u16,
    t: i32,
    c: i32,
    key_dim: i32,
    value_dim: i32,
    q_out: *mut u16,
    k_out: *mut u16,
    v_out: *mut u16,
) {
    unsafe {
        if c < key_dim {
            *q_out.add(t as usize * key_dim as usize + c as usize) = y_bf;
        } else if c < 2 * key_dim {
            *k_out.add(t as usize * key_dim as usize + (c - key_dim) as usize) = y_bf;
        } else {
            *v_out.add(t as usize * value_dim as usize + (c - 2 * key_dim) as usize) = y_bf;
        }
    }
}

/// Causal depthwise conv1d (kernel 4) + SiLU + QKV split of a prefix; z passes through.
/// Grid (T, channel tiles), block 256. Optionally saves the last 3 inputs as the conv state.
#[kernel]
pub unsafe fn gdn_conv1d_prefix_kernel(
    qkvz: *const u16,
    conv_w: *const u16,
    conv_state_out: *mut u16,
    q_out: *mut u16,
    k_out: *mut u16,
    v_out: *mut u16,
    z_out: *mut u16,
    t_count: i32,
    key_dim: i32,
    value_dim: i32,
) {
    let conv_dim = 2 * key_dim + value_dim;
    let total_stride = conv_dim + value_dim;
    let t = bid_x();
    let c = bid_y() * ntid() + tid();
    if t >= t_count {
        return;
    }
    unsafe {
        let at = |row: i32| qkvz.add(row as usize * total_stride as usize + c as usize);
        if c < conv_dim {
            let w = conv_w.add(c as usize * 4);
            let w0 = bf(*w);
            let w1 = bf(*w.add(1));
            let w2 = bf(*w.add(2));
            let w3 = bf(*w.add(3));

            let x0 = if t >= 3 { bf(*at(t - 3)) } else { 0.0 };
            let x1 = if t >= 2 { bf(*at(t - 2)) } else { 0.0 };
            let x2 = if t >= 1 { bf(*at(t - 1)) } else { 0.0 };
            let x3 = bf(*at(t));

            let y = silu(x0 * w0 + x1 * w1 + x2 * w2 + x3 * w3);
            store_qkv(to_bf(y), t, c, key_dim, value_dim, q_out, k_out, v_out);

            if !conv_state_out.is_null() && t == t_count - 1 {
                let s = conv_state_out.add(c as usize * 3);
                *s = if t_count >= 3 {
                    *at(t_count - 3)
                } else {
                    to_bf(0.0)
                };
                *s.add(1) = if t_count >= 2 {
                    *at(t_count - 2)
                } else {
                    to_bf(0.0)
                };
                *s.add(2) = *at(t_count - 1);
            }
        } else if c < total_stride {
            let zc = c - conv_dim;
            *z_out.add(t as usize * value_dim as usize + zc as usize) = *at(t);
        }
    }
}

/// Ragged multi-prefix causal depthwise conv1d (kernel 4) + SiLU + QKV split; z passes through.
/// Grid (total_t, channel tiles), block 256. Each prefix `b` starts fresh (zero history before
/// `cu_seqlens[b]`) and writes its last 3 raw inputs to `conv_state_ptrs[b]` (`[conv_dim, 3]`).
#[kernel]
pub unsafe fn gdn_conv1d_prefix_ragged_kernel(
    qkvz: *const u16,
    conv_w: *const u16,
    cu_seqlens: *const i32,
    token_to_branch: *const i32,
    conv_state_ptrs: *const *mut u16,
    q_out: *mut u16,
    k_out: *mut u16,
    v_out: *mut u16,
    z_out: *mut u16,
    total_t: i32,
    key_dim: i32,
    value_dim: i32,
) {
    let conv_dim = 2 * key_dim + value_dim;
    let total_stride = conv_dim + value_dim;
    let t_glob = bid_x();
    let c = bid_y() * ntid() + tid();
    if t_glob >= total_t {
        return;
    }
    unsafe {
        if c < conv_dim {
            let b = *token_to_branch.add(t_glob as usize);
            let b_start = *cu_seqlens.add(b as usize);
            let b_len = *cu_seqlens.add(b as usize + 1) - b_start;
            let t_loc = t_glob - b_start;
            let at =
                |loc: i32| qkvz.add((b_start + loc) as usize * total_stride as usize + c as usize);

            let w = conv_w.add(c as usize * 4);
            let w0 = bf(*w);
            let w1 = bf(*w.add(1));
            let w2 = bf(*w.add(2));
            let w3 = bf(*w.add(3));

            let x0 = if t_loc >= 3 { bf(*at(t_loc - 3)) } else { 0.0 };
            let x1 = if t_loc >= 2 { bf(*at(t_loc - 2)) } else { 0.0 };
            let x2 = if t_loc >= 1 { bf(*at(t_loc - 1)) } else { 0.0 };
            let x3 = bf(*at(t_loc));

            let y = silu(x0 * w0 + x1 * w1 + x2 * w2 + x3 * w3);
            store_qkv(to_bf(y), t_glob, c, key_dim, value_dim, q_out, k_out, v_out);

            if !conv_state_ptrs.is_null() && t_loc == b_len - 1 {
                let cs = *conv_state_ptrs.add(b as usize);
                if !cs.is_null() {
                    let s = cs.add(c as usize * 3);
                    *s = if b_len >= 3 {
                        *at(b_len - 3)
                    } else {
                        to_bf(0.0)
                    };
                    *s.add(1) = if b_len >= 2 {
                        *at(b_len - 2)
                    } else {
                        to_bf(0.0)
                    };
                    *s.add(2) = *at(b_len - 1);
                }
            }
        } else if c < total_stride {
            let zc = c - conv_dim;
            *z_out.add(t_glob as usize * value_dim as usize + zc as usize) =
                *qkvz.add(t_glob as usize * total_stride as usize + c as usize);
        }
    }
}

/// Ragged multi-branch suffix conv1d + SiLU + split; history before a branch's first token comes
/// from its prefix's saved conv state (`prefix_conv_ptrs[b]`, `[conv_dim, 3]`, or null = zeros).
#[kernel]
pub unsafe fn gdn_conv1d_suffix_ragged_kernel(
    qkvz: *const u16,
    conv_w: *const u16,
    cu_seqlens: *const i32,
    token_to_branch: *const i32,
    prefix_conv_ptrs: *const *const u16,
    q_out: *mut u16,
    k_out: *mut u16,
    v_out: *mut u16,
    z_out: *mut u16,
    total_t: i32,
    key_dim: i32,
    value_dim: i32,
) {
    let conv_dim = 2 * key_dim + value_dim;
    let total_stride = conv_dim + value_dim;
    let t_glob = bid_x();
    let c = bid_y() * ntid() + tid();
    if t_glob >= total_t {
        return;
    }
    unsafe {
        if c < conv_dim {
            let b = *token_to_branch.add(t_glob as usize);
            let b_start = *cu_seqlens.add(b as usize);
            let t_loc = t_glob - b_start;
            let p_conv = *prefix_conv_ptrs.add(b as usize);

            let w = conv_w.add(c as usize * 4);
            let w0 = bf(*w);
            let w1 = bf(*w.add(1));
            let w2 = bf(*w.add(2));
            let w3 = bf(*w.add(3));

            let get_x = |dt: i32| -> f32 {
                let loc = t_loc - dt;
                if loc >= 0 {
                    bf(*qkvz.add((b_start + loc) as usize * total_stride as usize + c as usize))
                } else if !p_conv.is_null() {
                    bf(*p_conv.add((c * 3 + (3 + loc)) as usize))
                } else {
                    0.0
                }
            };

            let y = silu(get_x(3) * w0 + get_x(2) * w1 + get_x(1) * w2 + get_x(0) * w3);
            store_qkv(to_bf(y), t_glob, c, key_dim, value_dim, q_out, k_out, v_out);
        } else if c < total_stride {
            let zc = c - conv_dim;
            *z_out.add(t_glob as usize * value_dim as usize + zc as usize) =
                *qkvz.add(t_glob as usize * total_stride as usize + c as usize);
        }
    }
}

const GDN_K_DIM: usize = 128;
const GDN_V_TILE: usize = 32;

/// Exact fp32 gated-delta recurrence, state kept transposed in registers.
/// head_k_dim = head_v_dim = 128; grid (branches * v_heads, 4 value tiles of 32), block 128:
/// lane = value column within the tile, warp = 32-row chunk of k. Cross-warp sums are always
/// `(w0 + w1) + (w2 + w3)`, so results do not depend on batching.
#[kernel]
pub unsafe fn gdn_recurrence_kernel(
    q: *const u16,
    k: *const u16,
    v: *const u16,
    a_proj: *const u16,
    b_proj: *const u16,
    a_log: *const u16,
    dt_bias: *const u16,
    cu_seqlens: *const i32,
    init_state_ptrs: *const *const f32,
    final_state_out: *mut f32,
    final_state_ptrs: *const *mut f32,
    out: *mut u16,
    num_branches: i32,
    num_k_heads: i32,
    num_v_heads: i32,
) {
    static mut S_Q: SharedArray<f32, 128> = SharedArray::UNINIT;
    static mut S_K: SharedArray<f32, 128> = SharedArray::UNINIT;
    static mut S_QNORM: SharedArray<f32, 4> = SharedArray::UNINIT;
    static mut S_KNORM: SharedArray<f32, 4> = SharedArray::UNINIT;
    static mut S_RED: SharedArray<f32, 128> = SharedArray::UNINIT; // [4 warps][32 cols]
    static mut S_DELTA: SharedArray<f32, 32> = SharedArray::UNINIT;

    let bh = bid_x();
    let v_tile = bid_y();
    let b = bh / num_v_heads;
    let vh = bh % num_v_heads;
    if b >= num_branches {
        return;
    }
    unsafe {
        let s_q = addr_of_mut!(S_Q) as *mut f32;
        let s_k = addr_of_mut!(S_K) as *mut f32;
        let s_qnorm = addr_of_mut!(S_QNORM) as *mut f32;
        let s_knorm = addr_of_mut!(S_KNORM) as *mut f32;
        let s_red = addr_of_mut!(S_RED) as *mut f32;
        let s_delta = addr_of_mut!(S_DELTA) as *mut f32;

        let kh = vh / (num_v_heads / num_k_heads);
        let tid = tid() as usize;
        let wid = tid >> 5;
        let lane = tid & 31;
        let v_col = v_tile as usize * GDN_V_TILE + lane;
        let k_base = wid * 32;

        let mut s = [0.0f32; 32];
        let init_ptr = if init_state_ptrs.is_null() {
            core::ptr::null()
        } else {
            *init_state_ptrs.add(b as usize)
        };
        if !init_ptr.is_null() {
            let head_base = init_ptr.add(vh as usize * GDN_K_DIM * GDN_K_DIM + v_col);
            #[unroll]
            for r in 0..32 {
                s[r] = *head_base.add((k_base + r) * GDN_K_DIM);
            }
        }

        let neg_exp_a = -expf(bf(*a_log.add(vh as usize)));
        let dt_b = bf(*dt_bias.add(vh as usize));
        const Q_SCALE: f32 = 0.08838834764831845; // 1 / sqrt(128)

        let t_start = *cu_seqlens.add(b as usize);
        let t_end = *cu_seqlens.add(b as usize + 1);

        let mut t = t_start;
        while t < t_end {
            // Phase 1: q_t, k_t to smem and per-warp squared norms.
            let qk_off = (t as usize * num_k_heads as usize + kh as usize) * GDN_K_DIM + tid;
            let qt = bf(*q.add(qk_off));
            let kt = bf(*k.add(qk_off));
            *s_q.add(tid) = qt;
            *s_k.add(tid) = kt;
            let q_sq = warp_sum(qt * qt);
            let k_sq = warp_sum(kt * kt);
            if lane == 0 {
                *s_qnorm.add(wid) = q_sq;
                *s_knorm.add(wid) = k_sq;
            }
            sync();

            let q_scale =
                rsqrtf((*s_qnorm + *s_qnorm.add(1)) + (*s_qnorm.add(2) + *s_qnorm.add(3)) + 1e-6)
                    * Q_SCALE;
            let k_inv =
                rsqrtf((*s_knorm + *s_knorm.add(1)) + (*s_knorm.add(2) + *s_knorm.add(3)) + 1e-6);

            let ab_off = t as usize * num_v_heads as usize + vh as usize;
            let a_val = bf(*a_proj.add(ab_off));
            let b_val = bf(*b_proj.add(ab_off));
            let decay = expf(neg_exp_a * softplus(a_val + dt_b));
            let beta = sigmoid(b_val);

            // Phase 2: decay the state and form this warp's part of kv_mem[v_col].
            let mut kv_part = 0.0f32;
            #[unroll]
            for r in 0..32 {
                s[r] *= decay;
                kv_part += s[r] * (*s_k.add(k_base + r) * k_inv);
            }
            *s_red.add(wid * 32 + lane) = kv_part;
            sync();

            // Phase 3: delta[v_col] = (v_t[v_col] - kv_mem) * beta.
            if wid == 0 {
                let kv_mem = (*s_red.add(lane) + *s_red.add(32 + lane))
                    + (*s_red.add(64 + lane) + *s_red.add(96 + lane));
                let vt = bf(
                    *v.add((t as usize * num_v_heads as usize + vh as usize) * GDN_K_DIM + v_col)
                );
                *s_delta.add(lane) = (vt - kv_mem) * beta;
            }
            sync();

            // Phase 4: rank-1 update and this warp's part of o_t[v_col].
            let d_val = *s_delta.add(lane);
            let mut o_part = 0.0f32;
            #[unroll]
            for r in 0..32 {
                let kn = *s_k.add(k_base + r) * k_inv;
                let qn = *s_q.add(k_base + r) * q_scale;
                s[r] += kn * d_val;
                o_part += s[r] * qn;
            }
            *s_red.add(wid * 32 + lane) = o_part;
            sync();

            if wid == 0 {
                let o_val = (*s_red.add(lane) + *s_red.add(32 + lane))
                    + (*s_red.add(64 + lane) + *s_red.add(96 + lane));
                *out.add((t as usize * num_v_heads as usize + vh as usize) * GDN_K_DIM + v_col) =
                    to_bf(o_val);
            }
            t += 1;
        }

        if !final_state_ptrs.is_null() {
            let dst = *final_state_ptrs.add(b as usize);
            if !dst.is_null() {
                let dst_base = dst.add(vh as usize * GDN_K_DIM * GDN_K_DIM + v_col);
                #[unroll]
                for r in 0..32 {
                    *dst_base.add((k_base + r) * GDN_K_DIM) = s[r];
                }
            }
        } else if !final_state_out.is_null() {
            let dst_base = final_state_out.add(
                (b as usize * num_v_heads as usize + vh as usize) * GDN_K_DIM * GDN_K_DIM + v_col,
            );
            #[unroll]
            for r in 0..32 {
                *dst_base.add((k_base + r) * GDN_K_DIM) = s[r];
            }
        }
    }
}
