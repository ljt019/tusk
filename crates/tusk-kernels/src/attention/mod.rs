//! Block-bidirectional full attention (head_dim 256, GQA) and the vision tower's bidirectional
//! varlen attention (head_dim 64 and 72):
//! - CUDA (`cuda_tc`): BF16 tensor-core FlashAttention-2 with `mma.sync m16n8k16` and `ldmatrix`.
//! - ROCm (`rocm_wmma`): RDNA 3.5 wave32 FlashAttention-2 with `v_wmma_f32_16x16x16_bf16`.
//! - Shared scalar fallbacks (`attn_*_gen_kernel`) for GQA ratios other than 4:1 and 6:1.

use crate::common::*;

pub(crate) const ATTN_D: i32 = 256;
pub(crate) const ATTN_D_STRIDE: i32 = 264;
pub(crate) const ATTN_BK: i32 = 32;
pub(crate) const ATTN_PREFILL_WARPS: i32 = 4;
pub(crate) const ATTN_SUFFIX_WARPS: i32 = 2;
pub(crate) const ATTN_GQA6_BQ: i32 = 8;
pub(crate) const ATTN_WARPS_GEN: i32 = 4;

#[allow(dead_code)]
pub(crate) const TILE_ELEMS: usize = (ATTN_BK * ATTN_D_STRIDE) as usize;
pub(crate) const GEN_TILE_ELEMS: usize = (ATTN_BK * ATTN_D) as usize;

pub(crate) const VIS_D: i32 = 72;
pub(crate) const VIS_D_STRIDE: i32 = 88;
pub(crate) const VIS_VEC8: i32 = VIS_D / 8;
pub(crate) const VIS_BK: i32 = 32;
pub(crate) const VIS_WARPS: i32 = 4;
pub(crate) const VIS_BQ: i32 = VIS_WARPS * 16;
pub(crate) const VIS_TILE_ELEMS: usize = (VIS_BK * VIS_D_STRIDE) as usize;

pub(crate) const VIS_D64: i32 = 64;
pub(crate) const VIS_D64_STRIDE: i32 = 72;
pub(crate) const VIS_VEC8_64: i32 = VIS_D64 / 8;
pub(crate) const VIS_TILE64_ELEMS: usize = (VIS_BK * VIS_D64_STRIDE) as usize;

pub(crate) const NEG_BIG: f32 = -1e30;
pub(crate) const NEG_THRESH: f32 = -1e29;

#[cfg(feature = "cuda")]
mod cuda_tc;
#[cfg(feature = "cuda")]
#[allow(unused_imports)]
pub use cuda_tc::*;

#[cfg(feature = "rocm")]
mod rocm_wmma;
#[cfg(feature = "rocm")]
#[allow(unused_imports)]
pub use rocm_wmma::*;

#[allow(dead_code)]
#[inline(always)]
pub(crate) unsafe fn ld_u32(p: *const u16) -> u32 {
    unsafe { *(p as *const u32) }
}

#[inline(always)]
pub(crate) unsafe fn st_u32(p: *mut u16, v: u32) {
    unsafe { *(p as *mut u32) = v };
}

/// Loads a [tile_len, 256] K/V tile (row r at `k_src(r)`) into padded shared tiles, zeroing tail
/// rows so padded MMA lanes never see garbage.
#[allow(dead_code)]
#[inline(always)]
pub(crate) unsafe fn load_kv_tile_d256(
    s_k: *mut u16,
    s_v: *mut u16,
    k_src: *const u16,
    v_src: *const u16,
    row_stride: usize,
    tile_len: i32,
) {
    unsafe {
        let total_vec = tile_len * 32;
        let mut idx = tid();
        while idx < total_vec {
            let row = idx >> 5;
            let col8 = (idx & 31) << 3;
            let off = row as usize * row_stride + col8 as usize;
            let so = (row * ATTN_D_STRIDE + col8) as usize;
            st4(s_k.add(so), ld4(k_src.add(off)));
            st4(s_v.add(so), ld4(v_src.add(off)));
            idx += ntid();
        }
        if tile_len < ATTN_BK {
            let full_vec = ATTN_BK * 32;
            let mut idx = total_vec + tid();
            while idx < full_vec {
                let row = idx >> 5;
                let col8 = (idx & 31) << 3;
                let so = (row * ATTN_D_STRIDE + col8) as usize;
                st4(s_k.add(so), [0; 4]);
                st4(s_v.add(so), [0; 4]);
                idx += ntid();
            }
        }
    }
}

// --- Generic fallbacks for GQA ratios other than 4:1 and 6:1 (one warp per query row) ---

#[inline(always)]
unsafe fn online_step_d256_gen(
    s_k: *const u16,
    s_v: *const u16,
    q_reg: &[f32; 8],
    acc: &mut [f32; 8],
    m_i: &mut f32,
    l_i: &mut f32,
    lane: i32,
    limit: i32,
) {
    unsafe {
        let mut kk = 0;
        while kk < limit {
            let k4 = ld4(s_k.add((kk * ATTN_D + lane * 8) as usize));
            let mut dot = 0.0f32;
            for p in 0..4 {
                unroll!();
                let w = k4[p];
                dot += q_reg[2 * p] * lo_bf(w) + q_reg[2 * p + 1] * hi_bf(w);
            }
            dot = warp_sum(dot);

            let m_new = fmaxf(*m_i, dot);
            let alpha = if *m_i > NEG_THRESH {
                expf(*m_i - m_new)
            } else {
                0.0
            };
            let p_val = expf(dot - m_new);
            *l_i = *l_i * alpha + p_val;

            let v4 = ld4(s_v.add((kk * ATTN_D + lane * 8) as usize));
            for p in 0..4 {
                unroll!();
                let w = v4[p];
                acc[2 * p] = acc[2 * p] * alpha + p_val * lo_bf(w);
                acc[2 * p + 1] = acc[2 * p + 1] * alpha + p_val * hi_bf(w);
            }
            *m_i = m_new;
            kk += 1;
        }
    }
}

#[inline(always)]
unsafe fn load_q_vec8_scaled(ptr: *const u16) -> [f32; 8] {
    unsafe {
        let q4 = ld4(ptr);
        let mut r = [0.0f32; 8];
        for p in 0..4 {
            unroll!();
            r[2 * p] = lo_bf(q4[p]) * 0.0625;
            r[2 * p + 1] = hi_bf(q4[p]) * 0.0625;
        }
        r
    }
}

#[inline(always)]
unsafe fn store_gated_out_vec8(g_ptr: *const u16, o_ptr: *mut u16, acc: &[f32; 8], l_i: f32) {
    unsafe {
        let inv_l = if l_i > 0.0 { 1.0 / l_i } else { 0.0 };
        let g4 = ld4(g_ptr);
        let mut o4 = [0u32; 4];
        for p in 0..4 {
            unroll!();
            let y0 = (acc[2 * p] * inv_l) * sigmoid(lo_bf(g4[p]));
            let y1 = (acc[2 * p + 1] * inv_l) * sigmoid(hi_bf(g4[p]));
            o4[p] = pack_bf2(y0, y1);
        }
        st4(o_ptr, o4);
    }
}

/// Copies a [tile_len, 256] tile (row r at `src + r * row_stride`) into an unpadded shared tile.
#[inline(always)]
unsafe fn load_tile_gen(
    s_k: *mut u16,
    s_v: *mut u16,
    k_src: *const u16,
    v_src: *const u16,
    row_stride: usize,
    tile_len: i32,
) {
    unsafe {
        let total_vec = tile_len * (ATTN_D / 8);
        let mut idx = tid();
        while idx < total_vec {
            let row = idx >> 5;
            let col8 = (idx & 31) << 3;
            let off = row as usize * row_stride + col8 as usize;
            let so = (row * ATTN_D + col8) as usize;
            st4(s_k.add(so), ld4(k_src.add(off)));
            st4(s_v.add(so), ld4(v_src.add(off)));
            idx += ntid();
        }
    }
}

gpu_kernel! {
/// Grid (ceil(T / 4), num_q_heads), block 128.
pub unsafe fn attn_prefill_d256_gen_kernel(
    q: *const u16,
    gate: *const u16,
    k_cache: *const u16,
    v_cache: *const u16,
    out: *mut u16,
    t_len: i32,
    num_q_heads: i32,
    num_kv_heads: i32,
    is_causal: i32,
) {
    unsafe {
        shared_mem!(attn_prefill_d256_gen_kernel; s_k: [u16; GEN_TILE_ELEMS], s_v: [u16; GEN_TILE_ELEMS]);
        let wid = tid() >> 5;
        let lane = tid() & 31;
        let q_idx = bid_x() * ATTN_WARPS_GEN + wid;
        let qh = bid_y();
        let kh = qh / (num_q_heads / num_kv_heads);

        let active = q_idx < t_len;
        let mut q_reg = [0.0f32; 8];
        let mut acc = [0.0f32; 8];
        if active {
            q_reg = load_q_vec8_scaled(q.add(
                (q_idx as usize * num_q_heads as usize + qh as usize) * ATTN_D as usize
                    + lane as usize * 8,
            ));
        }
        let mut m_i = NEG_BIG;
        let mut l_i = 0.0f32;
        let head = kh as usize * t_len as usize * ATTN_D as usize;
        let kh_k = k_cache.add(head);
        let kh_v = v_cache.add(head);
        let max_k = if is_causal != 0 {
            t_len.min((bid_x() + 1) * ATTN_WARPS_GEN)
        } else {
            t_len
        };

        let mut k_base = 0;
        while k_base < max_k {
            let tile_len = ATTN_BK.min(max_k - k_base);
            let off = k_base as usize * ATTN_D as usize;
            load_tile_gen(
                s_k,
                s_v,
                kh_k.add(off),
                kh_v.add(off),
                ATTN_D as usize,
                tile_len,
            );
            sync();
            if active {
                let limit = if is_causal != 0 {
                    tile_len.min(q_idx - k_base + 1)
                } else {
                    tile_len
                };
                online_step_d256_gen(s_k, s_v, &q_reg, &mut acc, &mut m_i, &mut l_i, lane, limit);
            }
            sync();
            k_base += ATTN_BK;
        }

        if active {
            let off = (q_idx as usize * num_q_heads as usize + qh as usize) * ATTN_D as usize
                + lane as usize * 8;
            store_gated_out_vec8(gate.add(off), out.add(off), &acc, l_i);
        }
    }
}
}

gpu_kernel! {
/// Ragged multi-prefix prefill, generic GQA fallback.
/// Grid (ceil(max_p_len / 4), num_prefixes * num_q_heads), block 128.
pub unsafe fn attn_prefill_d256_ragged_gen_kernel(
    q: *const u16,
    gate: *const u16,
    cu_seqlens: *const i32,
    k_ptrs: *const *const u16,
    v_ptrs: *const *const u16,
    out: *mut u16,
    num_prefixes: i32,
    num_q_heads: i32,
    num_kv_heads: i32,
    is_causal: i32,
) {
    unsafe {
        let bh = bid_y();
        let b = bh / num_q_heads;
        let qh = bh % num_q_heads;
        if b >= num_prefixes {
            return;
        }
        let p_start = *cu_seqlens.add(b as usize);
        let p_len = *cu_seqlens.add(b as usize + 1) - p_start;
        let q_block_start = bid_x() * ATTN_WARPS_GEN;
        if q_block_start >= p_len {
            return;
        }
        shared_mem!(attn_prefill_d256_ragged_gen_kernel; s_k: [u16; GEN_TILE_ELEMS], s_v: [u16; GEN_TILE_ELEMS]);
        let wid = tid() >> 5;
        let lane = tid() & 31;
        let q_loc = q_block_start + wid;
        let active = q_loc < p_len;
        let q_glob = p_start + q_loc;
        let kh = qh / (num_q_heads / num_kv_heads);

        let mut q_reg = [0.0f32; 8];
        let mut acc = [0.0f32; 8];
        if active {
            q_reg = load_q_vec8_scaled(q.add(
                (q_glob as usize * num_q_heads as usize + qh as usize) * ATTN_D as usize
                    + lane as usize * 8,
            ));
        }
        let mut m_i = NEG_BIG;
        let mut l_i = 0.0f32;
        let head = kh as usize * p_len as usize * ATTN_D as usize;
        let kh_k = (*k_ptrs.add(b as usize)).add(head);
        let kh_v = (*v_ptrs.add(b as usize)).add(head);
        let max_k = if is_causal != 0 {
            p_len.min(q_block_start + ATTN_WARPS_GEN)
        } else {
            p_len
        };

        let mut k_base = 0;
        while k_base < max_k {
            let tile_len = ATTN_BK.min(max_k - k_base);
            let off = k_base as usize * ATTN_D as usize;
            load_tile_gen(
                s_k,
                s_v,
                kh_k.add(off),
                kh_v.add(off),
                ATTN_D as usize,
                tile_len,
            );
            sync();
            if active {
                let limit = if is_causal != 0 {
                    tile_len.min(q_loc - k_base + 1)
                } else {
                    tile_len
                };
                online_step_d256_gen(s_k, s_v, &q_reg, &mut acc, &mut m_i, &mut l_i, lane, limit);
            }
            sync();
            k_base += ATTN_BK;
        }

        if active {
            let off = (q_glob as usize * num_q_heads as usize + qh as usize) * ATTN_D as usize
                + lane as usize * 8;
            store_gated_out_vec8(gate.add(off), out.add(off), &acc, l_i);
        }
    }
}
}

gpu_kernel! {
/// Grid (ceil(max_branch_len / 4), num_branches * num_q_heads), block 128.
pub unsafe fn attn_suffix_splitkv_d256_gen_kernel(
    q_suf: *const u16,
    gate_suf: *const u16,
    k_suf: *const u16,
    v_suf: *const u16,
    cu_seqlens: *const i32,
    prefix_lens: *const i32,
    prefix_k_ptrs: *const *const u16,
    prefix_v_ptrs: *const *const u16,
    out_suf: *mut u16,
    num_branches: i32,
    num_q_heads: i32,
    num_kv_heads: i32,
    is_causal: i32,
) {
    unsafe {
        let bh = bid_y();
        let b = bh / num_q_heads;
        let qh = bh % num_q_heads;
        if b >= num_branches {
            return;
        }
        let s_start = *cu_seqlens.add(b as usize);
        let s_len = *cu_seqlens.add(b as usize + 1) - s_start;
        let q_block_start = bid_x() * ATTN_WARPS_GEN;
        if q_block_start >= s_len {
            return;
        }
        shared_mem!(attn_suffix_splitkv_d256_gen_kernel; s_k: [u16; GEN_TILE_ELEMS], s_v: [u16; GEN_TILE_ELEMS]);
        let wid = tid() >> 5;
        let lane = tid() & 31;
        let q_loc = q_block_start + wid;
        let active = q_loc < s_len;
        let q_glob = s_start + q_loc;
        let kh = qh / (num_q_heads / num_kv_heads);

        let mut q_reg = [0.0f32; 8];
        let mut acc = [0.0f32; 8];
        if active {
            q_reg = load_q_vec8_scaled(q_suf.add(
                (q_glob as usize * num_q_heads as usize + qh as usize) * ATTN_D as usize
                    + lane as usize * 8,
            ));
        }
        let mut m_i = NEG_BIG;
        let mut l_i = 0.0f32;
        let p_b = *prefix_lens.add(b as usize);
        let head = kh as usize * p_b as usize * ATTN_D as usize;
        let p_k_head = (*prefix_k_ptrs.add(b as usize)).add(head);
        let p_v_head = (*prefix_v_ptrs.add(b as usize)).add(head);

        let mut k_base = 0;
        while k_base < p_b {
            let tile_len = ATTN_BK.min(p_b - k_base);
            let off = k_base as usize * ATTN_D as usize;
            load_tile_gen(
                s_k,
                s_v,
                p_k_head.add(off),
                p_v_head.add(off),
                ATTN_D as usize,
                tile_len,
            );
            sync();
            if active {
                online_step_d256_gen(
                    s_k, s_v, &q_reg, &mut acc, &mut m_i, &mut l_i, lane, tile_len,
                );
            }
            sync();
            k_base += ATTN_BK;
        }

        let max_sk = if is_causal != 0 {
            s_len.min(q_block_start + ATTN_WARPS_GEN)
        } else {
            s_len
        };
        let row_stride = num_kv_heads as usize * ATTN_D as usize;
        let mut k_base = 0;
        while k_base < max_sk {
            let tile_len = ATTN_BK.min(max_sk - k_base);
            let off = (s_start + k_base) as usize * row_stride + kh as usize * ATTN_D as usize;
            load_tile_gen(
                s_k,
                s_v,
                k_suf.add(off),
                v_suf.add(off),
                row_stride,
                tile_len,
            );
            sync();
            if active {
                let limit = if is_causal != 0 {
                    tile_len.min(q_loc - k_base + 1)
                } else {
                    tile_len
                };
                online_step_d256_gen(s_k, s_v, &q_reg, &mut acc, &mut m_i, &mut l_i, lane, limit);
            }
            sync();
            k_base += ATTN_BK;
        }

        if active {
            let off = (q_glob as usize * num_q_heads as usize + qh as usize) * ATTN_D as usize
                + lane as usize * 8;
            store_gated_out_vec8(gate_suf.add(off), out_suf.add(off), &acc, l_i);
        }
    }
}
}
