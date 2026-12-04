//! RDNA 3.5 wave32 FlashAttention-2 using `v_wmma_f32_16x16x16_bf16`.
//!
//! Computes `S^T = K @ Q^T` and `O^T = V^T @ P^T` so lane `l` owns a single query row
//! `q_row = l & 15` throughout the entire tile step:
//! - Online softmax reduces across K with a single `ds_swizzle_b32` (`mask = 16`).
//! - Packing `P` into WMMA operand B takes 4 `ds_swizzle_b32` (`mask = 16`) instructions.
//! - For `D = 256`, `S_K` (`[32, 264]`) and `S_V_T` (`[256, 40]`) alias a single 20 KiB LDS
//!   buffer (fitting 3 workgroups/CU) and `Q` streams from L0 cache to stay spill-free.

use super::*;
use crate::arch::{shuffle_xor_u32, wmma_f32_bf16};

/// Compile-time unroll over `0..16` so LLVM SROA keeps `o_acc: [[f32; 8]; 16]` in VGPRs (0 scratch).
macro_rules! for_16 {
    ($idx:ident => $body:block) => {{
        #[allow(non_upper_case_globals)]
        {
            {
                const $idx: usize = 0;
                $body
            }
            {
                const $idx: usize = 1;
                $body
            }
            {
                const $idx: usize = 2;
                $body
            }
            {
                const $idx: usize = 3;
                $body
            }
            {
                const $idx: usize = 4;
                $body
            }
            {
                const $idx: usize = 5;
                $body
            }
            {
                const $idx: usize = 6;
                $body
            }
            {
                const $idx: usize = 7;
                $body
            }
            {
                const $idx: usize = 8;
                $body
            }
            {
                const $idx: usize = 9;
                $body
            }
            {
                const $idx: usize = 10;
                $body
            }
            {
                const $idx: usize = 11;
                $body
            }
            {
                const $idx: usize = 12;
                $body
            }
            {
                const $idx: usize = 13;
                $body
            }
            {
                const $idx: usize = 14;
                $body
            }
            {
                const $idx: usize = 15;
                $body
            }
        }
    }};
}

/// Stride of transposed V tiles `[D, 40]` u16 (16-byte aligned rows for `ds_load_b128`).
const VT_STRIDE: i32 = 40;
/// Shared LDS elements for aliased `S_K` (`32 * 264 = 8448`) and `S_V_T` (`256 * 40 = 10240`).
const KV_ALIAS_ELEMS: usize = (ATTN_D * VT_STRIDE) as usize;
const VIS_VT72_ELEMS: usize = (80 * VT_STRIDE) as usize;
const VIS_VT64_ELEMS: usize = (VIS_D64 * VT_STRIDE) as usize;

/// Loads 16 contiguous `u16` (32 bytes, 16-byte aligned) as `[u16; 16]`.
#[inline(always)]
unsafe fn ld16_bf(p: *const u16) -> [u16; 16] {
    unsafe {
        let a = ld4(p);
        let b = ld4(p.add(8));
        core::mem::transmute::<[u32; 8], [u16; 16]>([
            a[0], a[1], a[2], a[3], b[0], b[1], b[2], b[3],
        ])
    }
}

/// Loads a `[tile_len, 256]` K tile into `s_k` (`[32, 264]`), zeroing tail rows.
#[inline(always)]
unsafe fn load_k_tile_d256(s_k: *mut u16, k_src: *const u16, row_stride: usize, tile_len: i32) {
    unsafe {
        let total_vec = tile_len * 32;
        let mut idx = tid();
        while idx < total_vec {
            let row = idx >> 5;
            let col8 = (idx & 31) << 3;
            let off = row as usize * row_stride + col8 as usize;
            let so = (row * ATTN_D_STRIDE + col8) as usize;
            st4(s_k.add(so), ld4(k_src.add(off)));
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
                idx += ntid();
            }
        }
    }
}

/// Loads a `[tile_len, 256]` V tile transposed into `s_vt` (`[256, 40]`), zeroing tail rows.
#[inline(always)]
unsafe fn load_vt_tile_d256(s_vt: *mut u16, v_src: *const u16, row_stride: usize, tile_len: i32) {
    unsafe {
        let total_vec = tile_len * 32;
        let mut idx = tid();
        while idx < total_vec {
            let row = idx >> 5;
            let col8 = (idx & 31) << 3;
            let v: [u16; 8] =
                core::mem::transmute(ld4(v_src.add(row as usize * row_stride + col8 as usize)));
            for c in 0..8usize {
                *s_vt.add(((col8 as usize) + c) * VT_STRIDE as usize + row as usize) = v[c];
            }
            idx += ntid();
        }
        let target_rows = if tile_len > 16 { ATTN_BK } else { 16 };
        if tile_len < target_rows {
            let full_vec = target_rows * 32;
            let mut idx = total_vec + tid();
            while idx < full_vec {
                let row = idx >> 5;
                let col8 = (idx & 31) << 3;
                for c in 0..8usize {
                    *s_vt.add(((col8 as usize) + c) * VT_STRIDE as usize + row as usize) = 0;
                }
                idx += ntid();
            }
        }
    }
}

/// Packs 8 f32 probabilities held across half-waves (`half=0`: even k, `half=1`: odd k)
/// into the 16-element bf16 operand B required by `wmma_f32_bf16`.
#[inline(always)]
fn pack_p16(p: &[f32; 8], half: i32) -> [u16; 16] {
    let mut out = [0u16; 16];
    for j in 0..4usize {
        let mine = pack_bf2(p[2 * j], p[2 * j + 1]);
        let peer = shuffle_xor_u32(mine, 16);
        let (even, odd) = if half == 0 {
            (mine, peer)
        } else {
            (peer, mine)
        };
        out[4 * j] = (even & 0xffff) as u16;
        out[4 * j + 1] = (odd & 0xffff) as u16;
        out[4 * j + 2] = (even >> 16) as u16;
        out[4 * j + 3] = (odd >> 16) as u16;
    }
    out
}

/// One FlashAttention-2 tile step (`tile_len <= 32`) for `D = 256` using aliased `s_kv` LDS.
#[inline(always)]
#[allow(clippy::too_many_arguments)]
unsafe fn tile_step_d256_wmma(
    s_kv: *mut u16,
    q_row_ptr: *const u16,
    act: bool,
    k_src: *const u16,
    v_src: *const u16,
    kv_row_stride: usize,
    o_acc: &mut [[f32; 8]; 16],
    m_i: &mut f32,
    l_i: &mut f32,
    l16: i32,
    half: i32,
    k_base: i32,
    tile_len: i32,
    q_tok: i32,
    is_causal: i32,
) {
    unsafe {
        // 1) Load K into aliased LDS and compute S^T = K @ Q^T [32 x 16].
        load_k_tile_d256(s_kv, k_src, kv_row_stride, tile_len);
        sync();

        let mut s0 = [0.0f32; 8];
        let mut s1 = [0.0f32; 8];
        for kc in 0..16usize {
            let q_cur = if act {
                ld16_bf(q_row_ptr.add(kc * 16))
            } else {
                [0u16; 16]
            };
            let k0 = ld16_bf(s_kv.add(l16 as usize * ATTN_D_STRIDE as usize + kc * 16));
            s0 = wmma_f32_bf16(k0, q_cur, s0);
            if tile_len > 16 {
                let k1 = ld16_bf(s_kv.add((16 + l16) as usize * ATTN_D_STRIDE as usize + kc * 16));
                s1 = wmma_f32_bf16(k1, q_cur, s1);
            }
        }

        // 2) Scale, mask, online softmax (single shuffle across half-waves).
        const SCALE: f32 = 0.0625;
        let mut rmax = NEG_BIG;
        for i in 0..8usize {
            let c0 = half + 2 * i as i32;
            let v0 = c0 < tile_len && (is_causal == 0 || k_base + c0 <= q_tok);
            s0[i] = if v0 { s0[i] * SCALE } else { NEG_BIG };
            rmax = fmaxf(rmax, s0[i]);

            let c1 = 16 + half + 2 * i as i32;
            let v1 = c1 < tile_len && (is_causal == 0 || k_base + c1 <= q_tok);
            s1[i] = if v1 { s1[i] * SCALE } else { NEG_BIG };
            rmax = fmaxf(rmax, s1[i]);
        }
        rmax = fmaxf(rmax, shuffle_xor_f32(rmax, 16));

        let has = rmax > NEG_THRESH;
        let m_new = if has { fmaxf(*m_i, rmax) } else { *m_i };
        let alpha = if has && *m_i > NEG_THRESH {
            expf(*m_i - m_new)
        } else if has {
            0.0
        } else {
            1.0
        };
        let mut p0 = [0.0f32; 8];
        let mut p1 = [0.0f32; 8];
        let mut l_tile = 0.0f32;
        for i in 0..8usize {
            p0[i] = if has && s0[i] > NEG_THRESH {
                expf(s0[i] - m_new)
            } else {
                0.0
            };
            p1[i] = if has && s1[i] > NEG_THRESH {
                expf(s1[i] - m_new)
            } else {
                0.0
            };
            l_tile += p0[i] + p1[i];
        }
        l_tile += shuffle_xor_f32(l_tile, 16);
        *l_i = *l_i * alpha + l_tile;
        *m_i = m_new;

        for_16!(db => {
            for i in 0..8usize {
                o_acc[db][i] *= alpha;
            }
        });

        // 3) Pack P and load V^T into the same LDS buffer, then compute O^T += V^T @ P^T.
        let p0_frag = pack_p16(&p0, half);
        let p1_frag = if tile_len > 16 {
            pack_p16(&p1, half)
        } else {
            [0u16; 16]
        };

        sync();
        load_vt_tile_d256(s_kv, v_src, kv_row_stride, tile_len);
        sync();

        for_16!(db => {
            let v0 = ld16_bf(s_kv.add((db * 16 + l16 as usize) * VT_STRIDE as usize));
            o_acc[db] = wmma_f32_bf16(v0, p0_frag, o_acc[db]);
        });
        if tile_len > 16 {
            for_16!(db => {
                let v1 = ld16_bf(s_kv.add((db * 16 + l16 as usize) * VT_STRIDE as usize + 16));
                o_acc[db] = wmma_f32_bf16(v1, p1_frag, o_acc[db]);
            });
        }
        sync();
    }
}

/// Stores gated BF16 output for one query row (`q_row = l16`) across half-waves with aligned u32 stores.
#[inline(always)]
unsafe fn store_o_gated_d256_wmma(
    gate_row: *const u16,
    out_row: *mut u16,
    o_acc: &[[f32; 8]; 16],
    l_i: f32,
    act: bool,
    half: i32,
) {
    unsafe {
        let inv_l = if l_i > 0.0 { 1.0 / l_i } else { 0.0 };
        for_16!(db => {
            for i in 0..8usize {
                let d_even = db * 16 + 2 * i;
                let y16 = if act {
                    let g = bf(*gate_row.add(d_even + half as usize));
                    to_bf((o_acc[db][i] * inv_l) * sigmoid(g)) as u32
                } else {
                    0
                };
                let peer16 = shuffle_xor_u32(y16, 16);
                if act && half == 0 {
                    st_u32(out_row.add(d_even), y16 | (peer16 << 16));
                }
            }
        });
    }
}

gpu_kernel! {
/// Prefix prefill, GQA 4:1. Grid (ceil(T / 16), num_kv_heads), block 128.
pub unsafe fn attn_prefill_d256_gqa4_tc_kernel(
    q: *const u16,
    gate: *const u16,
    k_cache: *const u16,
    v_cache: *const u16,
    out: *mut u16,
    t_len: i32,
    num_q_heads: i32,
    is_causal: i32,
) {
    unsafe {
        shared_mem!(attn_prefill_d256_gqa4_tc_kernel; s_kv: [u16; KV_ALIAS_ELEMS]);
        let wid = tid() >> 5;
        let lane = tid() & 31;
        let l16 = lane & 15;
        let half = lane >> 4;
        let kh = bid_y();

        let warp_q0 = (bid_x() * ATTN_PREFILL_WARPS + wid) * 4;
        let q_tok = warp_q0 + (l16 >> 2);
        let qh = kh * 4 + (l16 & 3);
        let act = q_tok < t_len;
        let q_off = if act {
            (q_tok as usize * num_q_heads as usize + qh as usize) * ATTN_D as usize
        } else {
            0
        };
        let q_row = q.add(q_off);

        let mut o_acc = [[0.0f32; 8]; 16];
        let mut m_i = NEG_BIG;
        let mut l_i = 0.0f32;

        let head = kh as usize * t_len as usize * ATTN_D as usize;
        let kh_k = k_cache.add(head);
        let kh_v = v_cache.add(head);
        let max_k = if is_causal != 0 {
            t_len.min((bid_x() + 1) * (ATTN_PREFILL_WARPS * 4))
        } else {
            t_len
        };

        let mut k_base = 0;
        while k_base < max_k {
            let tile_len = ATTN_BK.min(max_k - k_base);
            let off = k_base as usize * ATTN_D as usize;
            tile_step_d256_wmma(
                s_kv,
                q_row,
                act,
                kh_k.add(off),
                kh_v.add(off),
                ATTN_D as usize,
                &mut o_acc,
                &mut m_i,
                &mut l_i,
                l16,
                half,
                k_base,
                tile_len,
                q_tok,
                is_causal,
            );
            k_base += ATTN_BK;
        }

        store_o_gated_d256_wmma(gate.add(q_off), out.add(q_off), &o_acc, l_i, act, half);
    }
}
}

gpu_kernel! {
/// Ragged multi-prefix prefill, GQA 4:1. Grid (ceil(max_p_len / 16), num_prefixes * num_kv_heads), block 128.
pub unsafe fn attn_prefill_d256_gqa4_ragged_tc_kernel(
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
        let bk = bid_y();
        let b = bk / num_kv_heads;
        let kh = bk % num_kv_heads;
        if b >= num_prefixes {
            return;
        }
        let p_start = *cu_seqlens.add(b as usize);
        let p_len = *cu_seqlens.add(b as usize + 1) - p_start;
        let q_block_start = bid_x() * (ATTN_PREFILL_WARPS * 4);
        if q_block_start >= p_len {
            return;
        }
        shared_mem!(attn_prefill_d256_gqa4_ragged_tc_kernel; s_kv: [u16; KV_ALIAS_ELEMS]);
        let wid = tid() >> 5;
        let lane = tid() & 31;
        let l16 = lane & 15;
        let half = lane >> 4;

        let warp_q0 = q_block_start + wid * 4;
        let q_loc = warp_q0 + (l16 >> 2);
        let qh = kh * 4 + (l16 & 3);
        let act = q_loc < p_len;
        let q_glob = p_start + q_loc;
        let q_off = if act {
            (q_glob as usize * num_q_heads as usize + qh as usize) * ATTN_D as usize
        } else {
            0
        };
        let q_row = q.add(q_off);

        let mut o_acc = [[0.0f32; 8]; 16];
        let mut m_i = NEG_BIG;
        let mut l_i = 0.0f32;

        let head = kh as usize * p_len as usize * ATTN_D as usize;
        let kh_k = (*k_ptrs.add(b as usize)).add(head);
        let kh_v = (*v_ptrs.add(b as usize)).add(head);
        let max_k = if is_causal != 0 {
            p_len.min(q_block_start + ATTN_PREFILL_WARPS * 4)
        } else {
            p_len
        };

        let mut k_base = 0;
        while k_base < max_k {
            let tile_len = ATTN_BK.min(max_k - k_base);
            let off = k_base as usize * ATTN_D as usize;
            tile_step_d256_wmma(
                s_kv,
                q_row,
                act,
                kh_k.add(off),
                kh_v.add(off),
                ATTN_D as usize,
                &mut o_acc,
                &mut m_i,
                &mut l_i,
                l16,
                half,
                k_base,
                tile_len,
                q_loc,
                is_causal,
            );
            k_base += ATTN_BK;
        }

        store_o_gated_d256_wmma(gate.add(q_off), out.add(q_off), &o_acc, l_i, act, half);
    }
}
}

gpu_kernel! {
/// Ragged suffix attention with split KV, GQA 4:1. Grid (ceil(max_branch_len / 8), num_branches * num_kv_heads), block 64.
pub unsafe fn attn_suffix_splitkv_d256_gqa4_tc_kernel(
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
        let bk = bid_y();
        let b = bk / num_kv_heads;
        let kh = bk % num_kv_heads;
        if b >= num_branches {
            return;
        }
        let s_start = *cu_seqlens.add(b as usize);
        let s_len = *cu_seqlens.add(b as usize + 1) - s_start;
        let q_block_start = bid_x() * (ATTN_SUFFIX_WARPS * 4);
        if q_block_start >= s_len {
            return;
        }
        shared_mem!(attn_suffix_splitkv_d256_gqa4_tc_kernel; s_kv: [u16; KV_ALIAS_ELEMS]);
        let wid = tid() >> 5;
        let lane = tid() & 31;
        let l16 = lane & 15;
        let half = lane >> 4;

        let warp_q0 = q_block_start + wid * 4;
        let q_loc = warp_q0 + (l16 >> 2);
        let qh = kh * 4 + (l16 & 3);
        let act = q_loc < s_len;
        let q_glob = s_start + q_loc;
        let q_off = if act {
            (q_glob as usize * num_q_heads as usize + qh as usize) * ATTN_D as usize
        } else {
            0
        };
        let q_row = q_suf.add(q_off);

        let mut o_acc = [[0.0f32; 8]; 16];
        let mut m_i = NEG_BIG;
        let mut l_i = 0.0f32;

        // Stage 1: shared head-major prefix KV (never masked).
        let p_b = *prefix_lens.add(b as usize);
        let head = kh as usize * p_b as usize * ATTN_D as usize;
        let p_k_head = (*prefix_k_ptrs.add(b as usize)).add(head);
        let p_v_head = (*prefix_v_ptrs.add(b as usize)).add(head);
        let mut k_base = 0;
        while k_base < p_b {
            let tile_len = ATTN_BK.min(p_b - k_base);
            let off = k_base as usize * ATTN_D as usize;
            tile_step_d256_wmma(
                s_kv,
                q_row,
                act,
                p_k_head.add(off),
                p_v_head.add(off),
                ATTN_D as usize,
                &mut o_acc,
                &mut m_i,
                &mut l_i,
                l16,
                half,
                k_base,
                tile_len,
                q_loc,
                0,
            );
            k_base += ATTN_BK;
        }

        // Stage 2: own suffix KV (token-major).
        let max_sk = if is_causal != 0 {
            s_len.min(q_block_start + ATTN_SUFFIX_WARPS * 4)
        } else {
            s_len
        };
        let row_stride = num_kv_heads as usize * ATTN_D as usize;
        let mut k_base = 0;
        while k_base < max_sk {
            let tile_len = ATTN_BK.min(max_sk - k_base);
            let off = (s_start + k_base) as usize * row_stride + kh as usize * ATTN_D as usize;
            tile_step_d256_wmma(
                s_kv,
                q_row,
                act,
                k_suf.add(off),
                v_suf.add(off),
                row_stride,
                &mut o_acc,
                &mut m_i,
                &mut l_i,
                l16,
                half,
                k_base,
                tile_len,
                q_loc,
                is_causal,
            );
            k_base += ATTN_BK;
        }

        store_o_gated_d256_wmma(gate_suf.add(q_off), out_suf.add(q_off), &o_acc, l_i, act, half);
    }
}
}

gpu_kernel! {
/// Prefix prefill, GQA 6:1 (`mammoth-1`: 24 Q / 4 KV). Grid (ceil(T / 8), num_kv_heads), block 96.
pub unsafe fn attn_prefill_d256_gqa6_tc_kernel(
    q: *const u16,
    gate: *const u16,
    k_cache: *const u16,
    v_cache: *const u16,
    out: *mut u16,
    t_len: i32,
    num_q_heads: i32,
    is_causal: i32,
) {
    unsafe {
        shared_mem!(attn_prefill_d256_gqa6_tc_kernel; s_kv: [u16; KV_ALIAS_ELEMS]);
        let wid = tid() >> 5;
        let lane = tid() & 31;
        let l16 = lane & 15;
        let half = lane >> 4;
        let kh = bid_y();

        let q_block_start = bid_x() * ATTN_GQA6_BQ;
        let q_tok = q_block_start + (l16 >> 1);
        let qh = kh * 6 + wid * 2 + (l16 & 1);
        let act = q_tok < t_len;
        let q_off = if act {
            (q_tok as usize * num_q_heads as usize + qh as usize) * ATTN_D as usize
        } else {
            0
        };
        let q_row = q.add(q_off);

        let mut o_acc = [[0.0f32; 8]; 16];
        let mut m_i = NEG_BIG;
        let mut l_i = 0.0f32;

        let head = kh as usize * t_len as usize * ATTN_D as usize;
        let kh_k = k_cache.add(head);
        let kh_v = v_cache.add(head);
        let max_k = if is_causal != 0 {
            t_len.min((bid_x() + 1) * ATTN_GQA6_BQ)
        } else {
            t_len
        };

        let mut k_base = 0;
        while k_base < max_k {
            let tile_len = ATTN_BK.min(max_k - k_base);
            let off = k_base as usize * ATTN_D as usize;
            tile_step_d256_wmma(
                s_kv,
                q_row,
                act,
                kh_k.add(off),
                kh_v.add(off),
                ATTN_D as usize,
                &mut o_acc,
                &mut m_i,
                &mut l_i,
                l16,
                half,
                k_base,
                tile_len,
                q_tok,
                is_causal,
            );
            k_base += ATTN_BK;
        }

        store_o_gated_d256_wmma(gate.add(q_off), out.add(q_off), &o_acc, l_i, act, half);
    }
}
}

gpu_kernel! {
/// Ragged multi-prefix prefill, GQA 6:1 (`mammoth-1`). Grid (ceil(max_p_len / 8), num_prefixes * num_kv_heads), block 96.
pub unsafe fn attn_prefill_d256_gqa6_ragged_tc_kernel(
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
        let bk = bid_y();
        let b = bk / num_kv_heads;
        let kh = bk % num_kv_heads;
        if b >= num_prefixes {
            return;
        }
        let p_start = *cu_seqlens.add(b as usize);
        let p_len = *cu_seqlens.add(b as usize + 1) - p_start;
        let q_block_start = bid_x() * ATTN_GQA6_BQ;
        if q_block_start >= p_len {
            return;
        }
        shared_mem!(attn_prefill_d256_gqa6_ragged_tc_kernel; s_kv: [u16; KV_ALIAS_ELEMS]);
        let wid = tid() >> 5;
        let lane = tid() & 31;
        let l16 = lane & 15;
        let half = lane >> 4;

        let q_loc = q_block_start + (l16 >> 1);
        let qh = kh * 6 + wid * 2 + (l16 & 1);
        let act = q_loc < p_len;
        let q_glob = p_start + q_loc;
        let q_off = if act {
            (q_glob as usize * num_q_heads as usize + qh as usize) * ATTN_D as usize
        } else {
            0
        };
        let q_row = q.add(q_off);

        let mut o_acc = [[0.0f32; 8]; 16];
        let mut m_i = NEG_BIG;
        let mut l_i = 0.0f32;

        let head = kh as usize * p_len as usize * ATTN_D as usize;
        let kh_k = (*k_ptrs.add(b as usize)).add(head);
        let kh_v = (*v_ptrs.add(b as usize)).add(head);
        let max_k = if is_causal != 0 {
            p_len.min(q_block_start + ATTN_GQA6_BQ)
        } else {
            p_len
        };

        let mut k_base = 0;
        while k_base < max_k {
            let tile_len = ATTN_BK.min(max_k - k_base);
            let off = k_base as usize * ATTN_D as usize;
            tile_step_d256_wmma(
                s_kv,
                q_row,
                act,
                kh_k.add(off),
                kh_v.add(off),
                ATTN_D as usize,
                &mut o_acc,
                &mut m_i,
                &mut l_i,
                l16,
                half,
                k_base,
                tile_len,
                q_loc,
                is_causal,
            );
            k_base += ATTN_BK;
        }

        store_o_gated_d256_wmma(gate.add(q_off), out.add(q_off), &o_acc, l_i, act, half);
    }
}
}

gpu_kernel! {
/// Ragged suffix attention with split KV, GQA 6:1 (`mammoth-1`). Grid (ceil(max_branch_len / 8), num_branches * num_kv_heads), block 96.
pub unsafe fn attn_suffix_splitkv_d256_gqa6_tc_kernel(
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
        let bk = bid_y();
        let b = bk / num_kv_heads;
        let kh = bk % num_kv_heads;
        if b >= num_branches {
            return;
        }
        let s_start = *cu_seqlens.add(b as usize);
        let s_len = *cu_seqlens.add(b as usize + 1) - s_start;
        let q_block_start = bid_x() * ATTN_GQA6_BQ;
        if q_block_start >= s_len {
            return;
        }
        shared_mem!(attn_suffix_splitkv_d256_gqa6_tc_kernel; s_kv: [u16; KV_ALIAS_ELEMS]);
        let wid = tid() >> 5;
        let lane = tid() & 31;
        let l16 = lane & 15;
        let half = lane >> 4;

        let q_loc = q_block_start + (l16 >> 1);
        let qh = kh * 6 + wid * 2 + (l16 & 1);
        let act = q_loc < s_len;
        let q_glob = s_start + q_loc;
        let q_off = if act {
            (q_glob as usize * num_q_heads as usize + qh as usize) * ATTN_D as usize
        } else {
            0
        };
        let q_row = q_suf.add(q_off);

        let mut o_acc = [[0.0f32; 8]; 16];
        let mut m_i = NEG_BIG;
        let mut l_i = 0.0f32;

        // Stage 1: shared head-major prefix KV.
        let p_b = *prefix_lens.add(b as usize);
        let head = kh as usize * p_b as usize * ATTN_D as usize;
        let p_k_head = (*prefix_k_ptrs.add(b as usize)).add(head);
        let p_v_head = (*prefix_v_ptrs.add(b as usize)).add(head);
        let mut k_base = 0;
        while k_base < p_b {
            let tile_len = ATTN_BK.min(p_b - k_base);
            let off = k_base as usize * ATTN_D as usize;
            tile_step_d256_wmma(
                s_kv,
                q_row,
                act,
                p_k_head.add(off),
                p_v_head.add(off),
                ATTN_D as usize,
                &mut o_acc,
                &mut m_i,
                &mut l_i,
                l16,
                half,
                k_base,
                tile_len,
                q_loc,
                0,
            );
            k_base += ATTN_BK;
        }

        // Stage 2: own suffix KV.
        let max_sk = if is_causal != 0 {
            s_len.min(q_block_start + ATTN_GQA6_BQ)
        } else {
            s_len
        };
        let row_stride = num_kv_heads as usize * ATTN_D as usize;
        let mut k_base = 0;
        while k_base < max_sk {
            let tile_len = ATTN_BK.min(max_sk - k_base);
            let off = (s_start + k_base) as usize * row_stride + kh as usize * ATTN_D as usize;
            tile_step_d256_wmma(
                s_kv,
                q_row,
                act,
                k_suf.add(off),
                v_suf.add(off),
                row_stride,
                &mut o_acc,
                &mut m_i,
                &mut l_i,
                l16,
                half,
                k_base,
                tile_len,
                q_loc,
                is_causal,
            );
            k_base += ATTN_BK;
        }

        store_o_gated_d256_wmma(gate_suf.add(q_off), out_suf.add(q_off), &o_acc, l_i, act, half);
    }
}
}

gpu_kernel! {
/// Vision bidirectional varlen attention, head_dim 72 padded to 80 for WMMA.
/// Grid (ceil(max_seg_len / 64), num_segs * num_heads), block 128.
pub unsafe fn vision_attn_varlen_d72_tc_kernel(
    q: *const u16,
    k: *const u16,
    v: *const u16,
    cu_seqlens: *const i32,
    out: *mut u16,
    num_segs: i32,
    num_heads: i32,
) {
    unsafe {
        let sh = bid_y();
        let seg = sh / num_heads;
        let h = sh % num_heads;
        if seg >= num_segs {
            return;
        }
        let s_start = *cu_seqlens.add(seg as usize);
        let s_len = *cu_seqlens.add(seg as usize + 1) - s_start;
        let q_block_start = bid_x() * VIS_BQ;
        if q_block_start >= s_len {
            return;
        }
        shared_mem!(vision_attn_varlen_d72_tc_kernel; s_k: [u16; VIS_TILE_ELEMS], s_vt: [u16; VIS_VT72_ELEMS]);
        let wid = tid() >> 5;
        let lane = tid() & 31;
        let l16 = lane & 15;
        let half = lane >> 4;

        let q_loc = q_block_start + wid * 16 + l16;
        let act = q_loc < s_len;
        let q_glob = s_start + q_loc;
        let q_off = if act {
            (q_glob as usize * num_heads as usize + h as usize) * VIS_D as usize
        } else {
            0
        };
        let qp = q.add(q_off);

        // Keep Q [16, 72] in registers (5 chunks of 16; columns 72..79 zeroed).
        let mut q_frag = [[0u16; 16]; 5];
        if act {
            for kc in 0..4usize {
                q_frag[kc] = ld16_bf(qp.add(kc * 16));
            }
            let tail: [u16; 8] = core::mem::transmute(ld4(qp.add(64)));
            for c in 0..8usize {
                q_frag[4][c] = tail[c];
            }
        }

        let mut o_acc = [[0.0f32; 8]; 5];
        let mut m_i = NEG_BIG;
        let mut l_i = 0.0f32;
        const SCALE: f32 = 0.11785113019775793; // 1 / sqrt(72)

        // Zero padded columns 72..79 of s_vt once.
        {
            let mut idx = tid();
            while idx < 8 * VT_STRIDE {
                let d = 72 + idx / VT_STRIDE;
                let r = idx % VT_STRIDE;
                *s_vt.add((d * VT_STRIDE + r) as usize) = 0;
                idx += ntid();
            }
        }

        let mut k_base = 0;
        while k_base < s_len {
            let tile_len = VIS_BK.min(s_len - k_base);
            let total_vec = tile_len * VIS_VEC8;
            let mut idx = tid();
            while idx < total_vec {
                let row = idx / VIS_VEC8;
                let col8 = (idx - row * VIS_VEC8) * 8;
                let off = ((s_start + k_base + row) as usize * num_heads as usize + h as usize)
                    * VIS_D as usize
                    + col8 as usize;
                st4(s_k.add((row * VIS_D_STRIDE + col8) as usize), ld4(k.add(off)));
                let vv: [u16; 8] = core::mem::transmute(ld4(v.add(off)));
                for c in 0..8usize {
                    *s_vt.add((col8 as usize + c) * VT_STRIDE as usize + row as usize) = vv[c];
                }
                idx += ntid();
            }
            if tid() < VIS_BK {
                st4(s_k.add((tid() * VIS_D_STRIDE + 72) as usize), [0; 4]);
            }
            if tile_len < VIS_BK {
                let full_vec = VIS_BK * VIS_VEC8;
                let mut idx = total_vec + tid();
                while idx < full_vec {
                    let row = idx / VIS_VEC8;
                    let col8 = (idx - row * VIS_VEC8) * 8;
                    st4(s_k.add((row * VIS_D_STRIDE + col8) as usize), [0; 4]);
                    for c in 0..8usize {
                        *s_vt.add((col8 as usize + c) * VT_STRIDE as usize + row as usize) = 0;
                    }
                    idx += ntid();
                }
            }
            sync();

            let mut s0 = [0.0f32; 8];
            let mut s1 = [0.0f32; 8];
            for kc in 0..5usize {
                let k0 = ld16_bf(s_k.add(l16 as usize * VIS_D_STRIDE as usize + kc * 16));
                s0 = wmma_f32_bf16(k0, q_frag[kc], s0);
                if tile_len > 16 {
                    let k1 = ld16_bf(s_k.add((16 + l16) as usize * VIS_D_STRIDE as usize + kc * 16));
                    s1 = wmma_f32_bf16(k1, q_frag[kc], s1);
                }
            }

            let mut rmax = NEG_BIG;
            for i in 0..8usize {
                let c0 = half + 2 * i as i32;
                s0[i] = if c0 < tile_len { s0[i] * SCALE } else { NEG_BIG };
                rmax = fmaxf(rmax, s0[i]);

                let c1 = 16 + half + 2 * i as i32;
                s1[i] = if c1 < tile_len { s1[i] * SCALE } else { NEG_BIG };
                rmax = fmaxf(rmax, s1[i]);
            }
            rmax = fmaxf(rmax, shuffle_xor_f32(rmax, 16));

            let m_new = fmaxf(m_i, rmax);
            let alpha = if m_i > NEG_THRESH {
                expf(m_i - m_new)
            } else {
                0.0
            };
            let mut p0 = [0.0f32; 8];
            let mut p1 = [0.0f32; 8];
            let mut l_tile = 0.0f32;
            for i in 0..8usize {
                p0[i] = if s0[i] > NEG_THRESH { expf(s0[i] - m_new) } else { 0.0 };
                p1[i] = if s1[i] > NEG_THRESH { expf(s1[i] - m_new) } else { 0.0 };
                l_tile += p0[i] + p1[i];
            }
            l_tile += shuffle_xor_f32(l_tile, 16);
            l_i = l_i * alpha + l_tile;
            m_i = m_new;

            for db in 0..5usize {
                for i in 0..8usize {
                    o_acc[db][i] *= alpha;
                }
            }

            let p0_frag = pack_p16(&p0, half);
            for db in 0..5usize {
                let v0 = ld16_bf(s_vt.add((db * 16 + l16 as usize) * VT_STRIDE as usize));
                o_acc[db] = wmma_f32_bf16(v0, p0_frag, o_acc[db]);
            }
            if tile_len > 16 {
                let p1_frag = pack_p16(&p1, half);
                for db in 0..5usize {
                    let v1 = ld16_bf(s_vt.add((db * 16 + l16 as usize) * VT_STRIDE as usize + 16));
                    o_acc[db] = wmma_f32_bf16(v1, p1_frag, o_acc[db]);
                }
            }
            sync();
            k_base += VIS_BK;
        }

        let inv_l = if l_i > 0.0 { 1.0 / l_i } else { 0.0 };
        let op = out.add(q_off);
        for db in 0..5usize {
            for i in 0..8usize {
                let d_even = db * 16 + 2 * i;
                if d_even < VIS_D as usize {
                    let y16 = if act { to_bf(o_acc[db][i] * inv_l) as u32 } else { 0 };
                    let peer16 = shuffle_xor_u32(y16, 16);
                    if act && half == 0 {
                        st_u32(op.add(d_even), y16 | (peer16 << 16));
                    }
                }
            }
        }
    }
}
}

gpu_kernel! {
/// Vision bidirectional varlen attention, head_dim 64 (`joey-1` ViT).
/// Grid (ceil(max_seg_len / 64), num_segs * num_heads), block 128.
pub unsafe fn vision_attn_varlen_d64_tc_kernel(
    q: *const u16,
    k: *const u16,
    v: *const u16,
    cu_seqlens: *const i32,
    out: *mut u16,
    num_segs: i32,
    num_heads: i32,
) {
    unsafe {
        let sh = bid_y();
        let seg = sh / num_heads;
        let h = sh % num_heads;
        if seg >= num_segs {
            return;
        }
        let s_start = *cu_seqlens.add(seg as usize);
        let s_len = *cu_seqlens.add(seg as usize + 1) - s_start;
        let q_block_start = bid_x() * VIS_BQ;
        if q_block_start >= s_len {
            return;
        }
        shared_mem!(vision_attn_varlen_d64_tc_kernel; s_k: [u16; VIS_TILE64_ELEMS], s_vt: [u16; VIS_VT64_ELEMS]);
        let wid = tid() >> 5;
        let lane = tid() & 31;
        let l16 = lane & 15;
        let half = lane >> 4;

        let q_loc = q_block_start + wid * 16 + l16;
        let act = q_loc < s_len;
        let q_glob = s_start + q_loc;
        let q_off = if act {
            (q_glob as usize * num_heads as usize + h as usize) * VIS_D64 as usize
        } else {
            0
        };
        let qp = q.add(q_off);

        let mut q_frag = [[0u16; 16]; 4];
        if act {
            for kc in 0..4usize {
                q_frag[kc] = ld16_bf(qp.add(kc * 16));
            }
        }

        let mut o_acc = [[0.0f32; 8]; 4];
        let mut m_i = NEG_BIG;
        let mut l_i = 0.0f32;
        const SCALE: f32 = 0.125; // 1 / sqrt(64)

        let mut k_base = 0;
        while k_base < s_len {
            let tile_len = VIS_BK.min(s_len - k_base);
            let total_vec = tile_len * VIS_VEC8_64;
            let mut idx = tid();
            while idx < total_vec {
                let row = idx >> 3;
                let col8 = (idx & 7) << 3;
                let off = ((s_start + k_base + row) as usize * num_heads as usize + h as usize)
                    * VIS_D64 as usize
                    + col8 as usize;
                st4(s_k.add((row * VIS_D64_STRIDE + col8) as usize), ld4(k.add(off)));
                let vv: [u16; 8] = core::mem::transmute(ld4(v.add(off)));
                for c in 0..8usize {
                    *s_vt.add((col8 as usize + c) * VT_STRIDE as usize + row as usize) = vv[c];
                }
                idx += ntid();
            }
            if tile_len < VIS_BK {
                let full_vec = VIS_BK * VIS_VEC8_64;
                let mut idx = total_vec + tid();
                while idx < full_vec {
                    let row = idx >> 3;
                    let col8 = (idx & 7) << 3;
                    st4(s_k.add((row * VIS_D64_STRIDE + col8) as usize), [0; 4]);
                    for c in 0..8usize {
                        *s_vt.add((col8 as usize + c) * VT_STRIDE as usize + row as usize) = 0;
                    }
                    idx += ntid();
                }
            }
            sync();

            let mut s0 = [0.0f32; 8];
            let mut s1 = [0.0f32; 8];
            for kc in 0..4usize {
                let k0 = ld16_bf(s_k.add(l16 as usize * VIS_D64_STRIDE as usize + kc * 16));
                s0 = wmma_f32_bf16(k0, q_frag[kc], s0);
                if tile_len > 16 {
                    let k1 = ld16_bf(s_k.add((16 + l16) as usize * VIS_D64_STRIDE as usize + kc * 16));
                    s1 = wmma_f32_bf16(k1, q_frag[kc], s1);
                }
            }

            let mut rmax = NEG_BIG;
            for i in 0..8usize {
                let c0 = half + 2 * i as i32;
                s0[i] = if c0 < tile_len { s0[i] * SCALE } else { NEG_BIG };
                rmax = fmaxf(rmax, s0[i]);

                let c1 = 16 + half + 2 * i as i32;
                s1[i] = if c1 < tile_len { s1[i] * SCALE } else { NEG_BIG };
                rmax = fmaxf(rmax, s1[i]);
            }
            rmax = fmaxf(rmax, shuffle_xor_f32(rmax, 16));

            let m_new = fmaxf(m_i, rmax);
            let alpha = if m_i > NEG_THRESH {
                expf(m_i - m_new)
            } else {
                0.0
            };
            let mut p0 = [0.0f32; 8];
            let mut p1 = [0.0f32; 8];
            let mut l_tile = 0.0f32;
            for i in 0..8usize {
                p0[i] = if s0[i] > NEG_THRESH { expf(s0[i] - m_new) } else { 0.0 };
                p1[i] = if s1[i] > NEG_THRESH { expf(s1[i] - m_new) } else { 0.0 };
                l_tile += p0[i] + p1[i];
            }
            l_tile += shuffle_xor_f32(l_tile, 16);
            l_i = l_i * alpha + l_tile;
            m_i = m_new;

            for db in 0..4usize {
                for i in 0..8usize {
                    o_acc[db][i] *= alpha;
                }
            }

            let p0_frag = pack_p16(&p0, half);
            for db in 0..4usize {
                let v0 = ld16_bf(s_vt.add((db * 16 + l16 as usize) * VT_STRIDE as usize));
                o_acc[db] = wmma_f32_bf16(v0, p0_frag, o_acc[db]);
            }
            if tile_len > 16 {
                let p1_frag = pack_p16(&p1, half);
                for db in 0..4usize {
                    let v1 = ld16_bf(s_vt.add((db * 16 + l16 as usize) * VT_STRIDE as usize + 16));
                    o_acc[db] = wmma_f32_bf16(v1, p1_frag, o_acc[db]);
                }
            }
            sync();
            k_base += VIS_BK;
        }

        let inv_l = if l_i > 0.0 { 1.0 / l_i } else { 0.0 };
        let op = out.add(q_off);
        for db in 0..4usize {
            for i in 0..8usize {
                let d_even = db * 16 + 2 * i;
                let y16 = if act { to_bf(o_acc[db][i] * inv_l) as u32 } else { 0 };
                let peer16 = shuffle_xor_u32(y16, 16);
                if act && half == 0 {
                    st_u32(op.add(d_even), y16 | (peer16 << 16));
                }
            }
        }
    }
}
}
