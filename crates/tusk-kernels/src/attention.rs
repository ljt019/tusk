//! Block-bidirectional full attention (head_dim 256, GQA) and the vision tower's bidirectional
//! varlen attention (head_dim 72): BF16 tensor-core FlashAttention-2 with `mma.sync m16n8k16` and
//! `ldmatrix`, plus scalar fallbacks for GQA ratios other than 4:1.
//!
//! GQA 4:1 packs 4 query tokens x 4 query heads into the MMA's 16 rows; P stays in registers and
//! feeds the P @ V MMA directly. Shared tiles use padded row strides (+8 bf16) so `ldmatrix` is
//! bank-conflict free.

use crate::common::*;
use core::ptr::addr_of_mut;
use cuda_device::wmma::{ldmatrix_x2, ldmatrix_x2_trans, mma_m16n8k16_f32_bf16};
use cuda_device::{SharedArray, kernel, launch_bounds, warp};

const ATTN_D: i32 = 256;
const ATTN_D_STRIDE: i32 = 264;
const ATTN_BK: i32 = 32;
const ATTN_PREFILL_WARPS: i32 = 4;
const ATTN_SUFFIX_WARPS: i32 = 2;
const ATTN_GQA6_WARPS: i32 = 3;
const ATTN_GQA6_BQ: i32 = 8;
const ATTN_WARPS_GEN: i32 = 4;

const TILE_ELEMS: usize = (ATTN_BK * ATTN_D_STRIDE) as usize;
const GEN_TILE_ELEMS: usize = (ATTN_BK * ATTN_D) as usize;

const VIS_D: i32 = 72;
const VIS_D_STRIDE: i32 = 88;
const VIS_VEC8: i32 = VIS_D / 8;
const VIS_BK: i32 = 32;
const VIS_WARPS: i32 = 4;
const VIS_BQ: i32 = VIS_WARPS * 16;
const VIS_TILE_ELEMS: usize = (VIS_BK * VIS_D_STRIDE) as usize;

const VIS_D64: i32 = 64;
const VIS_D64_STRIDE: i32 = 72;
const VIS_VEC8_64: i32 = VIS_D64 / 8;
const VIS_TILE64_ELEMS: usize = (VIS_BK * VIS_D64_STRIDE) as usize;

const NEG_BIG: f32 = -1e30;
const NEG_THRESH: f32 = -1e29;

/// Requests full unrolling of the enclosing loop (what `#[unroll]` expands to; usable in helpers).
macro_rules! unroll {
    () => {
        ::cuda_device::thread::__unroll_config(const { ::cuda_device::thread::__unroll_factor(0) });
    };
}

#[inline(always)]
unsafe fn ldm_x2(p: *const u16) -> [u32; 2] {
    unsafe { ldmatrix_x2(p as *const u32) }
}
#[inline(always)]
unsafe fn ldm_x2_t(p: *const u16) -> [u32; 2] {
    unsafe { ldmatrix_x2_trans(p as *const u32) }
}
#[inline(always)]
unsafe fn mma(c: [f32; 4], a: [u32; 4], b: [u32; 2]) -> [f32; 4] {
    unsafe { mma_m16n8k16_f32_bf16(c, a, b) }
}
#[inline(always)]
unsafe fn ld_u32(p: *const u16) -> u32 {
    unsafe { *(p as *const u32) }
}
#[inline(always)]
unsafe fn st_u32(p: *mut u16, v: u32) {
    unsafe { *(p as *mut u32) = v };
}
#[inline(always)]
fn shfl_xor(v: f32, m: u32) -> f32 {
    warp::shuffle_xor_f32(v, m)
}

/// Loads a [tile_len, 256] K/V tile (row r at `k_src(r)`) into padded shared tiles, zeroing tail
/// rows so padded MMA lanes never see garbage.
#[inline(always)]
unsafe fn load_kv_tile_d256(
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

/// Online-softmax state of the two MMA row halves a lane holds.
#[derive(Clone, Copy)]
struct RowState {
    m0: f32,
    l0: f32,
    m1: f32,
    l1: f32,
}

/// One FlashAttention-2 step over a [<=32, 256] K/V tile for 16 query rows per warp.
#[inline(always)]
unsafe fn tile_step_d256(
    s_k: *const u16,
    s_v: *const u16,
    q_frag: &[[u32; 4]; 16],
    o_acc: &mut [[f32; 4]; 32],
    st: &mut RowState,
    lane: i32,
    k_base: i32,
    tile_len: i32,
    q_tok0: i32,
    q_tok1: i32,
    is_causal: i32,
) {
    unsafe {
        let t4 = lane & 3;
        let mut s_val = [[0.0f32; 4]; 4];

        // 1) S = Q @ K^T [16 x 32]
        let k_row_lane = lane & 7;
        let k_col_hi = ((lane >> 3) & 1) << 3;
        for kc in 0..16 {
            unroll!();
            let k_col_off = kc * 16 + k_col_hi;
            for nb in 0..4 {
                unroll!();
                let b =
                    ldm_x2(s_k.add(((nb * 8 + k_row_lane) * ATTN_D_STRIDE + k_col_off) as usize));
                s_val[nb as usize] = mma(s_val[nb as usize], q_frag[kc as usize], b);
            }
        }

        // 2) Scale, mask, online softmax
        const SCALE: f32 = 0.0625;
        let mut rmax0 = NEG_BIG;
        let mut rmax1 = NEG_BIG;
        for nb in 0..4 {
            unroll!();
            let c0 = nb * 8 + 2 * t4;
            let c1 = c0 + 1;
            let v0_0 = c0 < tile_len && (is_causal == 0 || k_base + c0 <= q_tok0);
            let v0_1 = c1 < tile_len && (is_causal == 0 || k_base + c1 <= q_tok0);
            let v1_0 = c0 < tile_len && (is_causal == 0 || k_base + c0 <= q_tok1);
            let v1_1 = c1 < tile_len && (is_causal == 0 || k_base + c1 <= q_tok1);
            let s = &mut s_val[nb as usize];
            s[0] = if v0_0 { s[0] * SCALE } else { NEG_BIG };
            s[1] = if v0_1 { s[1] * SCALE } else { NEG_BIG };
            s[2] = if v1_0 { s[2] * SCALE } else { NEG_BIG };
            s[3] = if v1_1 { s[3] * SCALE } else { NEG_BIG };
            rmax0 = fmaxf(rmax0, fmaxf(s[0], s[1]));
            rmax1 = fmaxf(rmax1, fmaxf(s[2], s[3]));
        }
        rmax0 = fmaxf(rmax0, shfl_xor(rmax0, 1));
        rmax0 = fmaxf(rmax0, shfl_xor(rmax0, 2));
        rmax1 = fmaxf(rmax1, shfl_xor(rmax1, 1));
        rmax1 = fmaxf(rmax1, shfl_xor(rmax1, 2));

        let has0 = rmax0 > NEG_THRESH;
        let m_new0 = if has0 { fmaxf(st.m0, rmax0) } else { st.m0 };
        let alpha0 = if has0 && st.m0 > NEG_THRESH {
            expf(st.m0 - m_new0)
        } else if has0 {
            0.0
        } else {
            1.0
        };
        let mut p0 = [[0.0f32; 2]; 4];
        let mut l_tile0 = 0.0f32;
        for nb in 0..4 {
            unroll!();
            let s = s_val[nb];
            p0[nb][0] = if has0 && s[0] > NEG_THRESH {
                expf(s[0] - m_new0)
            } else {
                0.0
            };
            p0[nb][1] = if has0 && s[1] > NEG_THRESH {
                expf(s[1] - m_new0)
            } else {
                0.0
            };
            l_tile0 += p0[nb][0] + p0[nb][1];
        }
        l_tile0 += shfl_xor(l_tile0, 1);
        l_tile0 += shfl_xor(l_tile0, 2);
        st.l0 = st.l0 * alpha0 + l_tile0;
        st.m0 = m_new0;

        let has1 = rmax1 > NEG_THRESH;
        let m_new1 = if has1 { fmaxf(st.m1, rmax1) } else { st.m1 };
        let alpha1 = if has1 && st.m1 > NEG_THRESH {
            expf(st.m1 - m_new1)
        } else if has1 {
            0.0
        } else {
            1.0
        };
        let mut p1 = [[0.0f32; 2]; 4];
        let mut l_tile1 = 0.0f32;
        for nb in 0..4 {
            unroll!();
            let s = s_val[nb];
            p1[nb][0] = if has1 && s[2] > NEG_THRESH {
                expf(s[2] - m_new1)
            } else {
                0.0
            };
            p1[nb][1] = if has1 && s[3] > NEG_THRESH {
                expf(s[3] - m_new1)
            } else {
                0.0
            };
            l_tile1 += p1[nb][0] + p1[nb][1];
        }
        l_tile1 += shfl_xor(l_tile1, 1);
        l_tile1 += shfl_xor(l_tile1, 2);
        st.l1 = st.l1 * alpha1 + l_tile1;
        st.m1 = m_new1;

        for db in 0..32 {
            unroll!();
            o_acc[db][0] *= alpha0;
            o_acc[db][1] *= alpha0;
            o_acc[db][2] *= alpha1;
            o_acc[db][3] *= alpha1;
        }

        // 3) O += P @ V, P packed straight into MMA operand A
        let pa = [
            pack_bf2(p0[0][0], p0[0][1]),
            pack_bf2(p1[0][0], p1[0][1]),
            pack_bf2(p0[1][0], p0[1][1]),
            pack_bf2(p1[1][0], p1[1][1]),
        ];
        let v_row0 = lane & 15;
        for db in 0..32 {
            unroll!();
            let b = ldm_x2_t(s_v.add((v_row0 * ATTN_D_STRIDE + db * 8) as usize));
            o_acc[db as usize] = mma(o_acc[db as usize], pa, b);
        }
        if tile_len > 16 {
            let pb = [
                pack_bf2(p0[2][0], p0[2][1]),
                pack_bf2(p1[2][0], p1[2][1]),
                pack_bf2(p0[3][0], p0[3][1]),
                pack_bf2(p1[3][0], p1[3][1]),
            ];
            let v_row1 = 16 + (lane & 15);
            for db in 0..32 {
                unroll!();
                let b = ldm_x2_t(s_v.add((v_row1 * ATTN_D_STRIDE + db * 8) as usize));
                o_acc[db as usize] = mma(o_acc[db as usize], pb, b);
            }
        }
    }
}

#[inline(always)]
unsafe fn load_q_gqa4_d256(
    q: *const u16,
    q_glob0: i32,
    act0: bool,
    qh0: i32,
    q_glob1: i32,
    act1: bool,
    qh1: i32,
    num_q_heads: i32,
    t4: i32,
) -> [[u32; 4]; 16] {
    unsafe {
        let mut f = [[0u32; 4]; 16];
        let qp0 = q.add((q_glob0 as usize * num_q_heads as usize + qh0 as usize) * ATTN_D as usize);
        let qp1 = q.add((q_glob1 as usize * num_q_heads as usize + qh1 as usize) * ATTN_D as usize);
        for kc in 0..16 {
            unroll!();
            let col0 = (kc * 16 + 2 * t4) as usize;
            let col1 = col0 + 8;
            if act0 {
                f[kc as usize][0] = ld_u32(qp0.add(col0));
                f[kc as usize][2] = ld_u32(qp0.add(col1));
            } else {
                f[kc as usize][0] = 0;
                f[kc as usize][2] = 0;
            }
            if act1 {
                f[kc as usize][1] = ld_u32(qp1.add(col0));
                f[kc as usize][3] = ld_u32(qp1.add(col1));
            } else {
                f[kc as usize][1] = 0;
                f[kc as usize][3] = 0;
            }
        }
        f
    }
}

#[inline(always)]
unsafe fn store_o_gated_d256(
    gate: *const u16,
    out: *mut u16,
    o_acc: &[[f32; 4]; 32],
    st: &RowState,
    q_glob0: i32,
    act0: bool,
    qh0: i32,
    q_glob1: i32,
    act1: bool,
    qh1: i32,
    num_q_heads: i32,
    t4: i32,
) {
    unsafe {
        if act0 {
            let inv_l0 = if st.l0 > 0.0 { 1.0 / st.l0 } else { 0.0 };
            let base0 = (q_glob0 as usize * num_q_heads as usize + qh0 as usize) * ATTN_D as usize;
            let gp0 = gate.add(base0);
            let op0 = out.add(base0);
            for db in 0..32 {
                unroll!();
                let col = (db * 8 + 2 * t4) as usize;
                let g = ld_u32(gp0.add(col));
                let y0 = (o_acc[db as usize][0] * inv_l0) * sigmoid(lo_bf(g));
                let y1 = (o_acc[db as usize][1] * inv_l0) * sigmoid(hi_bf(g));
                st_u32(op0.add(col), pack_bf2(y0, y1));
            }
        }
        if act1 {
            let inv_l1 = if st.l1 > 0.0 { 1.0 / st.l1 } else { 0.0 };
            let base1 = (q_glob1 as usize * num_q_heads as usize + qh1 as usize) * ATTN_D as usize;
            let gp1 = gate.add(base1);
            let op1 = out.add(base1);
            for db in 0..32 {
                unroll!();
                let col = (db * 8 + 2 * t4) as usize;
                let g = ld_u32(gp1.add(col));
                let y0 = (o_acc[db as usize][2] * inv_l1) * sigmoid(lo_bf(g));
                let y1 = (o_acc[db as usize][3] * inv_l1) * sigmoid(hi_bf(g));
                st_u32(op1.add(col), pack_bf2(y0, y1));
            }
        }
    }
}

const INIT_STATE: RowState = RowState {
    m0: NEG_BIG,
    l0: 0.0,
    m1: NEG_BIG,
    l1: 0.0,
};

/// Prefix prefill, GQA 4:1. Grid (ceil(T / 16), num_kv_heads), block 128 (4 warps x 4 tokens x
/// 4 heads). K/V caches are head-major [num_kv_heads, T, 256].
#[kernel]
#[launch_bounds(128, 2)]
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
    static mut S_K: SharedArray<u16, TILE_ELEMS, 16> = SharedArray::UNINIT;
    static mut S_V: SharedArray<u16, TILE_ELEMS, 16> = SharedArray::UNINIT;
    unsafe {
        let s_k = addr_of_mut!(S_K) as *mut u16;
        let s_v = addr_of_mut!(S_V) as *mut u16;
        let wid = tid() >> 5;
        let lane = tid() & 31;
        let group_id = lane >> 2;
        let t4 = lane & 3;
        let kh = bid_y();

        let warp_q0 = (bid_x() * ATTN_PREFILL_WARPS + wid) * 4;
        let q_tok0 = warp_q0 + (group_id >> 2);
        let q_tok1 = warp_q0 + 2 + (group_id >> 2);
        let qh0 = kh * 4 + (group_id & 3);
        let qh1 = qh0;
        let act0 = q_tok0 < t_len;
        let act1 = q_tok1 < t_len;

        let q_frag = load_q_gqa4_d256(q, q_tok0, act0, qh0, q_tok1, act1, qh1, num_q_heads, t4);
        let mut o_acc = [[0.0f32; 4]; 32];
        let mut st = INIT_STATE;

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
            load_kv_tile_d256(
                s_k,
                s_v,
                kh_k.add(off),
                kh_v.add(off),
                ATTN_D as usize,
                tile_len,
            );
            sync();
            tile_step_d256(
                s_k, s_v, &q_frag, &mut o_acc, &mut st, lane, k_base, tile_len, q_tok0, q_tok1,
                is_causal,
            );
            sync();
            k_base += ATTN_BK;
        }

        store_o_gated_d256(
            gate,
            out,
            &o_acc,
            &st,
            q_tok0,
            act0,
            qh0,
            q_tok1,
            act1,
            qh1,
            num_q_heads,
            t4,
        );
    }
}

/// Ragged multi-prefix prefill, GQA 4:1. Grid (ceil(max_p_len / 16), num_prefixes * num_kv_heads),
/// block 128 (4 warps x 4 tokens x 4 heads). Each prefix `b` has head-major K/V cache
/// `[num_kv_heads, P_b, 256]` at `k_ptrs[b]`/`v_ptrs[b]`.
#[kernel]
#[launch_bounds(128, 2)]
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
    static mut S_K: SharedArray<u16, TILE_ELEMS, 16> = SharedArray::UNINIT;
    static mut S_V: SharedArray<u16, TILE_ELEMS, 16> = SharedArray::UNINIT;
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
        let s_k = addr_of_mut!(S_K) as *mut u16;
        let s_v = addr_of_mut!(S_V) as *mut u16;
        let wid = tid() >> 5;
        let lane = tid() & 31;
        let group_id = lane >> 2;
        let t4 = lane & 3;

        let warp_q0 = q_block_start + wid * 4;
        let q_loc0 = warp_q0 + (group_id >> 2);
        let q_loc1 = warp_q0 + 2 + (group_id >> 2);
        let qh0 = kh * 4 + (group_id & 3);
        let qh1 = qh0;
        let act0 = q_loc0 < p_len;
        let act1 = q_loc1 < p_len;
        let q_glob0 = p_start + q_loc0;
        let q_glob1 = p_start + q_loc1;

        let q_frag = load_q_gqa4_d256(q, q_glob0, act0, qh0, q_glob1, act1, qh1, num_q_heads, t4);
        let mut o_acc = [[0.0f32; 4]; 32];
        let mut st = INIT_STATE;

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
            load_kv_tile_d256(
                s_k,
                s_v,
                kh_k.add(off),
                kh_v.add(off),
                ATTN_D as usize,
                tile_len,
            );
            sync();
            tile_step_d256(
                s_k, s_v, &q_frag, &mut o_acc, &mut st, lane, k_base, tile_len, q_loc0, q_loc1,
                is_causal,
            );
            sync();
            k_base += ATTN_BK;
        }

        store_o_gated_d256(
            gate,
            out,
            &o_acc,
            &st,
            q_glob0,
            act0,
            qh0,
            q_glob1,
            act1,
            qh1,
            num_q_heads,
            t4,
        );
    }
}

/// Ragged suffix attention with split KV (shared head-major prefix, then the branch's own
/// token-major suffix), GQA 4:1. Grid (ceil(max_branch_len / 8), num_branches * num_kv_heads),
/// block 64.
#[kernel]
#[launch_bounds(64, 2)]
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
    static mut S_K: SharedArray<u16, TILE_ELEMS, 16> = SharedArray::UNINIT;
    static mut S_V: SharedArray<u16, TILE_ELEMS, 16> = SharedArray::UNINIT;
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
        let s_k = addr_of_mut!(S_K) as *mut u16;
        let s_v = addr_of_mut!(S_V) as *mut u16;

        let wid = tid() >> 5;
        let lane = tid() & 31;
        let group_id = lane >> 2;
        let t4 = lane & 3;

        let warp_q0 = q_block_start + wid * 4;
        let q_loc0 = warp_q0 + (group_id >> 2);
        let q_loc1 = warp_q0 + 2 + (group_id >> 2);
        let qh0 = kh * 4 + (group_id & 3);
        let qh1 = qh0;
        let act0 = q_loc0 < s_len;
        let act1 = q_loc1 < s_len;
        let q_glob0 = s_start + q_loc0;
        let q_glob1 = s_start + q_loc1;

        let q_frag = load_q_gqa4_d256(
            q_suf,
            q_glob0,
            act0,
            qh0,
            q_glob1,
            act1,
            qh1,
            num_q_heads,
            t4,
        );
        let mut o_acc = [[0.0f32; 4]; 32];
        let mut st = INIT_STATE;

        // Stage 1: the branch's prefix KV (head-major [num_kv_heads, P_b, 256]), never masked.
        let p_b = *prefix_lens.add(b as usize);
        let head = kh as usize * p_b as usize * ATTN_D as usize;
        let p_k_head = (*prefix_k_ptrs.add(b as usize)).add(head);
        let p_v_head = (*prefix_v_ptrs.add(b as usize)).add(head);
        let mut k_base = 0;
        while k_base < p_b {
            let tile_len = ATTN_BK.min(p_b - k_base);
            let off = k_base as usize * ATTN_D as usize;
            load_kv_tile_d256(
                s_k,
                s_v,
                p_k_head.add(off),
                p_v_head.add(off),
                ATTN_D as usize,
                tile_len,
            );
            sync();
            tile_step_d256(
                s_k, s_v, &q_frag, &mut o_acc, &mut st, lane, k_base, tile_len, q_loc0, q_loc1, 0,
            );
            sync();
            k_base += ATTN_BK;
        }

        // Stage 2: own suffix KV (token-major [total_T, num_kv_heads, 256]).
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
            load_kv_tile_d256(
                s_k,
                s_v,
                k_suf.add(off),
                v_suf.add(off),
                row_stride,
                tile_len,
            );
            sync();
            tile_step_d256(
                s_k, s_v, &q_frag, &mut o_acc, &mut st, lane, k_base, tile_len, q_loc0, q_loc1,
                is_causal,
            );
            sync();
            k_base += ATTN_BK;
        }

        store_o_gated_d256(
            gate_suf,
            out_suf,
            &o_acc,
            &st,
            q_glob0,
            act0,
            qh0,
            q_glob1,
            act1,
            qh1,
            num_q_heads,
            t4,
        );
    }
}

/// Prefix prefill, GQA 6:1 (`mammoth-1`: 24 Q / 4 KV). Grid (ceil(T / 8), num_kv_heads), block 96
/// (3 warps covering 3 pairs of query heads x 8 query tokens = 16 MMA rows per warp, sharing one
/// KV tile load across all 6 query heads).
#[kernel]
#[launch_bounds(96, 2)]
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
    static mut S_K: SharedArray<u16, TILE_ELEMS, 16> = SharedArray::UNINIT;
    static mut S_V: SharedArray<u16, TILE_ELEMS, 16> = SharedArray::UNINIT;
    unsafe {
        let s_k = addr_of_mut!(S_K) as *mut u16;
        let s_v = addr_of_mut!(S_V) as *mut u16;
        let wid = tid() >> 5;
        let lane = tid() & 31;
        let group_id = lane >> 2;
        let t4 = lane & 3;
        let kh = bid_y();

        let q_block_start = bid_x() * ATTN_GQA6_BQ;
        let q_tok0 = q_block_start + (group_id >> 1);
        let q_tok1 = q_block_start + 4 + (group_id >> 1);
        let qh0 = kh * 6 + wid * 2 + (group_id & 1);
        let qh1 = qh0;
        let act0 = q_tok0 < t_len;
        let act1 = q_tok1 < t_len;

        let q_frag = load_q_gqa4_d256(q, q_tok0, act0, qh0, q_tok1, act1, qh1, num_q_heads, t4);
        let mut o_acc = [[0.0f32; 4]; 32];
        let mut st = INIT_STATE;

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
            load_kv_tile_d256(
                s_k,
                s_v,
                kh_k.add(off),
                kh_v.add(off),
                ATTN_D as usize,
                tile_len,
            );
            sync();
            tile_step_d256(
                s_k, s_v, &q_frag, &mut o_acc, &mut st, lane, k_base, tile_len, q_tok0, q_tok1,
                is_causal,
            );
            sync();
            k_base += ATTN_BK;
        }

        store_o_gated_d256(
            gate,
            out,
            &o_acc,
            &st,
            q_tok0,
            act0,
            qh0,
            q_tok1,
            act1,
            qh1,
            num_q_heads,
            t4,
        );
    }
}

/// Ragged multi-prefix prefill, GQA 6:1 (`mammoth-1`: 24 Q / 4 KV).
/// Grid (ceil(max_p_len / 8), num_prefixes * num_kv_heads), block 96.
#[kernel]
#[launch_bounds(96, 2)]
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
    static mut S_K: SharedArray<u16, TILE_ELEMS, 16> = SharedArray::UNINIT;
    static mut S_V: SharedArray<u16, TILE_ELEMS, 16> = SharedArray::UNINIT;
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
        let s_k = addr_of_mut!(S_K) as *mut u16;
        let s_v = addr_of_mut!(S_V) as *mut u16;
        let wid = tid() >> 5;
        let lane = tid() & 31;
        let group_id = lane >> 2;
        let t4 = lane & 3;

        let q_loc0 = q_block_start + (group_id >> 1);
        let q_loc1 = q_block_start + 4 + (group_id >> 1);
        let qh0 = kh * 6 + wid * 2 + (group_id & 1);
        let qh1 = qh0;
        let act0 = q_loc0 < p_len;
        let act1 = q_loc1 < p_len;
        let q_glob0 = p_start + q_loc0;
        let q_glob1 = p_start + q_loc1;

        let q_frag = load_q_gqa4_d256(q, q_glob0, act0, qh0, q_glob1, act1, qh1, num_q_heads, t4);
        let mut o_acc = [[0.0f32; 4]; 32];
        let mut st = INIT_STATE;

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
            load_kv_tile_d256(
                s_k,
                s_v,
                kh_k.add(off),
                kh_v.add(off),
                ATTN_D as usize,
                tile_len,
            );
            sync();
            tile_step_d256(
                s_k, s_v, &q_frag, &mut o_acc, &mut st, lane, k_base, tile_len, q_loc0, q_loc1,
                is_causal,
            );
            sync();
            k_base += ATTN_BK;
        }

        store_o_gated_d256(
            gate,
            out,
            &o_acc,
            &st,
            q_glob0,
            act0,
            qh0,
            q_glob1,
            act1,
            qh1,
            num_q_heads,
            t4,
        );
    }
}

/// Ragged suffix attention with split KV, GQA 6:1 (`mammoth-1`).
/// Grid (ceil(max_branch_len / 8), num_branches * num_kv_heads), block 96.
#[kernel]
#[launch_bounds(96, 2)]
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
    static mut S_K: SharedArray<u16, TILE_ELEMS, 16> = SharedArray::UNINIT;
    static mut S_V: SharedArray<u16, TILE_ELEMS, 16> = SharedArray::UNINIT;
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
        let s_k = addr_of_mut!(S_K) as *mut u16;
        let s_v = addr_of_mut!(S_V) as *mut u16;

        let wid = tid() >> 5;
        let lane = tid() & 31;
        let group_id = lane >> 2;
        let t4 = lane & 3;

        let q_loc0 = q_block_start + (group_id >> 1);
        let q_loc1 = q_block_start + 4 + (group_id >> 1);
        let qh0 = kh * 6 + wid * 2 + (group_id & 1);
        let qh1 = qh0;
        let act0 = q_loc0 < s_len;
        let act1 = q_loc1 < s_len;
        let q_glob0 = s_start + q_loc0;
        let q_glob1 = s_start + q_loc1;

        let q_frag = load_q_gqa4_d256(
            q_suf,
            q_glob0,
            act0,
            qh0,
            q_glob1,
            act1,
            qh1,
            num_q_heads,
            t4,
        );
        let mut o_acc = [[0.0f32; 4]; 32];
        let mut st = INIT_STATE;

        // Stage 1: shared head-major prefix KV.
        let p_b = *prefix_lens.add(b as usize);
        let head = kh as usize * p_b as usize * ATTN_D as usize;
        let p_k_head = (*prefix_k_ptrs.add(b as usize)).add(head);
        let p_v_head = (*prefix_v_ptrs.add(b as usize)).add(head);
        let mut k_base = 0;
        while k_base < p_b {
            let tile_len = ATTN_BK.min(p_b - k_base);
            let off = k_base as usize * ATTN_D as usize;
            load_kv_tile_d256(
                s_k,
                s_v,
                p_k_head.add(off),
                p_v_head.add(off),
                ATTN_D as usize,
                tile_len,
            );
            sync();
            tile_step_d256(
                s_k, s_v, &q_frag, &mut o_acc, &mut st, lane, k_base, tile_len, q_loc0, q_loc1, 0,
            );
            sync();
            k_base += ATTN_BK;
        }

        // Stage 2: branch's own token-major suffix KV.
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
            load_kv_tile_d256(
                s_k,
                s_v,
                k_suf.add(off),
                v_suf.add(off),
                row_stride,
                tile_len,
            );
            sync();
            tile_step_d256(
                s_k, s_v, &q_frag, &mut o_acc, &mut st, lane, k_base, tile_len, q_loc0, q_loc1,
                is_causal,
            );
            sync();
            k_base += ATTN_BK;
        }

        store_o_gated_d256(
            gate_suf,
            out_suf,
            &o_acc,
            &st,
            q_glob0,
            act0,
            qh0,
            q_glob1,
            act1,
            qh1,
            num_q_heads,
            t4,
        );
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

/// Grid (ceil(T / 4), num_q_heads), block 128.
#[kernel]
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
    static mut S_K: SharedArray<u16, GEN_TILE_ELEMS, 16> = SharedArray::UNINIT;
    static mut S_V: SharedArray<u16, GEN_TILE_ELEMS, 16> = SharedArray::UNINIT;
    unsafe {
        let s_k = addr_of_mut!(S_K) as *mut u16;
        let s_v = addr_of_mut!(S_V) as *mut u16;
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

/// Ragged multi-prefix prefill, generic GQA fallback.
/// Grid (ceil(max_p_len / 4), num_prefixes * num_q_heads), block 128.
#[kernel]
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
    static mut S_K: SharedArray<u16, GEN_TILE_ELEMS, 16> = SharedArray::UNINIT;
    static mut S_V: SharedArray<u16, GEN_TILE_ELEMS, 16> = SharedArray::UNINIT;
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
        let s_k = addr_of_mut!(S_K) as *mut u16;
        let s_v = addr_of_mut!(S_V) as *mut u16;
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

/// Grid (ceil(max_branch_len / 4), num_branches * num_q_heads), block 128.
#[kernel]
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
    static mut S_K: SharedArray<u16, GEN_TILE_ELEMS, 16> = SharedArray::UNINIT;
    static mut S_V: SharedArray<u16, GEN_TILE_ELEMS, 16> = SharedArray::UNINIT;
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
        let s_k = addr_of_mut!(S_K) as *mut u16;
        let s_v = addr_of_mut!(S_V) as *mut u16;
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

/// Vision bidirectional varlen attention, head_dim 72 padded to 80 for the MMA K dimension.
/// Grid (ceil(max_seg_len / 64), num_segs * num_heads), block 128 (4 warps x 16 query tokens).
#[kernel]
#[launch_bounds(128, 4)]
pub unsafe fn vision_attn_varlen_d72_tc_kernel(
    q: *const u16,
    k: *const u16,
    v: *const u16,
    cu_seqlens: *const i32,
    out: *mut u16,
    num_segs: i32,
    num_heads: i32,
) {
    static mut S_K: SharedArray<u16, VIS_TILE_ELEMS, 16> = SharedArray::UNINIT;
    static mut S_V: SharedArray<u16, VIS_TILE_ELEMS, 16> = SharedArray::UNINIT;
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
        let s_k = addr_of_mut!(S_K) as *mut u16;
        let s_v = addr_of_mut!(S_V) as *mut u16;

        let wid = tid() >> 5;
        let lane = tid() & 31;
        let group_id = lane >> 2;
        let t4 = lane & 3;

        let q_loc0 = q_block_start + wid * 16 + group_id;
        let q_loc1 = q_loc0 + 8;
        let act0 = q_loc0 < s_len;
        let act1 = q_loc1 < s_len;
        let q_glob0 = s_start + q_loc0;
        let q_glob1 = s_start + q_loc1;

        // Q [16, 72] as 5 k-chunks of 16; chunk 4's columns 72..79 are zero.
        let mut q_frag = [[0u32; 4]; 5];
        let qp0 = q.add((q_glob0 as usize * num_heads as usize + h as usize) * VIS_D as usize);
        let qp1 = q.add((q_glob1 as usize * num_heads as usize + h as usize) * VIS_D as usize);
        for kc in 0..4 {
            unroll!();
            let col0 = (kc * 16 + 2 * t4) as usize;
            let col1 = col0 + 8;
            q_frag[kc as usize][0] = if act0 { ld_u32(qp0.add(col0)) } else { 0 };
            q_frag[kc as usize][1] = if act1 { ld_u32(qp1.add(col0)) } else { 0 };
            q_frag[kc as usize][2] = if act0 { ld_u32(qp0.add(col1)) } else { 0 };
            q_frag[kc as usize][3] = if act1 { ld_u32(qp1.add(col1)) } else { 0 };
        }
        q_frag[4][0] = if act0 {
            ld_u32(qp0.add(64 + 2 * t4 as usize))
        } else {
            0
        };
        q_frag[4][1] = if act1 {
            ld_u32(qp1.add(64 + 2 * t4 as usize))
        } else {
            0
        };
        q_frag[4][2] = 0;
        q_frag[4][3] = 0;

        let mut o_acc = [[0.0f32; 4]; 9];
        let mut m_i0 = NEG_BIG;
        let mut l_i0 = 0.0f32;
        let mut m_i1 = NEG_BIG;
        let mut l_i1 = 0.0f32;
        const SCALE: f32 = 0.11785113019775793; // 1 / sqrt(72)

        let k_row_lane = lane & 7;
        let k_col_hi = ((lane >> 3) & 1) << 3;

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
                let so = (row * VIS_D_STRIDE + col8) as usize;
                st4(s_k.add(so), ld4(k.add(off)));
                st4(s_v.add(so), ld4(v.add(off)));
                idx += ntid();
            }
            if tid() < VIS_BK {
                let so = (tid() * VIS_D_STRIDE + 72) as usize;
                st4(s_k.add(so), [0; 4]);
                st4(s_v.add(so), [0; 4]);
            }
            if tile_len < VIS_BK {
                let full_vec = VIS_BK * VIS_VEC8;
                let mut idx = total_vec + tid();
                while idx < full_vec {
                    let row = idx / VIS_VEC8;
                    let col8 = (idx - row * VIS_VEC8) * 8;
                    let so = (row * VIS_D_STRIDE + col8) as usize;
                    st4(s_k.add(so), [0; 4]);
                    st4(s_v.add(so), [0; 4]);
                    idx += ntid();
                }
            }
            sync();

            // 1) S = Q @ K^T [16 x 32]
            let mut s_val = [[0.0f32; 4]; 4];
            for kc in 0..5 {
                unroll!();
                let k_col_off = kc * 16 + k_col_hi;
                for nb in 0..4 {
                    unroll!();
                    let b = ldm_x2(
                        s_k.add(((nb * 8 + k_row_lane) * VIS_D_STRIDE + k_col_off) as usize),
                    );
                    s_val[nb as usize] = mma(s_val[nb as usize], q_frag[kc as usize], b);
                }
            }

            // 2) Online softmax, masked only past the tile end
            let mut rmax0 = NEG_BIG;
            let mut rmax1 = NEG_BIG;
            for nb in 0..4 {
                unroll!();
                let c0 = nb * 8 + 2 * t4;
                let c1 = c0 + 1;
                let s = &mut s_val[nb as usize];
                s[0] = if c0 < tile_len { s[0] * SCALE } else { NEG_BIG };
                s[1] = if c1 < tile_len { s[1] * SCALE } else { NEG_BIG };
                s[2] = if c0 < tile_len { s[2] * SCALE } else { NEG_BIG };
                s[3] = if c1 < tile_len { s[3] * SCALE } else { NEG_BIG };
                rmax0 = fmaxf(rmax0, fmaxf(s[0], s[1]));
                rmax1 = fmaxf(rmax1, fmaxf(s[2], s[3]));
            }
            rmax0 = fmaxf(rmax0, shfl_xor(rmax0, 1));
            rmax0 = fmaxf(rmax0, shfl_xor(rmax0, 2));
            rmax1 = fmaxf(rmax1, shfl_xor(rmax1, 1));
            rmax1 = fmaxf(rmax1, shfl_xor(rmax1, 2));

            let m_new0 = fmaxf(m_i0, rmax0);
            let alpha0 = if m_i0 > NEG_THRESH {
                expf(m_i0 - m_new0)
            } else {
                0.0
            };
            let mut p0 = [[0.0f32; 2]; 4];
            let mut l_tile0 = 0.0f32;
            for nb in 0..4 {
                unroll!();
                let s = s_val[nb];
                p0[nb][0] = if s[0] > NEG_THRESH {
                    expf(s[0] - m_new0)
                } else {
                    0.0
                };
                p0[nb][1] = if s[1] > NEG_THRESH {
                    expf(s[1] - m_new0)
                } else {
                    0.0
                };
                l_tile0 += p0[nb][0] + p0[nb][1];
            }
            l_tile0 += shfl_xor(l_tile0, 1);
            l_tile0 += shfl_xor(l_tile0, 2);
            l_i0 = l_i0 * alpha0 + l_tile0;
            m_i0 = m_new0;

            let m_new1 = fmaxf(m_i1, rmax1);
            let alpha1 = if m_i1 > NEG_THRESH {
                expf(m_i1 - m_new1)
            } else {
                0.0
            };
            let mut p1 = [[0.0f32; 2]; 4];
            let mut l_tile1 = 0.0f32;
            for nb in 0..4 {
                unroll!();
                let s = s_val[nb];
                p1[nb][0] = if s[2] > NEG_THRESH {
                    expf(s[2] - m_new1)
                } else {
                    0.0
                };
                p1[nb][1] = if s[3] > NEG_THRESH {
                    expf(s[3] - m_new1)
                } else {
                    0.0
                };
                l_tile1 += p1[nb][0] + p1[nb][1];
            }
            l_tile1 += shfl_xor(l_tile1, 1);
            l_tile1 += shfl_xor(l_tile1, 2);
            l_i1 = l_i1 * alpha1 + l_tile1;
            m_i1 = m_new1;

            for db in 0..9 {
                unroll!();
                o_acc[db][0] *= alpha0;
                o_acc[db][1] *= alpha0;
                o_acc[db][2] *= alpha1;
                o_acc[db][3] *= alpha1;
            }

            // 3) O += P @ V [16 x 72]
            let pa = [
                pack_bf2(p0[0][0], p0[0][1]),
                pack_bf2(p1[0][0], p1[0][1]),
                pack_bf2(p0[1][0], p0[1][1]),
                pack_bf2(p1[1][0], p1[1][1]),
            ];
            let v_row0 = lane & 15;
            for db in 0..9 {
                unroll!();
                let b = ldm_x2_t(s_v.add((v_row0 * VIS_D_STRIDE + db * 8) as usize));
                o_acc[db as usize] = mma(o_acc[db as usize], pa, b);
            }
            if tile_len > 16 {
                let pb = [
                    pack_bf2(p0[2][0], p0[2][1]),
                    pack_bf2(p1[2][0], p1[2][1]),
                    pack_bf2(p0[3][0], p0[3][1]),
                    pack_bf2(p1[3][0], p1[3][1]),
                ];
                let v_row1 = 16 + (lane & 15);
                for db in 0..9 {
                    unroll!();
                    let b = ldm_x2_t(s_v.add((v_row1 * VIS_D_STRIDE + db * 8) as usize));
                    o_acc[db as usize] = mma(o_acc[db as usize], pb, b);
                }
            }
            sync();
            k_base += VIS_BK;
        }

        if act0 {
            let inv_l0 = if l_i0 > 0.0 { 1.0 / l_i0 } else { 0.0 };
            let op0 =
                out.add((q_glob0 as usize * num_heads as usize + h as usize) * VIS_D as usize);
            for db in 0..9 {
                unroll!();
                let col = (db * 8 + 2 * t4) as usize;
                st_u32(
                    op0.add(col),
                    pack_bf2(
                        o_acc[db as usize][0] * inv_l0,
                        o_acc[db as usize][1] * inv_l0,
                    ),
                );
            }
        }
        if act1 {
            let inv_l1 = if l_i1 > 0.0 { 1.0 / l_i1 } else { 0.0 };
            let op1 =
                out.add((q_glob1 as usize * num_heads as usize + h as usize) * VIS_D as usize);
            for db in 0..9 {
                unroll!();
                let col = (db * 8 + 2 * t4) as usize;
                st_u32(
                    op1.add(col),
                    pack_bf2(
                        o_acc[db as usize][2] * inv_l1,
                        o_acc[db as usize][3] * inv_l1,
                    ),
                );
            }
        }
    }
}

/// Vision bidirectional varlen attention, head_dim 64 (`joey-1` ViT: 1024 / 16 = 64).
/// Grid (ceil(max_seg_len / 64), num_segs * num_heads), block 128 (4 warps x 16 query tokens).
#[kernel]
#[launch_bounds(128, 4)]
pub unsafe fn vision_attn_varlen_d64_tc_kernel(
    q: *const u16,
    k: *const u16,
    v: *const u16,
    cu_seqlens: *const i32,
    out: *mut u16,
    num_segs: i32,
    num_heads: i32,
) {
    static mut S_K: SharedArray<u16, VIS_TILE64_ELEMS, 16> = SharedArray::UNINIT;
    static mut S_V: SharedArray<u16, VIS_TILE64_ELEMS, 16> = SharedArray::UNINIT;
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
        let s_k = addr_of_mut!(S_K) as *mut u16;
        let s_v = addr_of_mut!(S_V) as *mut u16;

        let wid = tid() >> 5;
        let lane = tid() & 31;
        let group_id = lane >> 2;
        let t4 = lane & 3;

        let q_loc0 = q_block_start + wid * 16 + group_id;
        let q_loc1 = q_loc0 + 8;
        let act0 = q_loc0 < s_len;
        let act1 = q_loc1 < s_len;
        let q_glob0 = s_start + q_loc0;
        let q_glob1 = s_start + q_loc1;

        // Q [16, 64] as 4 exact k-chunks of 16.
        let mut q_frag = [[0u32; 4]; 4];
        let qp0 = q.add((q_glob0 as usize * num_heads as usize + h as usize) * VIS_D64 as usize);
        let qp1 = q.add((q_glob1 as usize * num_heads as usize + h as usize) * VIS_D64 as usize);
        for kc in 0..4 {
            unroll!();
            let col0 = (kc * 16 + 2 * t4) as usize;
            let col1 = col0 + 8;
            q_frag[kc as usize][0] = if act0 { ld_u32(qp0.add(col0)) } else { 0 };
            q_frag[kc as usize][1] = if act1 { ld_u32(qp1.add(col0)) } else { 0 };
            q_frag[kc as usize][2] = if act0 { ld_u32(qp0.add(col1)) } else { 0 };
            q_frag[kc as usize][3] = if act1 { ld_u32(qp1.add(col1)) } else { 0 };
        }

        let mut o_acc = [[0.0f32; 4]; 8];
        let mut m_i0 = NEG_BIG;
        let mut l_i0 = 0.0f32;
        let mut m_i1 = NEG_BIG;
        let mut l_i1 = 0.0f32;
        const SCALE: f32 = 0.125; // 1 / sqrt(64)

        let k_row_lane = lane & 7;
        let k_col_hi = ((lane >> 3) & 1) << 3;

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
                let so = (row * VIS_D64_STRIDE + col8) as usize;
                st4(s_k.add(so), ld4(k.add(off)));
                st4(s_v.add(so), ld4(v.add(off)));
                idx += ntid();
            }
            if tile_len < VIS_BK {
                let full_vec = VIS_BK * VIS_VEC8_64;
                let mut idx = total_vec + tid();
                while idx < full_vec {
                    let row = idx >> 3;
                    let col8 = (idx & 7) << 3;
                    let so = (row * VIS_D64_STRIDE + col8) as usize;
                    st4(s_k.add(so), [0; 4]);
                    st4(s_v.add(so), [0; 4]);
                    idx += ntid();
                }
            }
            sync();

            // 1) S = Q @ K^T [16 x 32]
            let mut s_val = [[0.0f32; 4]; 4];
            for kc in 0..4 {
                unroll!();
                let k_col_off = kc * 16 + k_col_hi;
                for nb in 0..4 {
                    unroll!();
                    let b = ldm_x2(
                        s_k.add(((nb * 8 + k_row_lane) * VIS_D64_STRIDE + k_col_off) as usize),
                    );
                    s_val[nb as usize] = mma(s_val[nb as usize], q_frag[kc as usize], b);
                }
            }

            // 2) Online softmax
            let mut rmax0 = NEG_BIG;
            let mut rmax1 = NEG_BIG;
            for nb in 0..4 {
                unroll!();
                let c0 = nb * 8 + 2 * t4;
                let c1 = c0 + 1;
                let s = &mut s_val[nb as usize];
                s[0] = if c0 < tile_len { s[0] * SCALE } else { NEG_BIG };
                s[1] = if c1 < tile_len { s[1] * SCALE } else { NEG_BIG };
                s[2] = if c0 < tile_len { s[2] * SCALE } else { NEG_BIG };
                s[3] = if c1 < tile_len { s[3] * SCALE } else { NEG_BIG };
                rmax0 = fmaxf(rmax0, fmaxf(s[0], s[1]));
                rmax1 = fmaxf(rmax1, fmaxf(s[2], s[3]));
            }
            rmax0 = fmaxf(rmax0, shfl_xor(rmax0, 1));
            rmax0 = fmaxf(rmax0, shfl_xor(rmax0, 2));
            rmax1 = fmaxf(rmax1, shfl_xor(rmax1, 1));
            rmax1 = fmaxf(rmax1, shfl_xor(rmax1, 2));

            let m_new0 = fmaxf(m_i0, rmax0);
            let alpha0 = if m_i0 > NEG_THRESH {
                expf(m_i0 - m_new0)
            } else {
                0.0
            };
            let mut p0 = [[0.0f32; 2]; 4];
            let mut l_tile0 = 0.0f32;
            for nb in 0..4 {
                unroll!();
                let s = s_val[nb];
                p0[nb][0] = if s[0] > NEG_THRESH {
                    expf(s[0] - m_new0)
                } else {
                    0.0
                };
                p0[nb][1] = if s[1] > NEG_THRESH {
                    expf(s[1] - m_new0)
                } else {
                    0.0
                };
                l_tile0 += p0[nb][0] + p0[nb][1];
            }
            l_tile0 += shfl_xor(l_tile0, 1);
            l_tile0 += shfl_xor(l_tile0, 2);
            l_i0 = l_i0 * alpha0 + l_tile0;
            m_i0 = m_new0;

            let m_new1 = fmaxf(m_i1, rmax1);
            let alpha1 = if m_i1 > NEG_THRESH {
                expf(m_i1 - m_new1)
            } else {
                0.0
            };
            let mut p1 = [[0.0f32; 2]; 4];
            let mut l_tile1 = 0.0f32;
            for nb in 0..4 {
                unroll!();
                let s = s_val[nb];
                p1[nb][0] = if s[2] > NEG_THRESH {
                    expf(s[2] - m_new1)
                } else {
                    0.0
                };
                p1[nb][1] = if s[3] > NEG_THRESH {
                    expf(s[3] - m_new1)
                } else {
                    0.0
                };
                l_tile1 += p1[nb][0] + p1[nb][1];
            }
            l_tile1 += shfl_xor(l_tile1, 1);
            l_tile1 += shfl_xor(l_tile1, 2);
            l_i1 = l_i1 * alpha1 + l_tile1;
            m_i1 = m_new1;

            for db in 0..8 {
                unroll!();
                o_acc[db][0] *= alpha0;
                o_acc[db][1] *= alpha0;
                o_acc[db][2] *= alpha1;
                o_acc[db][3] *= alpha1;
            }

            // 3) O += P @ V [16 x 64]
            let pa = [
                pack_bf2(p0[0][0], p0[0][1]),
                pack_bf2(p1[0][0], p1[0][1]),
                pack_bf2(p0[1][0], p0[1][1]),
                pack_bf2(p1[1][0], p1[1][1]),
            ];
            let v_row0 = lane & 15;
            for db in 0..8 {
                unroll!();
                let b = ldm_x2_t(s_v.add((v_row0 * VIS_D64_STRIDE + db * 8) as usize));
                o_acc[db as usize] = mma(o_acc[db as usize], pa, b);
            }
            if tile_len > 16 {
                let pb = [
                    pack_bf2(p0[2][0], p0[2][1]),
                    pack_bf2(p1[2][0], p1[2][1]),
                    pack_bf2(p0[3][0], p0[3][1]),
                    pack_bf2(p1[3][0], p1[3][1]),
                ];
                let v_row1 = 16 + (lane & 15);
                for db in 0..8 {
                    unroll!();
                    let b = ldm_x2_t(s_v.add((v_row1 * VIS_D64_STRIDE + db * 8) as usize));
                    o_acc[db as usize] = mma(o_acc[db as usize], pb, b);
                }
            }
            sync();
            k_base += VIS_BK;
        }

        if act0 {
            let inv_l0 = if l_i0 > 0.0 { 1.0 / l_i0 } else { 0.0 };
            let op0 =
                out.add((q_glob0 as usize * num_heads as usize + h as usize) * VIS_D64 as usize);
            for db in 0..8 {
                unroll!();
                let col = (db * 8 + 2 * t4) as usize;
                st_u32(
                    op0.add(col),
                    pack_bf2(
                        o_acc[db as usize][0] * inv_l0,
                        o_acc[db as usize][1] * inv_l0,
                    ),
                );
            }
        }
        if act1 {
            let inv_l1 = if l_i1 > 0.0 { 1.0 / l_i1 } else { 0.0 };
            let op1 =
                out.add((q_glob1 as usize * num_heads as usize + h as usize) * VIS_D64 as usize);
            for db in 0..8 {
                unroll!();
                let col = (db * 8 + 2 * t4) as usize;
                st_u32(
                    op1.add(col),
                    pack_bf2(
                        o_acc[db as usize][2] * inv_l1,
                        o_acc[db as usize][3] * inv_l1,
                    ),
                );
            }
        }
    }
}
