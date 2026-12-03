//! Host launchers for crates/tusk-kernels/src/attention.rs.

use super::launch::{kernel, launch};
use super::{Dev, DevMut, Stream, bf16, check_len};
use anyhow::{Result, bail};

const HEAD_DIM: usize = 256;
const VIS_HEAD_DIM: usize = 72;
const ATTN_PREFILL_WARPS: u32 = 4;
const ATTN_SUFFIX_WARPS: u32 = 2;
const ATTN_WARPS_GEN: u32 = 4;
const VIS_WARPS: u32 = 4;
const VIS_BQ: u32 = VIS_WARPS * 16;

fn check_heads(num_q_heads: usize, num_kv_heads: usize) -> Result<()> {
    if num_kv_heads == 0 || num_q_heads == 0 || !num_q_heads.is_multiple_of(num_kv_heads) {
        bail!("attention: {num_q_heads} query heads over {num_kv_heads} KV heads");
    }
    Ok(())
}

/// Gated attention over a prefix (head dim 256): `out = sigmoid(gate) * softmax(q k^T) v`,
/// block-bidirectional or causal. q/gate/out are `[T, q_heads, 256]`; K/V caches are head-major
/// `[kv_heads, T, 256]`.
pub fn attn_prefill_d256(
    q: Dev<bf16>,
    gate: Dev<bf16>,
    k_cache: Dev<bf16>,
    v_cache: Dev<bf16>,
    out: DevMut<bf16>,
    t: usize,
    num_q_heads: usize,
    num_kv_heads: usize,
    causal: bool,
    stream: &Stream,
) -> Result<()> {
    if t == 0 {
        return Ok(());
    }
    check_heads(num_q_heads, num_kv_heads)?;
    let q_elems = t * num_q_heads * HEAD_DIM;
    check_len("attn_prefill q", q.len(), q_elems)?;
    check_len("attn_prefill gate", gate.len(), q_elems)?;
    check_len("attn_prefill out", out.len(), q_elems)?;
    check_len("attn_prefill k", k_cache.len(), num_kv_heads * t * HEAD_DIM)?;
    check_len("attn_prefill v", v_cache.len(), num_kv_heads * t * HEAD_DIM)?;
    let (t32, qh, kvh, c) = (
        t as i32,
        num_q_heads as i32,
        num_kv_heads as i32,
        causal as i32,
    );
    if num_q_heads == num_kv_heads * 4 {
        let bq = ATTN_PREFILL_WARPS * 4;
        launch!(kernel!("attn_prefill_d256_gqa4_tc_kernel"), ((t as u32).div_ceil(bq), kvh as u32),
            ATTN_PREFILL_WARPS * 32, 0, stream;
            q.addr(), gate.addr(), k_cache.addr(), v_cache.addr(), out.addr(), t32, qh, c)
    } else {
        launch!(kernel!("attn_prefill_d256_gen_kernel"),
            ((t as u32).div_ceil(ATTN_WARPS_GEN), qh as u32), ATTN_WARPS_GEN * 32, 0, stream;
            q.addr(), gate.addr(), k_cache.addr(), v_cache.addr(), out.addr(), t32, qh, kvh, c)
    }
}

/// Inputs of [`attn_suffix_splitkv_d256`]: the suffix tokens' q/gate `[T, q_heads, 256]` and
/// k/v `[T, kv_heads, 256]`, branches packed back to back.
pub struct SuffixIn<'a> {
    pub q: Dev<'a, bf16>,
    pub gate: Dev<'a, bf16>,
    pub k: Dev<'a, bf16>,
    pub v: Dev<'a, bf16>,
}

/// Gated attention of each ragged suffix branch over its cached prefix plus itself.
///
/// # Safety
/// `cu_seqlens` (`[B + 1]`) must describe token ranges inside the inputs and `out`, each no
/// longer than `max_branch_len`; `prefix_k_ptrs[b]` / `prefix_v_ptrs[b]` must be the device
/// addresses of branch `b`'s head-major `[kv_heads, prefix_lens[b], 256]` bf16 K/V caches.
pub unsafe fn attn_suffix_splitkv_d256(
    input: SuffixIn,
    cu_seqlens: Dev<i32>,
    prefix_lens: Dev<i32>,
    prefix_k_ptrs: Dev<u64>,
    prefix_v_ptrs: Dev<u64>,
    out: DevMut<bf16>,
    num_branches: usize,
    max_branch_len: usize,
    num_q_heads: usize,
    num_kv_heads: usize,
    causal: bool,
    stream: &Stream,
) -> Result<()> {
    if num_branches == 0 || max_branch_len == 0 {
        return Ok(());
    }
    check_heads(num_q_heads, num_kv_heads)?;
    check_len("attn_suffix cu_seqlens", cu_seqlens.len(), num_branches + 1)?;
    for v in [prefix_lens.len(), prefix_k_ptrs.len(), prefix_v_ptrs.len()] {
        check_len("attn_suffix per-branch table", v, num_branches)?;
    }
    let i = &input;
    let (nb, qh, kvh, c) = (
        num_branches as i32,
        num_q_heads as i32,
        num_kv_heads as i32,
        causal as i32,
    );
    if num_q_heads == num_kv_heads * 4 {
        let bq = ATTN_SUFFIX_WARPS * 4;
        launch!(kernel!("attn_suffix_splitkv_d256_gqa4_tc_kernel"),
            ((max_branch_len as u32).div_ceil(bq), (num_branches * num_kv_heads) as u32), ATTN_SUFFIX_WARPS * 32, 0, stream;
            i.q.addr(), i.gate.addr(), i.k.addr(), i.v.addr(), cu_seqlens.addr(), prefix_lens.addr(),
            prefix_k_ptrs.addr(), prefix_v_ptrs.addr(), out.addr(), nb, qh, kvh, c)
    } else {
        launch!(kernel!("attn_suffix_splitkv_d256_gen_kernel"),
            ((max_branch_len as u32).div_ceil(ATTN_WARPS_GEN), (num_branches * num_q_heads) as u32),
            ATTN_WARPS_GEN * 32, 0, stream;
            i.q.addr(), i.gate.addr(), i.k.addr(), i.v.addr(), cu_seqlens.addr(), prefix_lens.addr(),
            prefix_k_ptrs.addr(), prefix_v_ptrs.addr(), out.addr(), nb, qh, kvh, c)
    }
}

/// Bidirectional attention within each vision segment (head dim 72); q/k/v/out `[N, heads, 72]`.
///
/// # Safety
/// `cu_seqlens` (`[num_segs + 1]`) must describe token ranges inside the inputs and `out`, each
/// no longer than `max_seg_len`.
pub unsafe fn vision_attn_varlen_d72(
    q: Dev<bf16>,
    k: Dev<bf16>,
    v: Dev<bf16>,
    cu_seqlens: Dev<i32>,
    out: DevMut<bf16>,
    num_segs: usize,
    max_seg_len: usize,
    num_heads: usize,
    stream: &Stream,
) -> Result<()> {
    if num_segs == 0 || max_seg_len == 0 {
        return Ok(());
    }
    check_len("vision_attn cu_seqlens", cu_seqlens.len(), num_segs + 1)?;
    let _ = VIS_HEAD_DIM;
    launch!(kernel!("vision_attn_varlen_d72_tc_kernel"),
        ((max_seg_len as u32).div_ceil(VIS_BQ), (num_segs * num_heads) as u32), VIS_WARPS * 32, 0, stream;
        q.addr(), k.addr(), v.addr(), cu_seqlens.addr(), out.addr(), num_segs as i32, num_heads as i32)
}
