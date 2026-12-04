//! Host launchers for crates/tusk-kernels/src/attention.rs.

use super::launch::kernels;
use super::{
    DeviceView, DeviceViewMut, PrefixLens, PtrTable, SeqLens, Stream, bf16, check_len, dev_ptr,
};
use anyhow::{Result, bail};

const HEAD_DIM: usize = 256;
const ATTN_PREFILL_WARPS: u32 = 4;
const ATTN_SUFFIX_WARPS: u32 = 2;
const ATTN_GQA6_WARPS: u32 = 3;
const ATTN_GQA6_BQ: u32 = 8;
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
    q: DeviceView<bf16>,
    gate: DeviceView<bf16>,
    k_cache: DeviceView<bf16>,
    v_cache: DeviceView<bf16>,
    out: DeviceViewMut<bf16>,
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
        kernels::attn_prefill_d256_gqa4_tc_kernel(
            ((t as u32).div_ceil(bq), kvh as u32),
            ATTN_PREFILL_WARPS * 32,
            0,
            stream,
            dev_ptr(&q),
            dev_ptr(&gate),
            dev_ptr(&k_cache),
            dev_ptr(&v_cache),
            dev_ptr(&out),
            t32,
            qh,
            c,
        )
    } else if num_q_heads == num_kv_heads * 6 {
        kernels::attn_prefill_d256_gqa6_tc_kernel(
            ((t as u32).div_ceil(ATTN_GQA6_BQ), kvh as u32),
            ATTN_GQA6_WARPS * 32,
            0,
            stream,
            dev_ptr(&q),
            dev_ptr(&gate),
            dev_ptr(&k_cache),
            dev_ptr(&v_cache),
            dev_ptr(&out),
            t32,
            qh,
            c,
        )
    } else {
        kernels::attn_prefill_d256_gen_kernel(
            ((t as u32).div_ceil(ATTN_WARPS_GEN), qh as u32),
            ATTN_WARPS_GEN * 32,
            0,
            stream,
            dev_ptr(&q),
            dev_ptr(&gate),
            dev_ptr(&k_cache),
            dev_ptr(&v_cache),
            dev_ptr(&out),
            t32,
            qh,
            kvh,
            c,
        )
    }
}

/// Gated attention over a ragged batch of independent prefixes (head dim 256): each prefix `b`
/// has contiguous q/gate/out rows `[cu_seqlens[b]..cu_seqlens[b+1]]` and its own head-major K/V
/// cache `[kv_heads, P_b, 256]` at `k_ptrs[b]`/`v_ptrs[b]`.
pub fn attn_prefill_d256_ragged(
    q: DeviceView<bf16>,
    gate: DeviceView<bf16>,
    cu_seqlens: &SeqLens,
    k_ptrs: PtrTable<bf16>,
    v_ptrs: PtrTable<bf16>,
    out: DeviceViewMut<bf16>,
    num_q_heads: usize,
    num_kv_heads: usize,
    causal: bool,
    stream: &Stream,
) -> Result<()> {
    let num_prefixes = cu_seqlens.num_seqs();
    let max_p_len = cu_seqlens.max_seq_len();
    if num_prefixes == 0 || max_p_len == 0 {
        return Ok(());
    }
    check_heads(num_q_heads, num_kv_heads)?;
    let total_t = cu_seqlens.total_tokens();
    let q_elems = total_t * num_q_heads * HEAD_DIM;
    check_len("attn_prefill_ragged q", q.len(), q_elems)?;
    check_len("attn_prefill_ragged gate", gate.len(), q_elems)?;
    check_len("attn_prefill_ragged out", out.len(), q_elems)?;
    check_len("attn_prefill_ragged k_ptrs", k_ptrs.len(), num_prefixes)?;
    check_len("attn_prefill_ragged v_ptrs", v_ptrs.len(), num_prefixes)?;
    let kv_stride = num_kv_heads * HEAD_DIM;
    check_len(
        "attn_prefill_ragged k stride",
        k_ptrs.min_elems(),
        kv_stride,
    )?;
    check_len(
        "attn_prefill_ragged v stride",
        v_ptrs.min_elems(),
        kv_stride,
    )?;
    let (np, qh, kvh, c) = (
        num_prefixes as i32,
        num_q_heads as i32,
        num_kv_heads as i32,
        causal as i32,
    );
    if num_q_heads == num_kv_heads * 4 {
        let bq = ATTN_PREFILL_WARPS * 4;
        kernels::attn_prefill_d256_gqa4_ragged_tc_kernel(
            (
                (max_p_len as u32).div_ceil(bq),
                (num_prefixes * num_kv_heads) as u32,
            ),
            ATTN_PREFILL_WARPS * 32,
            0,
            stream,
            dev_ptr(&q),
            dev_ptr(&gate),
            cu_seqlens.ptr(),
            k_ptrs.ptr(),
            v_ptrs.ptr(),
            dev_ptr(&out),
            np,
            qh,
            kvh,
            c,
        )
    } else if num_q_heads == num_kv_heads * 6 {
        kernels::attn_prefill_d256_gqa6_ragged_tc_kernel(
            (
                (max_p_len as u32).div_ceil(ATTN_GQA6_BQ),
                (num_prefixes * num_kv_heads) as u32,
            ),
            ATTN_GQA6_WARPS * 32,
            0,
            stream,
            dev_ptr(&q),
            dev_ptr(&gate),
            cu_seqlens.ptr(),
            k_ptrs.ptr(),
            v_ptrs.ptr(),
            dev_ptr(&out),
            np,
            qh,
            kvh,
            c,
        )
    } else {
        kernels::attn_prefill_d256_ragged_gen_kernel(
            (
                (max_p_len as u32).div_ceil(ATTN_WARPS_GEN),
                (num_prefixes * num_q_heads) as u32,
            ),
            ATTN_WARPS_GEN * 32,
            0,
            stream,
            dev_ptr(&q),
            dev_ptr(&gate),
            cu_seqlens.ptr(),
            k_ptrs.ptr(),
            v_ptrs.ptr(),
            dev_ptr(&out),
            np,
            qh,
            kvh,
            c,
        )
    }
}

/// Inputs of [`attn_suffix_splitkv_d256`]: the suffix tokens' q/gate `[T, q_heads, 256]` and
/// k/v `[T, kv_heads, 256]`, branches packed back to back.
pub struct SuffixIn<'a> {
    pub q: DeviceView<'a, bf16>,
    pub gate: DeviceView<'a, bf16>,
    pub k: DeviceView<'a, bf16>,
    pub v: DeviceView<'a, bf16>,
}

/// Gated attention of each ragged suffix branch over its cached prefix plus itself.
pub fn attn_suffix_splitkv_d256(
    input: SuffixIn,
    cu_seqlens: &SeqLens,
    prefix_lens: &PrefixLens,
    prefix_k_ptrs: PtrTable<bf16>,
    prefix_v_ptrs: PtrTable<bf16>,
    out: DeviceViewMut<bf16>,
    num_q_heads: usize,
    num_kv_heads: usize,
    causal: bool,
    stream: &Stream,
) -> Result<()> {
    let num_branches = cu_seqlens.num_seqs();
    let max_branch_len = cu_seqlens.max_seq_len();
    if num_branches == 0 || max_branch_len == 0 {
        return Ok(());
    }
    check_heads(num_q_heads, num_kv_heads)?;
    let total_t = cu_seqlens.total_tokens();
    let q_elems = total_t * num_q_heads * HEAD_DIM;
    let kv_elems = total_t * num_kv_heads * HEAD_DIM;
    check_len("attn_suffix q", input.q.len(), q_elems)?;
    check_len("attn_suffix gate", input.gate.len(), q_elems)?;
    check_len("attn_suffix k", input.k.len(), kv_elems)?;
    check_len("attn_suffix v", input.v.len(), kv_elems)?;
    check_len("attn_suffix out", out.len(), q_elems)?;
    for v in [prefix_lens.len(), prefix_k_ptrs.len(), prefix_v_ptrs.len()] {
        check_len("attn_suffix per-branch table", v, num_branches)?;
    }
    let kv_stride = num_kv_heads * HEAD_DIM;
    check_len(
        "attn_suffix prefix_k stride",
        prefix_k_ptrs.min_elems(),
        kv_stride,
    )?;
    check_len(
        "attn_suffix prefix_v stride",
        prefix_v_ptrs.min_elems(),
        kv_stride,
    )?;
    let i = &input;
    let (nb, qh, kvh, c) = (
        num_branches as i32,
        num_q_heads as i32,
        num_kv_heads as i32,
        causal as i32,
    );
    if num_q_heads == num_kv_heads * 4 {
        let bq = ATTN_SUFFIX_WARPS * 4;
        kernels::attn_suffix_splitkv_d256_gqa4_tc_kernel(
            (
                (max_branch_len as u32).div_ceil(bq),
                (num_branches * num_kv_heads) as u32,
            ),
            ATTN_SUFFIX_WARPS * 32,
            0,
            stream,
            dev_ptr(&i.q),
            dev_ptr(&i.gate),
            dev_ptr(&i.k),
            dev_ptr(&i.v),
            cu_seqlens.ptr(),
            prefix_lens.ptr(),
            prefix_k_ptrs.ptr(),
            prefix_v_ptrs.ptr(),
            dev_ptr(&out),
            nb,
            qh,
            kvh,
            c,
        )
    } else if num_q_heads == num_kv_heads * 6 {
        kernels::attn_suffix_splitkv_d256_gqa6_tc_kernel(
            (
                (max_branch_len as u32).div_ceil(ATTN_GQA6_BQ),
                (num_branches * num_kv_heads) as u32,
            ),
            ATTN_GQA6_WARPS * 32,
            0,
            stream,
            dev_ptr(&i.q),
            dev_ptr(&i.gate),
            dev_ptr(&i.k),
            dev_ptr(&i.v),
            cu_seqlens.ptr(),
            prefix_lens.ptr(),
            prefix_k_ptrs.ptr(),
            prefix_v_ptrs.ptr(),
            dev_ptr(&out),
            nb,
            qh,
            kvh,
            c,
        )
    } else {
        kernels::attn_suffix_splitkv_d256_gen_kernel(
            (
                (max_branch_len as u32).div_ceil(ATTN_WARPS_GEN),
                (num_branches * num_q_heads) as u32,
            ),
            ATTN_WARPS_GEN * 32,
            0,
            stream,
            dev_ptr(&i.q),
            dev_ptr(&i.gate),
            dev_ptr(&i.k),
            dev_ptr(&i.v),
            cu_seqlens.ptr(),
            prefix_lens.ptr(),
            prefix_k_ptrs.ptr(),
            prefix_v_ptrs.ptr(),
            dev_ptr(&out),
            nb,
            qh,
            kvh,
            c,
        )
    }
}

/// Bidirectional attention within each vision segment (head dim 64 or 72);
/// q/k/v/out `[N, heads, head_dim]`.
pub fn vision_attn_varlen(
    q: DeviceView<bf16>,
    k: DeviceView<bf16>,
    v: DeviceView<bf16>,
    cu_seqlens: &SeqLens,
    out: DeviceViewMut<bf16>,
    num_heads: usize,
    head_dim: usize,
    stream: &Stream,
) -> Result<()> {
    let num_segs = cu_seqlens.num_seqs();
    let max_seg_len = cu_seqlens.max_seq_len();
    if num_segs == 0 || max_seg_len == 0 {
        return Ok(());
    }
    let need = cu_seqlens.total_tokens() * num_heads * head_dim;
    check_len("vision_attn q", q.len(), need)?;
    check_len("vision_attn k", k.len(), need)?;
    check_len("vision_attn v", v.len(), need)?;
    check_len("vision_attn out", out.len(), need)?;
    let grid = (
        (max_seg_len as u32).div_ceil(VIS_BQ),
        (num_segs * num_heads) as u32,
    );
    match head_dim {
        64 => kernels::vision_attn_varlen_d64_tc_kernel(
            grid,
            VIS_WARPS * 32,
            0,
            stream,
            dev_ptr(&q),
            dev_ptr(&k),
            dev_ptr(&v),
            cu_seqlens.ptr(),
            dev_ptr(&out),
            num_segs as i32,
            num_heads as i32,
        ),
        72 => kernels::vision_attn_varlen_d72_tc_kernel(
            grid,
            VIS_WARPS * 32,
            0,
            stream,
            dev_ptr(&q),
            dev_ptr(&k),
            dev_ptr(&v),
            cu_seqlens.ptr(),
            dev_ptr(&out),
            num_segs as i32,
            num_heads as i32,
        ),
        _ => bail!("vision_attn_varlen: unsupported head_dim {head_dim} (expected 64 or 72)"),
    }
}
