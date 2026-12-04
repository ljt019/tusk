//! Host launchers for crates/tusk-kernels/src/rope.rs.

use super::launch::kernels;
use super::{
    DeviceBuf, DeviceView, DeviceViewMut, PtrTable, RowIndices, SeqLens, Stream, TokToBranch, bf16,
    check_len, dev_ptr,
};
use anyhow::{Result, bail};
use parking_lot::Mutex;
use std::collections::HashMap;

/// RoPE inverse frequencies on the device, one buffer per (length, rotary width, theta), uploaded
/// on first use and kept for the life of the process.
fn inv_freq(
    stream: &Stream,
    n: usize,
    denom: usize,
    theta: f64,
) -> Result<DeviceView<'static, f32>> {
    static CACHE: Mutex<Option<HashMap<(usize, usize, u64), &'static DeviceBuf<f32>>>> =
        Mutex::new(None);
    let mut cache = CACHE.lock();
    let map = cache.get_or_insert_with(HashMap::new);
    let key = (n, denom, theta.to_bits());
    if let Some(buf) = map.get(&key) {
        return Ok(buf.as_view());
    }
    let host: Vec<f32> = (0..n)
        .map(|j| (1.0 / theta.powf((2.0 * j as f64) / denom as f64)) as f32)
        .collect();
    let buf: &'static DeviceBuf<f32> = Box::leak(Box::new(super::upload(stream, &host)?));
    map.insert(key, buf);
    Ok(buf.as_view())
}

/// Pre-uploads the text and (optional) vision RoPE inverse-frequency tables at startup so no
/// request triggers a lazy GPU upload.
pub fn warm_inv_freq(
    stream: &Stream,
    text_rotary_dim: usize,
    text_theta: f64,
    vision: Option<(usize, f64)>,
) -> Result<()> {
    let _ = inv_freq(stream, text_rotary_dim / 2, text_rotary_dim, text_theta)?;
    if let Some((head_dim, theta)) = vision {
        let _ = inv_freq(stream, head_dim / 4, head_dim / 2, theta)?;
    }
    Ok(())
}

/// Shapes for [`attn_qkv_prep`].
pub struct QkvPrepShape {
    pub t: usize,
    pub num_q_heads: usize,
    pub num_kv_heads: usize,
    pub head_dim: usize,
    pub rotary_dim: usize,
    /// Interleaved M-RoPE section boundaries (temporal / height / width).
    pub sec1: i32,
    pub sec2: i32,
    pub rope_theta: f64,
    pub eps: f32,
    /// K/V written head-major `[kv_heads, T, D]` (prefix cache) instead of `[T, kv_heads, D]`.
    pub kv_head_major: bool,
}

/// Splits fused QKV(+gate) rows, applies zero-centered RMSNorm to q and k, and interleaved
/// 3D M-RoPE. `qkv_raw` rows are `[q_heads * (q, gate) | kv_heads * k | kv_heads * v]`.
pub fn attn_qkv_prep(
    s: &QkvPrepShape,
    qkv_raw: DeviceView<bf16>,
    q_norm_w: DeviceView<bf16>,
    k_norm_w: DeviceView<bf16>,
    (pos_t, pos_h, pos_w): (DeviceView<i32>, DeviceView<i32>, DeviceView<i32>),
    q_out: DeviceViewMut<bf16>,
    gate_out: DeviceViewMut<bf16>,
    k_out: DeviceViewMut<bf16>,
    v_out: DeviceViewMut<bf16>,
    stream: &Stream,
) -> Result<()> {
    if s.t == 0 {
        return Ok(());
    }
    let (t, qh, kvh, hd) = (s.t, s.num_q_heads, s.num_kv_heads, s.head_dim);
    if hd == 0 || hd > 256 || hd % 32 != 0 || s.rotary_dim == 0 || s.rotary_dim > 128 {
        bail!(
            "attn_qkv_prep: unsupported head_dim {hd} / rotary_dim {}",
            s.rotary_dim
        );
    }
    check_len(
        "attn_qkv_prep qkv_raw",
        qkv_raw.len(),
        t * (qh * 2 * hd + 2 * kvh * hd),
    )?;
    check_len("attn_qkv_prep q_norm_w", q_norm_w.len(), hd)?;
    check_len("attn_qkv_prep k_norm_w", k_norm_w.len(), hd)?;
    for p in [&pos_t, &pos_h, &pos_w] {
        check_len("attn_qkv_prep positions", p.len(), t)?;
    }
    check_len("attn_qkv_prep q_out", q_out.len(), t * qh * hd)?;
    check_len("attn_qkv_prep gate_out", gate_out.len(), t * qh * hd)?;
    check_len("attn_qkv_prep k_out", k_out.len(), t * kvh * hd)?;
    check_len("attn_qkv_prep v_out", v_out.len(), t * kvh * hd)?;
    let freq = inv_freq(stream, s.rotary_dim / 2, s.rotary_dim, s.rope_theta)?;
    kernels::attn_qkv_prep_kernel(
        (t as u32, (qh + kvh) as u32),
        hd as u32,
        0,
        stream,
        dev_ptr(&qkv_raw),
        dev_ptr(&q_norm_w),
        dev_ptr(&k_norm_w),
        dev_ptr(&freq),
        dev_ptr(&pos_t),
        dev_ptr(&pos_h),
        dev_ptr(&pos_w),
        dev_ptr(&q_out),
        dev_ptr(&gate_out),
        dev_ptr(&k_out),
        dev_ptr(&v_out),
        t as i32,
        qh as i32,
        kvh as i32,
        hd as i32,
        s.rotary_dim as i32,
        s.sec1,
        s.sec2,
        s.eps,
        s.kv_head_major as i32,
    )
}

/// Ragged multi-prefix QKV preparation: writes contiguous `q_out`/`gate_out` `[total_t, q_heads, D]`
/// and scatters head-major K/V `[kv_heads, P_b, D]` into per-prefix buffers `k_ptrs[b]`/`v_ptrs[b]`.
pub fn attn_qkv_prep_ragged(
    s: &QkvPrepShape,
    qkv_raw: DeviceView<bf16>,
    q_norm_w: DeviceView<bf16>,
    k_norm_w: DeviceView<bf16>,
    (pos_t, pos_h, pos_w): (DeviceView<i32>, DeviceView<i32>, DeviceView<i32>),
    cu_seqlens: &SeqLens,
    token_to_branch: &TokToBranch,
    q_out: DeviceViewMut<bf16>,
    gate_out: DeviceViewMut<bf16>,
    k_ptrs: PtrTable<bf16>,
    v_ptrs: PtrTable<bf16>,
    stream: &Stream,
) -> Result<()> {
    let total_t = cu_seqlens.total_tokens();
    if total_t == 0 {
        return Ok(());
    }
    let (qh, kvh, hd) = (s.num_q_heads, s.num_kv_heads, s.head_dim);
    if hd == 0 || hd > 256 || hd % 32 != 0 || s.rotary_dim == 0 || s.rotary_dim > 128 {
        bail!(
            "attn_qkv_prep_ragged: unsupported head_dim {hd} / rotary_dim {}",
            s.rotary_dim
        );
    }
    if token_to_branch.len() != total_t || token_to_branch.num_branches() != cu_seqlens.num_seqs() {
        bail!("attn_qkv_prep_ragged: token_to_branch does not match cu_seqlens");
    }
    check_len(
        "attn_qkv_prep_ragged qkv_raw",
        qkv_raw.len(),
        total_t * (qh * 2 * hd + 2 * kvh * hd),
    )?;
    check_len("attn_qkv_prep_ragged q_norm_w", q_norm_w.len(), hd)?;
    check_len("attn_qkv_prep_ragged k_norm_w", k_norm_w.len(), hd)?;
    for p in [&pos_t, &pos_h, &pos_w] {
        check_len("attn_qkv_prep_ragged positions", p.len(), total_t)?;
    }
    check_len("attn_qkv_prep_ragged q_out", q_out.len(), total_t * qh * hd)?;
    check_len(
        "attn_qkv_prep_ragged gate_out",
        gate_out.len(),
        total_t * qh * hd,
    )?;
    check_len(
        "attn_qkv_prep_ragged k_ptrs",
        k_ptrs.len(),
        cu_seqlens.num_seqs(),
    )?;
    check_len(
        "attn_qkv_prep_ragged v_ptrs",
        v_ptrs.len(),
        cu_seqlens.num_seqs(),
    )?;
    check_len(
        "attn_qkv_prep_ragged k stride",
        k_ptrs.min_elems(),
        kvh * hd,
    )?;
    check_len(
        "attn_qkv_prep_ragged v stride",
        v_ptrs.min_elems(),
        kvh * hd,
    )?;
    let freq = inv_freq(stream, s.rotary_dim / 2, s.rotary_dim, s.rope_theta)?;
    kernels::attn_qkv_prep_ragged_kernel(
        (total_t as u32, (qh + kvh) as u32),
        hd as u32,
        0,
        stream,
        dev_ptr(&qkv_raw),
        dev_ptr(&q_norm_w),
        dev_ptr(&k_norm_w),
        dev_ptr(&freq),
        dev_ptr(&pos_t),
        dev_ptr(&pos_h),
        dev_ptr(&pos_w),
        cu_seqlens.ptr(),
        token_to_branch.ptr(),
        dev_ptr(&q_out),
        dev_ptr(&gate_out),
        k_ptrs.ptr(),
        v_ptrs.ptr(),
        total_t as i32,
        qh as i32,
        kvh as i32,
        hd as i32,
        s.rotary_dim as i32,
        s.sec1,
        s.sec2,
        s.eps,
    )
}

/// `hidden[p, d] += sum_k weights[p, k] * pos_embed[indices[p, k], d]` (bilinear position
/// embedding of the vision tower).
pub fn vision_pos_embed_add(
    hidden: DeviceViewMut<bf16>,
    pos_embed: DeviceView<bf16>,
    indices: &RowIndices,
    weights: DeviceView<f32>,
    n: usize,
    h: usize,
    stream: &Stream,
) -> Result<()> {
    if n == 0 || h == 0 {
        return Ok(());
    }
    check_len("vision_pos_embed_add hidden", hidden.len(), n * h)?;
    check_len(
        "vision_pos_embed_add pos_embed",
        pos_embed.len(),
        indices.row_limit() * h,
    )?;
    check_len("vision_pos_embed_add indices", indices.len(), 4 * n)?;
    check_len("vision_pos_embed_add weights", weights.len(), 4 * n)?;
    kernels::vision_pos_embed_add_kernel(
        n as u32,
        256u32,
        0,
        stream,
        dev_ptr(&hidden),
        dev_ptr(&pos_embed),
        indices.ptr(),
        dev_ptr(&weights),
        n as i32,
        h as i32,
    )
}

/// Splits vision QKV rows and applies 2D axial RoPE at the given `(row, col)` patch positions.
pub fn vision_qkv_rope(
    qkv: DeviceView<bf16>,
    pos_hw: DeviceView<i32>,
    q_out: DeviceViewMut<bf16>,
    k_out: DeviceViewMut<bf16>,
    v_out: DeviceViewMut<bf16>,
    n: usize,
    num_heads: usize,
    head_dim: usize,
    rope_theta: f64,
    stream: &Stream,
) -> Result<()> {
    if n == 0 {
        return Ok(());
    }
    if head_dim == 0 || head_dim > 128 || !head_dim.is_multiple_of(4) {
        bail!("vision_qkv_rope: unsupported head_dim {head_dim}");
    }
    let dim = num_heads * head_dim;
    check_len("vision_qkv_rope qkv", qkv.len(), n * 3 * dim)?;
    check_len("vision_qkv_rope pos_hw", pos_hw.len(), 2 * n)?;
    for o in [&q_out, &k_out, &v_out] {
        check_len("vision_qkv_rope output", o.len(), n * dim)?;
    }
    let freq = inv_freq(stream, head_dim / 4, head_dim / 2, rope_theta)?;
    let threads = (head_dim as u32 + 31) & !31;
    kernels::vision_qkv_rope_kernel(
        (n as u32, num_heads as u32),
        threads,
        0,
        stream,
        dev_ptr(&qkv),
        dev_ptr(&pos_hw),
        dev_ptr(&freq),
        dev_ptr(&q_out),
        dev_ptr(&k_out),
        dev_ptr(&v_out),
        n as i32,
        num_heads as i32,
        head_dim as i32,
    )
}
