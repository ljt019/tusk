//! Host launchers for crates/tusk-kernels/src/rope.rs.

use super::launch::{kernel, launch};
use super::{AsDev, CudaSlice, Dev, DevMut, Stream, bf16, check_len};
use anyhow::{Result, bail};
use parking_lot::Mutex;
use std::collections::HashMap;

/// RoPE inverse frequencies on the device, one buffer per (length, rotary width, theta), uploaded
/// on first use and kept for the life of the process.
fn inv_freq(stream: &Stream, n: usize, denom: usize, theta: f64) -> Result<Dev<'static, f32>> {
    static CACHE: Mutex<Option<HashMap<(usize, usize, u64), &'static CudaSlice<f32>>>> =
        Mutex::new(None);
    let mut cache = CACHE.lock();
    let map = cache.get_or_insert_with(HashMap::new);
    let key = (n, denom, theta.to_bits());
    if let Some(buf) = map.get(&key) {
        return Ok(buf.dev());
    }
    let host: Vec<f32> = (0..n)
        .map(|j| (1.0 / theta.powf((2.0 * j as f64) / denom as f64)) as f32)
        .collect();
    let buf: &'static CudaSlice<f32> = Box::leak(Box::new(super::upload(stream, &host)?));
    map.insert(key, buf);
    Ok(buf.dev())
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
    qkv_raw: Dev<bf16>,
    q_norm_w: Dev<bf16>,
    k_norm_w: Dev<bf16>,
    (pos_t, pos_h, pos_w): (Dev<i32>, Dev<i32>, Dev<i32>),
    q_out: DevMut<bf16>,
    gate_out: DevMut<bf16>,
    k_out: DevMut<bf16>,
    v_out: DevMut<bf16>,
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
    for p in [pos_t, pos_h, pos_w] {
        check_len("attn_qkv_prep positions", p.len(), t)?;
    }
    check_len("attn_qkv_prep q_out", q_out.len(), t * qh * hd)?;
    check_len("attn_qkv_prep gate_out", gate_out.len(), t * qh * hd)?;
    check_len("attn_qkv_prep k_out", k_out.len(), t * kvh * hd)?;
    check_len("attn_qkv_prep v_out", v_out.len(), t * kvh * hd)?;
    let freq = inv_freq(stream, s.rotary_dim / 2, s.rotary_dim, s.rope_theta)?;
    launch!(kernel!("attn_qkv_prep_kernel"), (t as u32, (qh + kvh) as u32), hd as u32, 0, stream;
        qkv_raw.addr(), q_norm_w.addr(), k_norm_w.addr(), freq.addr(), pos_t.addr(), pos_h.addr(),
        pos_w.addr(), q_out.addr(), gate_out.addr(), k_out.addr(), v_out.addr(),
        t as i32, qh as i32, kvh as i32, hd as i32, s.rotary_dim as i32, s.sec1, s.sec2, s.eps,
        s.kv_head_major as i32)
}

/// `hidden[p, d] += sum_k weights[p, k] * pos_embed[indices[p, k], d]` (bilinear position
/// embedding of the vision tower). `indices` must be valid rows of `pos_embed`.
pub unsafe fn vision_pos_embed_add(
    hidden: DevMut<bf16>,
    pos_embed: Dev<bf16>,
    indices: Dev<i32>,
    weights: Dev<f32>,
    n: usize,
    h: usize,
    stream: &Stream,
) -> Result<()> {
    if n == 0 || h == 0 {
        return Ok(());
    }
    check_len("vision_pos_embed_add hidden", hidden.len(), n * h)?;
    check_len("vision_pos_embed_add indices", indices.len(), 4 * n)?;
    check_len("vision_pos_embed_add weights", weights.len(), 4 * n)?;
    launch!(kernel!("vision_pos_embed_add_kernel"), n as u32, 256u32, 0, stream;
        hidden.addr(), pos_embed.addr(), indices.addr(), weights.addr(), n as i32, h as i32)
}

/// Splits vision QKV rows and applies 2D axial RoPE at the given `(row, col)` patch positions.
pub fn vision_qkv_rope(
    qkv: Dev<bf16>,
    pos_hw: Dev<i32>,
    q_out: DevMut<bf16>,
    k_out: DevMut<bf16>,
    v_out: DevMut<bf16>,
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
    launch!(kernel!("vision_qkv_rope_kernel"), (n as u32, num_heads as u32), threads, 0, stream;
        qkv.addr(), pos_hw.addr(), freq.addr(), q_out.addr(), k_out.addr(), v_out.addr(),
        n as i32, num_heads as i32, head_dim as i32)
}
