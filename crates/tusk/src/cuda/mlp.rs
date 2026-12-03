//! Host launchers for crates/tusk-kernels/src/mlp.rs.

use super::launch::{kernel, launch};
use super::norm::QuantOut;
use super::{CudaView, CudaViewMut, RowIndices, Stream, bf16, check_len, dev_addr, opt_addr};
use crate::weights::QuantMode;
use anyhow::{Result, bail};

/// `silu(gate) * up` of `gate_up` rows `[gate | up]` (each `inter` wide), to bf16 `out` and/or
/// a fused per-row quantization (rows `[m, m_pad)` zeroed).
pub fn swiglu_quant(
    gate_up: CudaView<bf16>,
    out: Option<CudaViewMut<bf16>>,
    quant: Option<QuantOut>,
    m: usize,
    m_pad: usize,
    inter: usize,
    stream: &Stream,
) -> Result<()> {
    let m_pad = m_pad.max(m);
    if m_pad == 0 || inter == 0 {
        return Ok(());
    }
    check_len("swiglu gate_up", gate_up.len(), m * 2 * inter)?;
    if let Some(o) = &out {
        check_len("swiglu out", o.len(), m * inter)?;
    }
    if out.is_none() && quant.is_none() {
        bail!("swiglu: no output");
    }
    let (mode, q, sc) = match &quant {
        None => (QuantMode::Bf16.kernel_code(), 0, 0),
        Some(qo) => {
            if qo.mode == QuantMode::Bf16 {
                bail!("swiglu: a quantized output needs an FP8 or INT8 mode");
            }
            check_len("swiglu quantized output", qo.q.len(), m_pad * inter)?;
            check_len("swiglu scales", qo.scales.len(), m_pad)?;
            (qo.mode.kernel_code(), dev_addr(&qo.q), dev_addr(&qo.scales))
        }
    };
    let threads = if inter.is_multiple_of(8) && inter <= 12288 {
        512u32
    } else {
        256u32
    };
    launch!(kernel!("swiglu_quant_kernel"), m_pad as u32, threads, 0, stream;
        dev_addr(&gate_up), opt_addr(&out), q, sc, m as i32, m_pad as i32, inter as i32, mode)
}

/// Which GELU a [`gelu_bias`] applies.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Gelu {
    Tanh,
    Exact,
}

/// `x[m, n] = gelu(x[m, n] + bias[n])` in place.
pub fn gelu_bias(
    kind: Gelu,
    x: CudaViewMut<bf16>,
    bias: CudaView<bf16>,
    m: usize,
    n: usize,
    stream: &Stream,
) -> Result<()> {
    if m == 0 || n == 0 {
        return Ok(());
    }
    check_len("gelu x", x.len(), m * n)?;
    check_len("gelu bias", bias.len(), n)?;
    let (m32, n32) = (m as i32, n as i32);
    if n.is_multiple_of(8) {
        let grid = (m as u32, ((n / 8) as u32).div_ceil(256));
        let k = match kind {
            Gelu::Tanh => kernel!("gelu_tanh_bias_vec8_kernel"),
            Gelu::Exact => kernel!("gelu_exact_bias_vec8_kernel"),
        };
        launch!(k, grid, 256u32, 0, stream; dev_addr(&x), dev_addr(&bias), m32, n32)
    } else {
        let grid = (m as u32, (n as u32).div_ceil(256));
        let k = match kind {
            Gelu::Tanh => kernel!("gelu_tanh_bias_scalar_kernel"),
            Gelu::Exact => kernel!("gelu_exact_bias_scalar_kernel"),
        };
        launch!(k, grid, 256u32, 0, stream; dev_addr(&x), dev_addr(&bias), m32, n32)
    }
}

/// `out[t] = table[token_ids[t]]` (ids outside the vocabulary give zero rows).
pub fn embed_gather(
    table: CudaView<bf16>,
    token_ids: CudaView<u32>,
    out: CudaViewMut<bf16>,
    t: usize,
    h: usize,
    vocab_size: usize,
    stream: &Stream,
) -> Result<()> {
    if t == 0 || h == 0 {
        return Ok(());
    }
    check_len("embed_gather table", table.len(), vocab_size * h)?;
    check_len("embed_gather ids", token_ids.len(), t)?;
    check_len("embed_gather out", out.len(), t * h)?;
    launch!(kernel!("embed_gather_bf16_kernel"), t as u32, 256u32, 0, stream;
        dev_addr(&table), dev_addr(&token_ids), dev_addr(&out),
        t as i32, h as i32, vocab_size as i32)
}

/// `prefix_embeds[vis_positions[i]] = vis_embeds[i]`.
pub fn scatter_vision_embeds(
    prefix_embeds: CudaViewMut<bf16>,
    vis_embeds: CudaView<bf16>,
    vis_positions: &RowIndices,
    n_vis: usize,
    h: usize,
    stream: &Stream,
) -> Result<()> {
    if n_vis == 0 || h == 0 {
        return Ok(());
    }
    check_len(
        "scatter_vision_embeds prefix_embeds",
        prefix_embeds.len(),
        vis_positions.row_limit() * h,
    )?;
    check_len(
        "scatter_vision_embeds vis_embeds",
        vis_embeds.len(),
        n_vis * h,
    )?;
    check_len(
        "scatter_vision_embeds positions",
        vis_positions.len(),
        n_vis,
    )?;
    launch!(kernel!("scatter_vision_embeds_kernel"), n_vis as u32, 256u32, 0, stream;
        dev_addr(&prefix_embeds), dev_addr(&vis_embeds), vis_positions.addr(), n_vis as i32, h as i32)
}

/// For each branch, RMSNorm (fp32 out) of row `end_indices[b]` of `residual (+ delta)`.
pub fn gather_final_norm(
    residual: CudaView<bf16>,
    delta: Option<CudaView<bf16>>,
    norm_w: CudaView<bf16>,
    end_indices: &RowIndices,
    out: CudaViewMut<f32>,
    b: usize,
    h: usize,
    eps: f32,
    stream: &Stream,
) -> Result<()> {
    if b == 0 || h == 0 {
        return Ok(());
    }
    let need_rows = end_indices.row_limit() * h;
    check_len("gather_final_norm residual", residual.len(), need_rows)?;
    if let Some(d) = &delta {
        check_len("gather_final_norm delta", d.len(), need_rows)?;
    }
    check_len("gather_final_norm norm_w", norm_w.len(), h)?;
    check_len("gather_final_norm end_indices", end_indices.len(), b)?;
    check_len("gather_final_norm out", out.len(), b * h)?;
    launch!(kernel!("gather_final_norm_f32_kernel"), b as u32, 256u32, 0, stream;
        dev_addr(&residual), opt_addr(&delta), dev_addr(&norm_w), end_indices.addr(),
        dev_addr(&out), b as i32, h as i32, eps)
}

/// `logits[b, s] = h[b] . slot_w[s]` in fp32.
pub fn slot_readout(
    h_f32: CudaView<f32>,
    slot_w: CudaView<f32>,
    logits: CudaViewMut<f32>,
    b: usize,
    n_slots: usize,
    h: usize,
    stream: &Stream,
) -> Result<()> {
    if b == 0 || n_slots == 0 || h == 0 {
        return Ok(());
    }
    check_len("slot_readout h", h_f32.len(), b * h)?;
    check_len("slot_readout slot_w", slot_w.len(), n_slots * h)?;
    check_len("slot_readout logits", logits.len(), b * n_slots)?;
    launch!(kernel!("slot_readout_f32_kernel"), (n_slots as u32, (b as u32).div_ceil(4)), 128u32, 0, stream;
        dev_addr(&h_f32), dev_addr(&slot_w), dev_addr(&logits),
        b as i32, n_slots as i32, h as i32)
}

/// Rounds the first `n` fp32 values to bf16.
pub fn f32_to_bf16(
    src: CudaView<f32>,
    dst: CudaViewMut<bf16>,
    n: usize,
    stream: &Stream,
) -> Result<()> {
    if n == 0 {
        return Ok(());
    }
    check_len("f32_to_bf16 src", src.len(), n)?;
    check_len("f32_to_bf16 dst", dst.len(), n)?;
    launch!(kernel!("f32_to_bf16_kernel"), n.div_ceil(256) as u32, 256u32, 0, stream;
        dev_addr(&src), dev_addr(&dst), n as i64)
}
