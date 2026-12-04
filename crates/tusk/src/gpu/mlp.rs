//! Host launchers for crates/tusk-kernels/src/mlp.rs.

use super::launch::{Dim3, kernels};
use super::norm::QuantOut;
use super::{
    DevPtr, DeviceView, DeviceViewMut, RowIndices, Stream, bf16, check_len, dev_ptr, opt_ptr,
};
use crate::weights::QuantMode;
use anyhow::{Result, bail};

/// `silu(gate) * up` of `gate_up` rows `[gate | up]` (each `inter` wide), to bf16 `out` and/or
/// a fused per-row quantization (rows `[m, m_pad)` zeroed).
pub fn swiglu_quant(
    gate_up: DeviceView<bf16>,
    out: Option<DeviceViewMut<bf16>>,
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
        None => (QuantMode::Bf16.kernel_code(), DevPtr::NULL, DevPtr::NULL),
        Some(qo) => {
            if qo.mode == QuantMode::Bf16 {
                bail!("swiglu: a quantized output needs an FP8 or INT8 mode");
            }
            check_len("swiglu quantized output", qo.q.len(), m_pad * inter)?;
            check_len("swiglu scales", qo.scales.len(), m_pad)?;
            (qo.mode.kernel_code(), dev_ptr(&qo.q), dev_ptr(&qo.scales))
        }
    };
    let threads = if inter.is_multiple_of(8) && inter <= 20480 {
        512u32
    } else {
        256u32
    };
    kernels::swiglu_quant_kernel(
        m_pad as u32,
        threads,
        0,
        stream,
        dev_ptr(&gate_up),
        opt_ptr(&out),
        q,
        sc,
        m as i32,
        m_pad as i32,
        inter as i32,
        mode,
    )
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
    x: DeviceViewMut<bf16>,
    bias: DeviceView<bf16>,
    m: usize,
    n: usize,
    stream: &Stream,
) -> Result<()> {
    if m == 0 || n == 0 {
        return Ok(());
    }
    check_len("gelu x", x.len(), m * n)?;
    check_len("gelu bias", bias.len(), n)?;
    type GeluFn = fn(Dim3, Dim3, usize, &Stream, DevPtr, DevPtr, i32, i32) -> Result<()>;
    let (grid, k): (Dim3, GeluFn) = if n.is_multiple_of(8) {
        let grid = (m as u32, ((n / 8) as u32).div_ceil(256)).into();
        let k: GeluFn = match kind {
            Gelu::Tanh => kernels::gelu_tanh_bias_vec8_kernel,
            Gelu::Exact => kernels::gelu_exact_bias_vec8_kernel,
        };
        (grid, k)
    } else {
        let grid = (m as u32, (n as u32).div_ceil(256)).into();
        let k: GeluFn = match kind {
            Gelu::Tanh => kernels::gelu_tanh_bias_scalar_kernel,
            Gelu::Exact => kernels::gelu_exact_bias_scalar_kernel,
        };
        (grid, k)
    };
    k(
        grid,
        256u32.into(),
        0,
        stream,
        dev_ptr(&x),
        dev_ptr(&bias),
        m as i32,
        n as i32,
    )
}

/// `out[t] = table[token_ids[t]]` (ids outside the vocabulary give zero rows).
pub fn embed_gather(
    table: DeviceView<bf16>,
    token_ids: DeviceView<u32>,
    out: DeviceViewMut<bf16>,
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
    kernels::embed_gather_bf16_kernel(
        t as u32,
        256u32,
        0,
        stream,
        dev_ptr(&table),
        dev_ptr(&token_ids),
        dev_ptr(&out),
        t as i32,
        h as i32,
        vocab_size as i32,
    )
}

/// `prefix_embeds[vis_positions[i]] = vis_embeds[i]`.
pub fn scatter_vision_embeds(
    prefix_embeds: DeviceViewMut<bf16>,
    vis_embeds: DeviceView<bf16>,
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
    kernels::scatter_vision_embeds_kernel(
        n_vis as u32,
        256u32,
        0,
        stream,
        dev_ptr(&prefix_embeds),
        dev_ptr(&vis_embeds),
        vis_positions.ptr(),
        n_vis as i32,
        h as i32,
    )
}

/// For each branch, RMSNorm (fp32 out) of row `end_indices[b]` of `residual (+ delta)`.
pub fn gather_final_norm(
    residual: DeviceView<bf16>,
    delta: Option<DeviceView<bf16>>,
    norm_w: DeviceView<bf16>,
    end_indices: &RowIndices,
    out: DeviceViewMut<f32>,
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
    kernels::gather_final_norm_f32_kernel(
        b as u32,
        256u32,
        0,
        stream,
        dev_ptr(&residual),
        opt_ptr(&delta),
        dev_ptr(&norm_w),
        end_indices.ptr(),
        dev_ptr(&out),
        b as i32,
        h as i32,
        eps,
    )
}

/// `logits[b, s] = h[b] . slot_w[s]` in fp32.
pub fn slot_readout(
    h_f32: DeviceView<f32>,
    slot_w: DeviceView<f32>,
    logits: DeviceViewMut<f32>,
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
    kernels::slot_readout_f32_kernel(
        (n_slots as u32, (b as u32).div_ceil(4)),
        128u32,
        0,
        stream,
        dev_ptr(&h_f32),
        dev_ptr(&slot_w),
        dev_ptr(&logits),
        b as i32,
        n_slots as i32,
        h as i32,
    )
}

/// Rounds the first `n` fp32 values to bf16.
pub fn f32_to_bf16(
    src: DeviceView<f32>,
    dst: DeviceViewMut<bf16>,
    n: usize,
    stream: &Stream,
) -> Result<()> {
    if n == 0 {
        return Ok(());
    }
    check_len("f32_to_bf16 src", src.len(), n)?;
    check_len("f32_to_bf16 dst", dst.len(), n)?;
    kernels::f32_to_bf16_kernel(
        n.div_ceil(256) as u32,
        256u32,
        0,
        stream,
        dev_ptr(&src),
        dev_ptr(&dst),
        n as i64,
    )
}
