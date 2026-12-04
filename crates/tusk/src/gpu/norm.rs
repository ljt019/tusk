//! Host launchers for crates/tusk-kernels/src/norm.rs.

use super::launch::kernels;
use super::{DeviceView, DeviceViewMut, DevPtr, Stream, bf16, check_len, dev_ptr, opt_ptr};
use crate::weights::QuantMode;
use anyhow::{Result, bail};

/// An optional fused per-row quantization output: `q` is `[m_pad, h]` FP8/INT8 bytes and
/// `scales` `[m_pad]`; rows `[m, m_pad)` are zeroed.
pub struct QuantOut<'a> {
    pub mode: QuantMode,
    pub q: DeviceViewMut<'a, u8>,
    pub scales: DeviceViewMut<'a, f32>,
}

fn quant_parts(
    what: &str,
    quant: &Option<QuantOut<'_>>,
    m_pad: usize,
    width: usize,
) -> Result<(i32, DevPtr, DevPtr)> {
    match quant {
        None => Ok((QuantMode::Bf16.kernel_code(), DevPtr::NULL, DevPtr::NULL)),
        Some(qo) => {
            if qo.mode == QuantMode::Bf16 {
                bail!("{what}: a quantized output needs an FP8 or INT8 mode");
            }
            check_len(what, qo.q.len(), m_pad * width)?;
            check_len(what, qo.scales.len(), m_pad)?;
            Ok((qo.mode.kernel_code(), dev_ptr(&qo.q), dev_ptr(&qo.scales)))
        }
    }
}

/// Zero-centered RMSNorm (`x * rsqrt(mean(x^2) + eps) * (1 + w)`) of `residual` rows, after an
/// optional fused `residual += delta`, writing bf16 `out` and/or a quantized copy.
pub fn rmsnorm_zc_fused(
    residual: DeviceViewMut<bf16>,
    delta: Option<DeviceView<bf16>>,
    weight: DeviceView<bf16>,
    out: Option<DeviceViewMut<bf16>>,
    quant: Option<QuantOut>,
    m: usize,
    m_pad: usize,
    h: usize,
    eps: f32,
    stream: &Stream,
) -> Result<()> {
    let m_pad = m_pad.max(m);
    if m_pad == 0 || h == 0 {
        return Ok(());
    }
    check_len("rmsnorm residual", residual.len(), m * h)?;
    if let Some(d) = &delta {
        check_len("rmsnorm delta", d.len(), m * h)?;
    }
    check_len("rmsnorm weight", weight.len(), h)?;
    if let Some(o) = &out {
        check_len("rmsnorm out", o.len(), m * h)?;
    }
    if out.is_none() && quant.is_none() {
        bail!("rmsnorm: no output");
    }
    let (mode, q, sc) = quant_parts("rmsnorm quantized output", &quant, m_pad, h)?;
    kernels::rmsnorm_zc_fused_kernel(
        m_pad as u32,
        256u32,
        0,
        stream,
        dev_ptr(&residual),
        opt_ptr(&delta),
        dev_ptr(&weight),
        opt_ptr(&out),
        q,
        sc,
        m as i32,
        m_pad as i32,
        h as i32,
        eps,
        mode,
    )
}

/// Gated RMSNorm (`w * norm(x) * silu(z)`, per value head) with an optional fused quantization.
pub fn rmsnorm_gated_quant(
    x: DeviceView<bf16>,
    z: DeviceView<bf16>,
    weight: DeviceView<bf16>,
    out: Option<DeviceViewMut<bf16>>,
    quant: Option<QuantOut>,
    m: usize,
    m_pad: usize,
    num_v_heads: usize,
    head_v_dim: usize,
    eps: f32,
    stream: &Stream,
) -> Result<()> {
    let m_pad = m_pad.max(m);
    if m_pad == 0 {
        return Ok(());
    }
    let h = num_v_heads * head_v_dim;
    check_len("gated rmsnorm x", x.len(), m * h)?;
    check_len("gated rmsnorm z", z.len(), m * h)?;
    check_len("gated rmsnorm weight", weight.len(), head_v_dim)?;
    if let Some(o) = &out {
        check_len("gated rmsnorm out", o.len(), m * h)?;
    }
    // The kernel stages its output in shared memory only up to 6144 columns; wider rows read
    // the bf16 output back.
    if out.is_none() && (quant.is_none() || h > 6144) {
        bail!("gated rmsnorm: needs a bf16 output");
    }
    let (mode, q, sc) = quant_parts("gated rmsnorm quantized output", &quant, m_pad, h)?;
    kernels::rmsnorm_gated_quant_kernel(
        m_pad as u32,
        256u32,
        0,
        stream,
        dev_ptr(&x),
        dev_ptr(&z),
        dev_ptr(&weight),
        opt_ptr(&out),
        q,
        sc,
        m as i32,
        m_pad as i32,
        num_v_heads as i32,
        head_v_dim as i32,
        eps,
        mode,
    )
}

/// LayerNorm with weight and bias over rows of `h`.
pub fn layernorm(
    x: DeviceView<bf16>,
    weight: DeviceView<bf16>,
    bias: DeviceView<bf16>,
    out: DeviceViewMut<bf16>,
    m: usize,
    h: usize,
    eps: f32,
    stream: &Stream,
) -> Result<()> {
    if m == 0 || h == 0 {
        return Ok(());
    }
    check_len("layernorm x", x.len(), m * h)?;
    check_len("layernorm weight", weight.len(), h)?;
    check_len("layernorm bias", bias.len(), h)?;
    check_len("layernorm out", out.len(), m * h)?;
    kernels::layernorm_bf16_kernel(
        m as u32,
        256u32,
        0,
        stream,
        dev_ptr(&x),
        dev_ptr(&weight),
        dev_ptr(&bias),
        dev_ptr(&out),
        m as i32,
        h as i32,
        eps,
    )
}

/// `dst[i] += src[i]` for the first `n` elements.
pub fn add_inplace(
    dst: DeviceViewMut<bf16>,
    src: DeviceView<bf16>,
    n: usize,
    stream: &Stream,
) -> Result<()> {
    if n == 0 {
        return Ok(());
    }
    check_len("add_inplace dst", dst.len(), n)?;
    check_len("add_inplace src", src.len(), n)?;
    let blocks = n.div_ceil(256) as u32;
    kernels::add_inplace_bf16_kernel(
        blocks,
        256u32,
        0,
        stream,
        dev_ptr(&dst),
        dev_ptr(&src),
        n as i64,
    )
}

/// `x[m, n] += bias[n]`.
pub fn add_bias(
    x: DeviceViewMut<bf16>,
    bias: DeviceView<bf16>,
    m: usize,
    n: usize,
    stream: &Stream,
) -> Result<()> {
    if m == 0 || n == 0 {
        return Ok(());
    }
    check_len("add_bias x", x.len(), m * n)?;
    check_len("add_bias bias", bias.len(), n)?;
    if n.is_multiple_of(8) {
        let n_vec = (n / 8) as u32;
        kernels::add_bias_bf16_vec8_kernel(
            (m as u32, n_vec.div_ceil(256)),
            256u32,
            0,
            stream,
            dev_ptr(&x),
            dev_ptr(&bias),
            m as i32,
            n as i32,
        )
    } else {
        kernels::add_bias_bf16_scalar_kernel(
            (m as u32, (n as u32).div_ceil(256)),
            256u32,
            0,
            stream,
            dev_ptr(&x),
            dev_ptr(&bias),
            m as i32,
            n as i32,
        )
    }
}
