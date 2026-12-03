//! Host launchers for crates/tusk-kernels/src/quant.rs.

use super::launch::{Kernel, kernel, launch};
use super::{CudaView, CudaViewMut, Stream, bf16, check_len, dev_addr};
use anyhow::{Result, bail};
use std::sync::OnceLock;

/// Hadamard block size along K and the widest row the generic kernel stages in shared memory.
const HADAMARD_BLOCK: usize = 4096;
const HADAMARD_MAX_K: usize = 12288;

/// FP8 (e4m3) per-row quantization of weight rows `w[n, k]`: `q` bytes and fp32 `scales[n]`.
pub fn quantize_rows_fp8(
    w: CudaView<bf16>,
    q: CudaViewMut<u8>,
    scales: CudaViewMut<f32>,
    n: usize,
    k: usize,
    stream: &Stream,
) -> Result<()> {
    if n == 0 || k == 0 {
        return Ok(());
    }
    check_len("quantize_rows_fp8 w", w.len(), n * k)?;
    check_len("quantize_rows_fp8 q", q.len(), n * k)?;
    check_len("quantize_rows_fp8 scales", scales.len(), n)?;
    launch!(kernel!("quantize_rows_fp8_kernel"), n as u32, 256u32, 0, stream;
        dev_addr(&w), dev_addr(&q), dev_addr(&scales), n as i32, k as i32)
}

/// FP8 per-token quantization of activations `x[m, k]`; rows `[m, m_pad)` of `q`/`scales` are
/// zeroed.
pub fn quantize_tokens_fp8(
    x: CudaView<bf16>,
    q: CudaViewMut<u8>,
    scales: CudaViewMut<f32>,
    m: usize,
    m_pad: usize,
    k: usize,
    stream: &Stream,
) -> Result<()> {
    let m_pad = m_pad.max(m);
    if m_pad == 0 || k == 0 {
        return Ok(());
    }
    check_len("quantize_tokens_fp8 x", x.len(), m * k)?;
    check_len("quantize_tokens_fp8 q", q.len(), m_pad * k)?;
    check_len("quantize_tokens_fp8 scales", scales.len(), m_pad)?;
    launch!(kernel!("quantize_tokens_fp8_kernel"), m_pad as u32, 256u32, 0, stream;
        dev_addr(&x), dev_addr(&q), dev_addr(&scales), m as i32, m_pad as i32, k as i32)
}

/// INT8 per-row quantization after a block-diagonal Hadamard rotation (blocks of 4096 along K;
/// a narrower power-of-two K is one block); used for both weight rows and activation rows so
/// `x·wᵀ` is preserved. K is at most 12288. Rows `[m, m_pad)` are zeroed.
pub fn hadamard_quantize_rows_int8(
    x: CudaView<bf16>,
    q: CudaViewMut<u8>,
    scales: CudaViewMut<f32>,
    m: usize,
    m_pad: usize,
    k: usize,
    stream: &Stream,
) -> Result<()> {
    let m_pad = m_pad.max(m);
    if m_pad == 0 || k == 0 {
        return Ok(());
    }
    check_len("hadamard quantize x", x.len(), m * k)?;
    check_len("hadamard quantize q", q.len(), m_pad * k)?;
    check_len("hadamard quantize scales", scales.len(), m_pad)?;
    let (m32, mp32) = (m as i32, m_pad as i32);
    let fast = match k {
        4096 => Some(kernel!("hadamard4096x1_quantize_rows_int8_kernel")),
        8192 => Some(kernel!("hadamard4096x2_quantize_rows_int8_kernel")),
        12288 => Some(kernel!("hadamard4096x3_quantize_rows_int8_kernel")),
        _ => None,
    };
    if let Some(kern) = fast {
        return launch!(kern, m_pad as u32, 256u32, 0, stream;
            dev_addr(&x), dev_addr(&q), dev_addr(&scales), m32, mp32);
    }
    // Generic path: blocks of HADAMARD_BLOCK; a narrower K must be a power of two (one block).
    let block = k.min(HADAMARD_BLOCK);
    if !block.is_power_of_two() || !k.is_multiple_of(block) || k > HADAMARD_MAX_K {
        bail!("hadamard quantize: unsupported K {k}");
    }
    let kern = kernel!("hadamard_quantize_rows_int8_kernel")?;
    // A 12288-wide row needs 48 KiB of dynamic shared memory, which with the static reduction
    // buffer exceeds the default per-block limit; opt in once, at the largest size ever used.
    static ATTR: OnceLock<Result<(), String>> = OnceLock::new();
    ATTR.get_or_init(|| {
        kern.set_max_dynamic_smem(HADAMARD_MAX_K * 4)
            .map_err(|e| e.to_string())
    })
    .clone()
    .map_err(anyhow::Error::msg)?;
    launch!(Ok::<&Kernel, anyhow::Error>(kern), m_pad as u32, 512u32, k * 4, stream;
        dev_addr(&x), dev_addr(&q), dev_addr(&scales), m32, mp32, k as i32, block as i32)
}

/// Launches a rescale kernel on views the caller has checked.
fn dequant_to_bf16(
    vec4: Result<&'static Kernel>,
    scalar: Result<&'static Kernel>,
    (acc, sx, sw, out): (u64, u64, u64, u64),
    m: i32,
    n: i32,
    stream: &Stream,
) -> Result<()> {
    if m <= 0 || n <= 0 {
        return Ok(());
    }
    if n % 4 == 0 {
        let grid = (m as u32, ((n / 4) as u32).div_ceil(256));
        launch!(vec4, grid, 256u32, 0, stream; acc, sx, sw, out, m, n)
    } else {
        let grid = (m as u32, (n as u32).div_ceil(256));
        launch!(scalar, grid, 256u32, 0, stream; acc, sx, sw, out, m, n)
    }
}

/// `out[m, n] = bf16(acc[m, n] * sx[m] * sw[n])`: the INT8 cuBLASLt GEMM's rescale pass.
pub(crate) fn dequant_i32_to_bf16(
    acc: CudaView<i32>,
    sx: CudaView<f32>,
    sw: CudaView<f32>,
    out: CudaViewMut<bf16>,
    m: usize,
    n: usize,
    stream: &Stream,
) -> Result<()> {
    check_dequant(acc.len(), sx.len(), sw.len(), out.len(), m, n)?;
    dequant_to_bf16(
        kernel!("dequant_i32_to_bf16_vec4_kernel"),
        kernel!("dequant_i32_to_bf16_scalar_kernel"),
        (dev_addr(&acc), dev_addr(&sx), dev_addr(&sw), dev_addr(&out)),
        m as i32,
        n as i32,
        stream,
    )
}

/// As [`dequant_i32_to_bf16`] for an f32 accumulator (cuBLASLt FP8 scalar fallback).
pub(crate) fn dequant_f32_to_bf16(
    acc: CudaView<f32>,
    sx: CudaView<f32>,
    sw: CudaView<f32>,
    out: CudaViewMut<bf16>,
    m: usize,
    n: usize,
    stream: &Stream,
) -> Result<()> {
    check_dequant(acc.len(), sx.len(), sw.len(), out.len(), m, n)?;
    dequant_to_bf16(
        kernel!("dequant_f32_to_bf16_vec4_kernel"),
        kernel!("dequant_f32_to_bf16_scalar_kernel"),
        (dev_addr(&acc), dev_addr(&sx), dev_addr(&sw), dev_addr(&out)),
        m as i32,
        n as i32,
        stream,
    )
}

fn check_dequant(acc: usize, sx: usize, sw: usize, out: usize, m: usize, n: usize) -> Result<()> {
    check_len("dequant acc", acc, m * n)?;
    check_len("dequant sx", sx, m)?;
    check_len("dequant sw", sw, n)?;
    check_len("dequant out", out, m * n)
}
