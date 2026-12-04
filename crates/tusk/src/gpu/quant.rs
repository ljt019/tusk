//! Host launchers for crates/tusk-kernels/src/quant.rs.

use super::launch::{Dim3, kernels};
use super::{DeviceView, DeviceViewMut, DevPtr, Stream, bf16, check_len, dev_ptr};
use anyhow::{Result, bail};

/// Maximum Hadamard block size along K (largest power-of-two factor of K up to this limit).
const HADAMARD_MAX_BLOCK: usize = 4096;

/// Chooses the Hadamard block size for width `k`: largest power-of-two divisor of `k`,
/// capped at `HADAMARD_MAX_BLOCK`.
pub(crate) const fn hadamard_block_size(k: usize) -> usize {
    if k == 0 {
        return 0;
    }
    let pow2 = k.isolate_lowest_one();
    if pow2 > HADAMARD_MAX_BLOCK {
        HADAMARD_MAX_BLOCK
    } else {
        pow2
    }
}

/// FP8 (e4m3) per-row quantization of weight rows `w[n, k]`: `q` bytes and fp32 `scales[n]`.
pub fn quantize_rows_fp8(
    w: DeviceView<bf16>,
    q: DeviceViewMut<u8>,
    scales: DeviceViewMut<f32>,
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
    kernels::quantize_rows_fp8_kernel(
        n as u32,
        256u32,
        0,
        stream,
        dev_ptr(&w),
        dev_ptr(&q),
        dev_ptr(&scales),
        n as i32,
        k as i32,
    )
}

/// FP8 per-token quantization of activations `x[m, k]`; rows `[m, m_pad)` of `q`/`scales` are
/// zeroed.
pub fn quantize_tokens_fp8(
    x: DeviceView<bf16>,
    q: DeviceViewMut<u8>,
    scales: DeviceViewMut<f32>,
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
    kernels::quantize_tokens_fp8_kernel(
        m_pad as u32,
        256u32,
        0,
        stream,
        dev_ptr(&x),
        dev_ptr(&q),
        dev_ptr(&scales),
        m as i32,
        m_pad as i32,
        k as i32,
    )
}

/// INT8 per-row quantization after a block-diagonal Hadamard rotation (largest power-of-two
/// block dividing K, capped at 4096); used for both weight rows and activation rows so `x·wᵀ`
/// is preserved. Rows `[m, m_pad)` are zeroed.
pub fn hadamard_quantize_rows_int8(
    x: DeviceView<bf16>,
    q: DeviceViewMut<u8>,
    scales: DeviceViewMut<f32>,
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
    type FastHadFn = fn(Dim3, Dim3, usize, &Stream, DevPtr, DevPtr, DevPtr, i32, i32) -> Result<()>;
    let fast: Option<(FastHadFn, u32)> = match k {
        2048 => Some((kernels::hadamard2048x1_quantize_rows_int8_kernel, 256)),
        4096 => Some((kernels::hadamard4096x1_quantize_rows_int8_kernel, 256)),
        5120 => Some((kernels::hadamard1024x5_quantize_rows_int8_kernel, 128)),
        6144 => Some((kernels::hadamard2048x3_quantize_rows_int8_kernel, 256)),
        8192 => Some((kernels::hadamard4096x2_quantize_rows_int8_kernel, 256)),
        12288 => Some((kernels::hadamard4096x3_quantize_rows_int8_kernel, 256)),
        _ => None,
    };
    if let Some((kern, threads)) = fast {
        return kern(
            (m_pad as u32).into(),
            threads.into(),
            0,
            stream,
            dev_ptr(&x),
            dev_ptr(&q),
            dev_ptr(&scales),
            m32,
            mp32,
        );
    }
    let block = hadamard_block_size(k);
    if block == 1024 {
        return kernels::hadamard1024_multi_quantize_rows_int8_kernel(
            m_pad as u32,
            128u32,
            0,
            stream,
            dev_ptr(&x),
            dev_ptr(&q),
            dev_ptr(&scales),
            m32,
            mp32,
            (k / 1024) as i32,
        );
    }
    hadamard_quantize_rows_int8_generic(x, q, scales, m, m_pad, k, block, stream)
}

/// Generic shared-memory Hadamard rotation + INT8 quantization (also used by tests to verify
/// bit-equality of the register-resident fast paths).
pub(crate) fn hadamard_quantize_rows_int8_generic(
    x: DeviceView<bf16>,
    q: DeviceViewMut<u8>,
    scales: DeviceViewMut<f32>,
    m: usize,
    m_pad: usize,
    k: usize,
    block: usize,
    stream: &Stream,
) -> Result<()> {
    if block == 0
        || !block.is_power_of_two()
        || block > HADAMARD_MAX_BLOCK
        || !k.is_multiple_of(block)
    {
        bail!("hadamard quantize: unsupported K {k} (block {block})");
    }
    kernels::hadamard_quantize_rows_int8_kernel(
        m_pad as u32,
        512u32,
        block * 4,
        stream,
        dev_ptr(&x),
        dev_ptr(&q),
        dev_ptr(&scales),
        m as i32,
        m_pad as i32,
        k as i32,
        block as i32,
    )
}

type DequantFn =
    fn(Dim3, Dim3, usize, &Stream, DevPtr, DevPtr, DevPtr, DevPtr, i32, i32) -> Result<()>;

/// Launches a rescale kernel on views the caller has checked.
fn dequant_to_bf16(
    vec4: DequantFn,
    scalar: DequantFn,
    (acc, sx, sw, out): (DevPtr, DevPtr, DevPtr, DevPtr),
    m: i32,
    n: i32,
    stream: &Stream,
) -> Result<()> {
    if m <= 0 || n <= 0 {
        return Ok(());
    }
    if n % 4 == 0 {
        let grid = (m as u32, ((n / 4) as u32).div_ceil(256)).into();
        vec4(grid, 256u32.into(), 0, stream, acc, sx, sw, out, m, n)
    } else {
        let grid = (m as u32, (n as u32).div_ceil(256)).into();
        scalar(grid, 256u32.into(), 0, stream, acc, sx, sw, out, m, n)
    }
}

/// `out[m, n] = bf16(acc[m, n] * sx[m] * sw[n])`: the INT8 cuBLASLt GEMM's rescale pass.
pub(crate) fn dequant_i32_to_bf16(
    acc: DeviceView<i32>,
    sx: DeviceView<f32>,
    sw: DeviceView<f32>,
    out: DeviceViewMut<bf16>,
    m: usize,
    n: usize,
    stream: &Stream,
) -> Result<()> {
    check_dequant(acc.len(), sx.len(), sw.len(), out.len(), m, n)?;
    dequant_to_bf16(
        kernels::dequant_i32_to_bf16_vec4_kernel,
        kernels::dequant_i32_to_bf16_scalar_kernel,
        (dev_ptr(&acc), dev_ptr(&sx), dev_ptr(&sw), dev_ptr(&out)),
        m as i32,
        n as i32,
        stream,
    )
}

/// As [`dequant_i32_to_bf16`] for an f32 accumulator (cuBLASLt FP8 scalar fallback).
pub(crate) fn dequant_f32_to_bf16(
    acc: DeviceView<f32>,
    sx: DeviceView<f32>,
    sw: DeviceView<f32>,
    out: DeviceViewMut<bf16>,
    m: usize,
    n: usize,
    stream: &Stream,
) -> Result<()> {
    check_dequant(acc.len(), sx.len(), sw.len(), out.len(), m, n)?;
    dequant_to_bf16(
        kernels::dequant_f32_to_bf16_vec4_kernel,
        kernels::dequant_f32_to_bf16_scalar_kernel,
        (dev_ptr(&acc), dev_ptr(&sx), dev_ptr(&sw), dev_ptr(&out)),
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
