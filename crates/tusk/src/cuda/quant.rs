//! Host launchers for kernels/src/quant.rs.

use super::ffi::{self, CudaError, CudaStream};
use super::launch::{kernel, launch};
use std::ffi::{c_int, c_void};
use std::sync::OnceLock;

const CUDA_ERROR_INVALID_VALUE: CudaError = 1;
/// Hadamard block size along K and the widest row the generic kernel stages in shared memory.
const HADAMARD_BLOCK: c_int = 4096;
const HADAMARD_MAX_K: c_int = 12288;

pub unsafe fn tusk_quantize_rows_fp8(
    w_bf16: *const c_void,
    q_fp8: *mut c_void,
    scales: *mut f32,
    n: c_int,
    k: c_int,
    stream: CudaStream,
) -> CudaError {
    if n <= 0 || k <= 0 {
        return ffi::CUDA_SUCCESS;
    }
    launch!(kernel!("quantize_rows_fp8_kernel"), n, 256, 0, stream; w_bf16, q_fp8, scales, n, k)
}

pub unsafe fn tusk_quantize_tokens_fp8(
    x_bf16: *const c_void,
    xq_fp8: *mut c_void,
    scales: *mut f32,
    m: c_int,
    m_pad: c_int,
    k: c_int,
    stream: CudaStream,
) -> CudaError {
    let m_pad = m_pad.max(m);
    if m_pad <= 0 || k <= 0 {
        return ffi::CUDA_SUCCESS;
    }
    launch!(kernel!("quantize_tokens_fp8_kernel"), m_pad, 256, 0, stream;
        x_bf16, xq_fp8, scales, m, m_pad, k)
}

/// INT8 per-row quantization after a block-diagonal Hadamard rotation (blocks of 4096 along K;
/// a narrower power-of-two K is one block); used for both weight rows and activation rows so
/// `x·wᵀ` is preserved. K is at most 12288.
pub unsafe fn tusk_hadamard_quantize_rows_int8(
    x_bf16: *const c_void,
    q_int8: *mut c_void,
    scales: *mut f32,
    m: c_int,
    m_pad: c_int,
    k: c_int,
    stream: CudaStream,
) -> CudaError {
    let m_pad = m_pad.max(m);
    if m_pad <= 0 || k <= 0 {
        return ffi::CUDA_SUCCESS;
    }
    let fast = match k {
        4096 => Some(kernel!("hadamard4096x1_quantize_rows_int8_kernel")),
        8192 => Some(kernel!("hadamard4096x2_quantize_rows_int8_kernel")),
        12288 => Some(kernel!("hadamard4096x3_quantize_rows_int8_kernel")),
        _ => None,
    };
    if let Some(kern) = fast {
        return launch!(kern, m_pad, 256, 0, stream; x_bf16, q_int8, scales, m, m_pad);
    }
    // Generic path: blocks of HADAMARD_BLOCK; a narrower K must be a power of two (one block).
    let block = k.min(HADAMARD_BLOCK);
    if (block & (block - 1)) != 0 || k % block != 0 || k > HADAMARD_MAX_K {
        return CUDA_ERROR_INVALID_VALUE;
    }
    let kern = match kernel!("hadamard_quantize_rows_int8_kernel") {
        Ok(kern) => kern,
        Err(e) => return e,
    };
    // A 12288-wide row needs 48 KiB of dynamic shared memory, which with the static reduction
    // buffer exceeds the default per-block limit; opt in once, at the largest size ever used.
    static ATTR: OnceLock<CudaError> = OnceLock::new();
    let attr = *ATTR.get_or_init(|| kern.set_max_dynamic_smem(HADAMARD_MAX_K as usize * 4));
    if attr != ffi::CUDA_SUCCESS {
        return attr;
    }
    launch!(Ok::<_, CudaError>(kern), m_pad, 512, k as usize * 4, stream;
        x_bf16, q_int8, scales, m, m_pad, k, block)
}

unsafe fn dequant_to_bf16(
    vec4: Result<super::launch::Kernel, CudaError>,
    scalar: Result<super::launch::Kernel, CudaError>,
    acc: *const c_void,
    sx: *const f32,
    sw: *const f32,
    out_bf16: *mut c_void,
    m: c_int,
    n: c_int,
    stream: CudaStream,
) -> CudaError {
    if m <= 0 || n <= 0 {
        return ffi::CUDA_SUCCESS;
    }
    if (n & 3) == 0 {
        let n_vec = n >> 2;
        launch!(vec4, (m, (n_vec + 255) / 256), 256, 0, stream; acc, sx, sw, out_bf16, m, n)
    } else {
        launch!(scalar, (m, (n + 255) / 256), 256, 0, stream; acc, sx, sw, out_bf16, m, n)
    }
}

/// `out[m, n] = bf16(acc[m, n] * sx[m] * sw[n])`: the INT8 GEMM's separate rescale pass.
/// Also called from cublaslt.cu, hence the C ABI.
pub unsafe fn tusk_dequant_i32_to_bf16(
    acc: *const i32,
    sx: *const f32,
    sw: *const f32,
    out_bf16: *mut c_void,
    m: c_int,
    n: c_int,
    stream: CudaStream,
) -> CudaError {
    unsafe {
        dequant_to_bf16(
            kernel!("dequant_i32_to_bf16_vec4_kernel"),
            kernel!("dequant_i32_to_bf16_scalar_kernel"),
            acc as *const c_void,
            sx,
            sw,
            out_bf16,
            m,
            n,
            stream,
        )
    }
}

/// As [`tusk_dequant_i32_to_bf16`] for an f32 accumulator (cuBLASLt FP8 scalar fallback).
pub unsafe fn tusk_dequant_f32_to_bf16(
    acc: *const f32,
    sx: *const f32,
    sw: *const f32,
    out_bf16: *mut c_void,
    m: c_int,
    n: c_int,
    stream: CudaStream,
) -> CudaError {
    unsafe {
        dequant_to_bf16(
            kernel!("dequant_f32_to_bf16_vec4_kernel"),
            kernel!("dequant_f32_to_bf16_scalar_kernel"),
            acc as *const c_void,
            sx,
            sw,
            out_bf16,
            m,
            n,
            stream,
        )
    }
}
