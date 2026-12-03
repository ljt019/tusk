//! Host launchers for kernels/src/norm.rs.

use super::ffi::{self, CudaError, CudaStream};
use super::launch::{kernel, launch};
use std::ffi::{c_int, c_void};

pub unsafe fn tusk_rmsnorm_zc_fused(
    residual_bf16: *mut c_void,
    delta_bf16: *const c_void,
    weight_bf16: *const c_void,
    out_bf16: *mut c_void,
    out_q: *mut c_void,
    out_scales: *mut f32,
    m: c_int,
    m_pad: c_int,
    h: c_int,
    eps: f32,
    quant_mode: c_int,
    stream: CudaStream,
) -> CudaError {
    let m_pad = m_pad.max(m);
    if m_pad <= 0 || h <= 0 {
        return ffi::CUDA_SUCCESS;
    }
    launch!(kernel!("rmsnorm_zc_fused_kernel"), m_pad, 256, 0, stream;
        residual_bf16, delta_bf16, weight_bf16, out_bf16, out_q, out_scales, m, m_pad, h, eps, quant_mode)
}

pub unsafe fn tusk_rmsnorm_gated_quant(
    x_bf16: *const c_void,
    z_bf16: *const c_void,
    weight_bf16: *const c_void,
    out_bf16: *mut c_void,
    out_q: *mut c_void,
    out_scales: *mut f32,
    m: c_int,
    m_pad: c_int,
    num_v_heads: c_int,
    head_v_dim: c_int,
    eps: f32,
    quant_mode: c_int,
    stream: CudaStream,
) -> CudaError {
    let m_pad = m_pad.max(m);
    if m_pad <= 0 {
        return ffi::CUDA_SUCCESS;
    }
    launch!(kernel!("rmsnorm_gated_quant_kernel"), m_pad, 256, 0, stream;
        x_bf16, z_bf16, weight_bf16, out_bf16, out_q, out_scales, m, m_pad, num_v_heads, head_v_dim,
        eps, quant_mode)
}

pub unsafe fn tusk_layernorm_bf16(
    x_bf16: *const c_void,
    weight_bf16: *const c_void,
    bias_bf16: *const c_void,
    out_bf16: *mut c_void,
    m: c_int,
    h: c_int,
    eps: f32,
    stream: CudaStream,
) -> CudaError {
    if m <= 0 || h <= 0 {
        return ffi::CUDA_SUCCESS;
    }
    launch!(kernel!("layernorm_bf16_kernel"), m, 256, 0, stream;
        x_bf16, weight_bf16, bias_bf16, out_bf16, m, h, eps)
}

pub unsafe fn tusk_add_inplace_bf16(
    dst_bf16: *mut c_void,
    src_bf16: *const c_void,
    n: i64,
    stream: CudaStream,
) -> CudaError {
    if n <= 0 {
        return ffi::CUDA_SUCCESS;
    }
    let blocks = ((n + 255) / 256) as i32;
    launch!(kernel!("add_inplace_bf16_kernel"), blocks, 256, 0, stream; dst_bf16, src_bf16, n)
}

pub unsafe fn tusk_add_bias_bf16(
    x_bf16: *mut c_void,
    bias_bf16: *const c_void,
    m: c_int,
    n: c_int,
    stream: CudaStream,
) -> CudaError {
    if m <= 0 || n <= 0 {
        return ffi::CUDA_SUCCESS;
    }
    if (n & 7) == 0 {
        let n_vec = n >> 3;
        launch!(kernel!("add_bias_bf16_vec8_kernel"), (m, (n_vec + 255) / 256), 256, 0, stream;
            x_bf16, bias_bf16, m, n)
    } else {
        launch!(kernel!("add_bias_bf16_scalar_kernel"), (m, (n + 255) / 256), 256, 0, stream;
            x_bf16, bias_bf16, m, n)
    }
}
