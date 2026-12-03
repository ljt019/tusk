//! Host launchers for kernels/src/gdn.rs.

use super::ffi::{self, CudaError, CudaStream};
use super::launch::{kernel, launch};
use std::ffi::{c_int, c_void};

const CUDA_ERROR_INVALID_VALUE: CudaError = 1;
const GDN_K_DIM: i32 = 128;
const GDN_V_TILE: i32 = 32;

pub unsafe fn tusk_gdn_ab_proj_bf16(
    x_bf16: *const c_void,
    wa_bf16: *const c_void,
    wb_bf16: *const c_void,
    out_a_bf16: *mut c_void,
    out_b_bf16: *mut c_void,
    t: c_int,
    v: c_int,
    h: c_int,
    stream: CudaStream,
) -> CudaError {
    if t <= 0 || v <= 0 || h <= 0 {
        return ffi::CUDA_SUCCESS;
    }
    launch!(kernel!("gdn_ab_proj_bf16_kernel"), (t, v), 128, 0, stream;
        x_bf16, wa_bf16, wb_bf16, out_a_bf16, out_b_bf16, t, v, h)
}

pub unsafe fn tusk_gdn_conv1d_prefix(
    qkvz_bf16: *const c_void,
    conv_w_bf16: *const c_void,
    conv_state_out_bf16: *mut c_void,
    q_out: *mut c_void,
    k_out: *mut c_void,
    v_out: *mut c_void,
    z_out: *mut c_void,
    t: c_int,
    key_dim: c_int,
    value_dim: c_int,
    stream: CudaStream,
) -> CudaError {
    let conv_dim = 2 * key_dim + value_dim;
    if t <= 0 {
        if !conv_state_out_bf16.is_null() && conv_dim > 0 {
            return unsafe {
                ffi::cudaMemsetAsync(conv_state_out_bf16, 0, conv_dim as usize * 3 * 2, stream)
            };
        }
        return ffi::CUDA_SUCCESS;
    }
    let total_stride = conv_dim + value_dim;
    let threads = 256;
    // Tokens on grid.x (2^31-1 limit), channel tiles on grid.y.
    launch!(kernel!("gdn_conv1d_prefix_kernel"), (t, (total_stride + threads - 1) / threads), threads, 0, stream;
        qkvz_bf16, conv_w_bf16, conv_state_out_bf16, q_out, k_out, v_out, z_out, t, key_dim, value_dim)
}

pub unsafe fn tusk_gdn_conv1d_suffix_ragged(
    qkvz_bf16: *const c_void,
    conv_w_bf16: *const c_void,
    cu_seqlens: *const i32,
    token_to_branch: *const i32,
    prefix_conv_ptrs: *const *const c_void,
    q_out: *mut c_void,
    k_out: *mut c_void,
    v_out: *mut c_void,
    z_out: *mut c_void,
    total_t: c_int,
    key_dim: c_int,
    value_dim: c_int,
    stream: CudaStream,
) -> CudaError {
    if total_t <= 0 {
        return ffi::CUDA_SUCCESS;
    }
    let total_stride = 2 * key_dim + 2 * value_dim;
    let threads = 256;
    launch!(kernel!("gdn_conv1d_suffix_ragged_kernel"), (total_t, (total_stride + threads - 1) / threads), threads, 0, stream;
        qkvz_bf16, conv_w_bf16, cu_seqlens, token_to_branch, prefix_conv_ptrs,
        q_out, k_out, v_out, z_out, total_t, key_dim, value_dim)
}

pub unsafe fn tusk_gdn_recurrence(
    q_bf16: *const c_void,
    k_bf16: *const c_void,
    v_bf16: *const c_void,
    a_proj_bf16: *const c_void,
    b_proj_bf16: *const c_void,
    a_log_bf16: *const c_void,
    dt_bias_bf16: *const c_void,
    cu_seqlens: *const i32,
    init_state_ptrs: *const *const f32,
    final_state_out: *mut f32,
    out_bf16: *mut c_void,
    num_branches: c_int,
    num_k_heads: c_int,
    num_v_heads: c_int,
    stream: CudaStream,
) -> CudaError {
    if num_branches <= 0 {
        return ffi::CUDA_SUCCESS;
    }
    if num_k_heads <= 0 || num_v_heads <= 0 || num_v_heads % num_k_heads != 0 {
        return CUDA_ERROR_INVALID_VALUE;
    }
    launch!(kernel!("gdn_recurrence_kernel"), (num_branches * num_v_heads, GDN_K_DIM / GDN_V_TILE), GDN_K_DIM, 0, stream;
        q_bf16, k_bf16, v_bf16, a_proj_bf16, b_proj_bf16, a_log_bf16, dt_bias_bf16, cu_seqlens,
        init_state_ptrs, final_state_out, out_bf16, num_branches, num_k_heads, num_v_heads)
}
