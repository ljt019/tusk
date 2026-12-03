//! Host launchers for kernels/src/attention.rs.

use super::ffi::{self, CudaError, CudaStream};
use super::launch::{kernel, launch};
use std::ffi::{c_int, c_void};

const CUDA_ERROR_INVALID_VALUE: CudaError = 1;
const ATTN_PREFILL_WARPS: i32 = 4;
const ATTN_SUFFIX_WARPS: i32 = 2;
const ATTN_WARPS_GEN: i32 = 4;
const VIS_WARPS: i32 = 4;
const VIS_BQ: i32 = VIS_WARPS * 16;

pub unsafe fn tusk_attn_prefill_d256(
    q_bf16: *const c_void,
    gate_bf16: *const c_void,
    k_cache_bf16: *const c_void,
    v_cache_bf16: *const c_void,
    out_bf16: *mut c_void,
    t: c_int,
    num_q_heads: c_int,
    num_kv_heads: c_int,
    is_causal: c_int,
    stream: CudaStream,
) -> CudaError {
    if t <= 0 {
        return ffi::CUDA_SUCCESS;
    }
    if num_kv_heads <= 0 || num_q_heads <= 0 || num_q_heads % num_kv_heads != 0 {
        return CUDA_ERROR_INVALID_VALUE;
    }
    if num_q_heads == num_kv_heads * 4 {
        let bq = ATTN_PREFILL_WARPS * 4;
        launch!(kernel!("attn_prefill_d256_gqa4_tc_kernel"), ((t + bq - 1) / bq, num_kv_heads),
            ATTN_PREFILL_WARPS * 32, 0, stream;
            q_bf16, gate_bf16, k_cache_bf16, v_cache_bf16, out_bf16, t, num_q_heads, is_causal)
    } else {
        launch!(kernel!("attn_prefill_d256_gen_kernel"),
            ((t + ATTN_WARPS_GEN - 1) / ATTN_WARPS_GEN, num_q_heads), ATTN_WARPS_GEN * 32, 0, stream;
            q_bf16, gate_bf16, k_cache_bf16, v_cache_bf16, out_bf16, t, num_q_heads, num_kv_heads,
            is_causal)
    }
}

pub unsafe fn tusk_attn_suffix_splitkv_d256(
    q_suf: *const c_void,
    gate_suf: *const c_void,
    k_suf: *const c_void,
    v_suf: *const c_void,
    cu_seqlens: *const i32,
    prefix_lens: *const i32,
    prefix_k_ptrs: *const *const c_void,
    prefix_v_ptrs: *const *const c_void,
    out_suf: *mut c_void,
    num_branches: c_int,
    max_branch_len: c_int,
    num_q_heads: c_int,
    num_kv_heads: c_int,
    is_causal: c_int,
    stream: CudaStream,
) -> CudaError {
    if num_branches <= 0 || max_branch_len <= 0 {
        return ffi::CUDA_SUCCESS;
    }
    if num_kv_heads <= 0 || num_q_heads <= 0 || num_q_heads % num_kv_heads != 0 {
        return CUDA_ERROR_INVALID_VALUE;
    }
    if num_q_heads == num_kv_heads * 4 {
        let bq = ATTN_SUFFIX_WARPS * 4;
        launch!(kernel!("attn_suffix_splitkv_d256_gqa4_tc_kernel"),
            ((max_branch_len + bq - 1) / bq, num_branches * num_kv_heads), ATTN_SUFFIX_WARPS * 32, 0, stream;
            q_suf, gate_suf, k_suf, v_suf, cu_seqlens, prefix_lens, prefix_k_ptrs, prefix_v_ptrs,
            out_suf, num_branches, num_q_heads, num_kv_heads, is_causal)
    } else {
        launch!(kernel!("attn_suffix_splitkv_d256_gen_kernel"),
            ((max_branch_len + ATTN_WARPS_GEN - 1) / ATTN_WARPS_GEN, num_branches * num_q_heads),
            ATTN_WARPS_GEN * 32, 0, stream;
            q_suf, gate_suf, k_suf, v_suf, cu_seqlens, prefix_lens, prefix_k_ptrs, prefix_v_ptrs,
            out_suf, num_branches, num_q_heads, num_kv_heads, is_causal)
    }
}

pub unsafe fn tusk_vision_attn_varlen_d72(
    q_bf16: *const c_void,
    k_bf16: *const c_void,
    v_bf16: *const c_void,
    cu_seqlens: *const i32,
    out_bf16: *mut c_void,
    num_segs: c_int,
    max_seg_len: c_int,
    num_heads: c_int,
    stream: CudaStream,
) -> CudaError {
    if num_segs <= 0 || max_seg_len <= 0 {
        return ffi::CUDA_SUCCESS;
    }
    launch!(kernel!("vision_attn_varlen_d72_tc_kernel"),
        ((max_seg_len + VIS_BQ - 1) / VIS_BQ, num_segs * num_heads), VIS_WARPS * 32, 0, stream;
        q_bf16, k_bf16, v_bf16, cu_seqlens, out_bf16, num_segs, num_heads)
}
