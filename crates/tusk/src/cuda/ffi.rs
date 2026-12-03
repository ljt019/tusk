#![allow(dead_code)]
use std::ffi::{c_char, c_int, c_void};

pub type CudaError = c_int;
pub type CudaStream = *mut c_void;
pub type TuskCublasCtx = *mut c_void;

pub const CUDA_SUCCESS: CudaError = 0;
pub const CUDA_MEMCPY_HOST_TO_DEVICE: c_int = 1;
pub const CUDA_MEMCPY_DEVICE_TO_HOST: c_int = 2;
pub const CUDA_MEMCPY_DEVICE_TO_DEVICE: c_int = 3;

pub const CUDA_DEV_ATTR_COMPUTE_CAPABILITY_MAJOR: c_int = 75;
pub const CUDA_DEV_ATTR_COMPUTE_CAPABILITY_MINOR: c_int = 76;
pub const CUDA_DEV_ATTR_MULTIPROCESSOR_COUNT: c_int = 16;

pub type CudaLibrary = *mut c_void;
pub type CudaKernel = *mut c_void;
pub const CUDA_FUNC_ATTR_MAX_DYNAMIC_SHARED_MEMORY_SIZE: c_int = 8;

#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct Dim3 {
    pub x: u32,
    pub y: u32,
    pub z: u32,
}

pub const TUSK_QUANT_BF16: i32 = 0;
pub const TUSK_QUANT_FP8: i32 = 1;
pub const TUSK_QUANT_INT8: i32 = 2;

unsafe extern "C" {
    // --- CUDA Runtime (libcudart) ---
    pub fn cudaSetDevice(device: c_int) -> CudaError;
    pub fn cudaGetLastError() -> CudaError;
    pub fn cudaGetDevice(device: *mut c_int) -> CudaError;
    pub fn cudaGetDeviceCount(count: *mut c_int) -> CudaError;
    pub fn cudaDeviceGetAttribute(value: *mut c_int, attr: c_int, device: c_int) -> CudaError;
    pub fn cudaMemGetInfo(free: *mut usize, total: *mut usize) -> CudaError;
    pub fn cudaMalloc(dev_ptr: *mut *mut c_void, size: usize) -> CudaError;
    pub fn cudaFree(dev_ptr: *mut c_void) -> CudaError;
    pub fn cudaMallocHost(ptr: *mut *mut c_void, size: usize) -> CudaError;
    pub fn cudaFreeHost(ptr: *mut c_void) -> CudaError;
    pub fn cudaMemcpy(dst: *mut c_void, src: *const c_void, count: usize, kind: c_int)
    -> CudaError;
    pub fn cudaMemcpyAsync(
        dst: *mut c_void,
        src: *const c_void,
        count: usize,
        kind: c_int,
        stream: CudaStream,
    ) -> CudaError;
    pub fn cudaMemsetAsync(
        dev_ptr: *mut c_void,
        value: c_int,
        count: usize,
        stream: CudaStream,
    ) -> CudaError;
    pub fn cudaStreamCreate(p_stream: *mut CudaStream) -> CudaError;
    pub fn cudaStreamDestroy(stream: CudaStream) -> CudaError;
    pub fn cudaStreamSynchronize(stream: CudaStream) -> CudaError;
    pub fn cudaDeviceSynchronize() -> CudaError;
    pub fn cudaGetErrorString(error: CudaError) -> *const c_char;
    pub fn cudaLibraryLoadData(
        library: *mut CudaLibrary,
        code: *const c_void,
        jit_options: *mut c_void,
        jit_option_values: *mut *mut c_void,
        num_jit_options: u32,
        library_options: *mut c_void,
        library_option_values: *mut *mut c_void,
        num_library_options: u32,
    ) -> CudaError;
    pub fn cudaLibraryGetKernel(
        kernel: *mut CudaKernel,
        library: CudaLibrary,
        name: *const c_char,
    ) -> CudaError;
    pub fn cudaLaunchKernel(
        func: *const c_void,
        grid: Dim3,
        block: Dim3,
        args: *mut *mut c_void,
        shared_mem: usize,
        stream: CudaStream,
    ) -> CudaError;
    pub fn cudaFuncSetAttribute(func: *const c_void, attr: c_int, value: c_int) -> CudaError;
}

// Kernels ported to Rust (kernels/), launched from these host wrappers.
pub use super::attention::{
    tusk_attn_prefill_d256, tusk_attn_suffix_splitkv_d256, tusk_vision_attn_varlen_d72,
};
pub use super::cublaslt::{
    tusk_cublas_create, tusk_cublas_destroy, tusk_cublas_fp8_outer_vec_supported,
    tusk_cublas_set_force_cublaslt, tusk_device_identity, tusk_gemm_bf16, tusk_gemm_fp8_w8a8,
    tusk_gemm_int8_w8a8,
};
pub use super::gdn::{
    tusk_gdn_ab_proj_bf16, tusk_gdn_conv1d_prefix, tusk_gdn_conv1d_suffix_ragged,
    tusk_gdn_recurrence,
};
#[allow(unused_imports)] // tusk_gemm_w8a8_choose: tests only
pub use super::gemm_w8a8::{
    tusk_gemm_w8a8_bucket_m, tusk_gemm_w8a8_choose, tusk_gemm_w8a8_fused_config,
    tusk_gemm_w8a8_num_buckets, tusk_gemm_w8a8_num_configs, tusk_gemm_w8a8_num_shapes,
    tusk_gemm_w8a8_set_tuned, tusk_gemm_w8a8_shape,
};
pub use super::mlp::{
    tusk_embed_gather_bf16, tusk_f32_to_bf16, tusk_gather_final_norm_f32,
    tusk_gelu_exact_bias_bf16, tusk_gelu_tanh_bias_bf16, tusk_scatter_vision_embeds,
    tusk_slot_readout_f32, tusk_swiglu_quant,
};
pub use super::norm::{
    tusk_add_bias_bf16, tusk_add_inplace_bf16, tusk_layernorm_bf16, tusk_rmsnorm_gated_quant,
    tusk_rmsnorm_zc_fused,
};
pub use super::quant::{
    tusk_hadamard_quantize_rows_int8, tusk_quantize_rows_fp8, tusk_quantize_tokens_fp8,
};
pub use super::rope::{tusk_attn_qkv_prep, tusk_vision_pos_embed_add, tusk_vision_qkv_rope};
