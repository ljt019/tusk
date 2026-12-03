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

    // --- src/cuda/cublaslt.cu ---
    pub fn tusk_cublas_create(device_id: c_int) -> TuskCublasCtx;
    pub fn tusk_cublas_destroy(ctx: TuskCublasCtx);
    pub fn tusk_cublas_fp8_outer_vec_supported(ctx: TuskCublasCtx) -> c_int;
    /// Benchmarks: route W8A8 GEMMs through cuBLASLt + rescale instead of the fused kernel.
    pub fn tusk_cublas_set_force_cublaslt(ctx: TuskCublasCtx, force: c_int);
    pub fn tusk_gemm_bf16(
        ctx: TuskCublasCtx,
        x_bf16: *const c_void,
        w_bf16: *const c_void,
        y_bf16: *mut c_void,
        m: c_int,
        n: c_int,
        k: c_int,
        stream: CudaStream,
    ) -> c_int;
    pub fn tusk_gemm_int8_w8a8(
        ctx: TuskCublasCtx,
        x_i8: *const c_void,
        sx: *const f32,
        w_i8: *const c_void,
        sw: *const f32,
        y_bf16: *mut c_void,
        m: c_int,
        m_cap: c_int,
        n: c_int,
        k: c_int,
        stream: CudaStream,
    ) -> c_int;
    pub fn tusk_gemm_fp8_w8a8(
        ctx: TuskCublasCtx,
        x_fp8: *const c_void,
        sx: *const f32,
        w_fp8: *const c_void,
        sw: *const f32,
        y_bf16: *mut c_void,
        m: c_int,
        m_cap: c_int,
        n: c_int,
        k: c_int,
        stream: CudaStream,
    ) -> c_int;

    // --- src/cuda/quant.cu ---
    pub fn tusk_quantize_rows_fp8(
        w_bf16: *const c_void,
        q_fp8: *mut c_void,
        scales: *mut f32,
        n: c_int,
        k: c_int,
        stream: CudaStream,
    ) -> CudaError;
    pub fn tusk_quantize_tokens_fp8(
        x_bf16: *const c_void,
        xq_fp8: *mut c_void,
        scales: *mut f32,
        m: c_int,
        m_pad: c_int,
        k: c_int,
        stream: CudaStream,
    ) -> CudaError;
    /// tusk's fused-epilogue W8A8 GEMM with one specific tile configuration (gemm_w8a8.cu);
    /// cudaErrorNotSupported if the shape does not fit it. Benchmarks and tests only.
    pub fn tusk_gemm_w8a8_fused_config(
        fp8: c_int,
        config: c_int,
        x_q: *const c_void,
        sx: *const f32,
        w_q: *const c_void,
        sw: *const f32,
        y_bf16: *mut c_void,
        m: c_int,
        n: c_int,
        k: c_int,
        stream: CudaStream,
    ) -> CudaError;
    pub fn tusk_gemm_w8a8_num_configs() -> c_int;
    pub fn tusk_gemm_w8a8_num_shapes() -> c_int;
    pub fn tusk_gemm_w8a8_num_buckets() -> c_int;
    pub fn tusk_gemm_w8a8_shape(i: c_int, n: *mut c_int, k: *mut c_int);
    pub fn tusk_gemm_w8a8_bucket_m(b: c_int) -> c_int;
    /// Installs one tuned selection cell (config, or -1 = cuBLASLt for INT8).
    pub fn tusk_gemm_w8a8_set_tuned(
        fp8: c_int,
        shape: c_int,
        bucket: c_int,
        config: c_int,
    ) -> CudaError;
    pub fn tusk_device_identity(
        device: c_int,
        name: *mut std::ffi::c_char,
        len: c_int,
        driver_version: *mut c_int,
    ) -> CudaError;
    /// The fused configuration a W8A8 call would use, or -1 when it goes to cuBLASLt.
    pub fn tusk_gemm_w8a8_choose(sm: c_int, fp8: c_int, m: c_int, n: c_int, k: c_int) -> c_int;
    /// `out[m, n] = bf16(acc[m, n] * sx[m] * sw[n])`: the INT8 GEMM's separate rescale pass.
    pub fn tusk_dequant_i32_to_bf16(
        acc: *const i32,
        sx: *const f32,
        sw: *const f32,
        out_bf16: *mut c_void,
        m: c_int,
        n: c_int,
        stream: CudaStream,
    ) -> CudaError;
    /// INT8 per-row quantization after a block-diagonal Hadamard rotation (blocks of 4096 along K;
    /// a narrower power-of-two K is one block); used for both weight rows and activation rows so
    /// `x·wᵀ` is preserved. K is at most 12288.
    pub fn tusk_hadamard_quantize_rows_int8(
        x_bf16: *const c_void,
        q_int8: *mut c_void,
        scales: *mut f32,
        m: c_int,
        m_pad: c_int,
        k: c_int,
        stream: CudaStream,
    ) -> CudaError;

    // --- src/cuda/norm.cu ---
    pub fn tusk_rmsnorm_zc_fused(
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
    ) -> CudaError;
    pub fn tusk_rmsnorm_gated_quant(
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
    ) -> CudaError;
    pub fn tusk_layernorm_bf16(
        x_bf16: *const c_void,
        weight_bf16: *const c_void,
        bias_bf16: *const c_void,
        out_bf16: *mut c_void,
        m: c_int,
        h: c_int,
        eps: f32,
        stream: CudaStream,
    ) -> CudaError;
    pub fn tusk_add_inplace_bf16(
        dst_bf16: *mut c_void,
        src_bf16: *const c_void,
        n: i64,
        stream: CudaStream,
    ) -> CudaError;
    pub fn tusk_add_bias_bf16(
        x_bf16: *mut c_void,
        bias_bf16: *const c_void,
        m: c_int,
        n: c_int,
        stream: CudaStream,
    ) -> CudaError;

    // --- src/cuda/rope.cu ---
    pub fn tusk_attn_qkv_prep(
        qkv_raw: *const c_void,
        q_norm_w: *const c_void,
        k_norm_w: *const c_void,
        pos_t: *const i32,
        pos_h: *const i32,
        pos_w: *const i32,
        q_out: *mut c_void,
        gate_out: *mut c_void,
        k_out: *mut c_void,
        v_out: *mut c_void,
        t: c_int,
        num_q_heads: c_int,
        num_kv_heads: c_int,
        head_dim: c_int,
        rotary_dim: c_int,
        sec1: c_int,
        sec2: c_int,
        rope_theta: f64,
        eps: f32,
        kv_head_major: c_int,
        stream: CudaStream,
    ) -> CudaError;
    pub fn tusk_vision_pos_embed_add(
        hidden_bf16: *mut c_void,
        pos_embed_bf16: *const c_void,
        indices: *const i32,
        weights: *const f32,
        n: c_int,
        h: c_int,
        stream: CudaStream,
    ) -> CudaError;
    pub fn tusk_vision_qkv_rope(
        qkv_bf16: *const c_void,
        pos_hw: *const i32,
        q_out: *mut c_void,
        k_out: *mut c_void,
        v_out: *mut c_void,
        n: c_int,
        num_heads: c_int,
        head_dim: c_int,
        rope_theta: f64,
        stream: CudaStream,
    ) -> CudaError;

    // --- src/cuda/gdn.cu ---
    pub fn tusk_gdn_ab_proj_bf16(
        x_bf16: *const c_void,
        wa_bf16: *const c_void,
        wb_bf16: *const c_void,
        out_a_bf16: *mut c_void,
        out_b_bf16: *mut c_void,
        t: c_int,
        v: c_int,
        h: c_int,
        stream: CudaStream,
    ) -> CudaError;
    pub fn tusk_gdn_conv1d_prefix(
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
    ) -> CudaError;
    pub fn tusk_gdn_conv1d_suffix_ragged(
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
    ) -> CudaError;
    pub fn tusk_gdn_recurrence(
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
    ) -> CudaError;

    // --- src/cuda/attention.cu ---
    pub fn tusk_attn_prefill_d256(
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
    ) -> CudaError;
    pub fn tusk_attn_suffix_splitkv_d256(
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
    ) -> CudaError;
    pub fn tusk_vision_attn_varlen_d72(
        q_bf16: *const c_void,
        k_bf16: *const c_void,
        v_bf16: *const c_void,
        cu_seqlens: *const i32,
        out_bf16: *mut c_void,
        num_segs: c_int,
        max_seg_len: c_int,
        num_heads: c_int,
        stream: CudaStream,
    ) -> CudaError;

    // --- src/cuda/mlp.cu ---
    pub fn tusk_swiglu_quant(
        gate_up_bf16: *const c_void,
        out_bf16: *mut c_void,
        out_q: *mut c_void,
        out_scales: *mut f32,
        m: c_int,
        m_pad: c_int,
        inter: c_int,
        quant_mode: c_int,
        stream: CudaStream,
    ) -> CudaError;
    pub fn tusk_gelu_tanh_bias_bf16(
        x_bf16: *mut c_void,
        bias_bf16: *const c_void,
        m: c_int,
        n: c_int,
        stream: CudaStream,
    ) -> CudaError;
    pub fn tusk_gelu_exact_bias_bf16(
        x_bf16: *mut c_void,
        bias_bf16: *const c_void,
        m: c_int,
        n: c_int,
        stream: CudaStream,
    ) -> CudaError;
    pub fn tusk_embed_gather_bf16(
        table_bf16: *const c_void,
        token_ids: *const u32,
        out_bf16: *mut c_void,
        t: c_int,
        h: c_int,
        vocab_size: c_int,
        stream: CudaStream,
    ) -> CudaError;
    pub fn tusk_scatter_vision_embeds(
        prefix_embeds_bf16: *mut c_void,
        vis_embeds_bf16: *const c_void,
        vis_positions: *const i32,
        n_vis: c_int,
        h: c_int,
        stream: CudaStream,
    ) -> CudaError;
    pub fn tusk_gather_final_norm_f32(
        residual_bf16: *const c_void,
        delta_bf16: *const c_void,
        norm_w_bf16: *const c_void,
        end_indices: *const i32,
        out_f32: *mut f32,
        b: c_int,
        h: c_int,
        eps: f32,
        stream: CudaStream,
    ) -> CudaError;
    pub fn tusk_slot_readout_f32(
        h_f32: *const f32,
        slot_w_f32: *const f32,
        logits_f32: *mut f32,
        b: c_int,
        n_slots: c_int,
        h: c_int,
        stream: CudaStream,
    ) -> CudaError;
    pub fn tusk_f32_to_bf16(
        src: *const f32,
        dst_bf16: *mut c_void,
        n: i64,
        stream: CudaStream,
    ) -> CudaError;
}
