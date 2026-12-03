//! Host launchers for kernels/src/mlp.rs.

use super::ffi::{self, CudaError, CudaStream};
use super::launch::{kernel, launch};
use std::ffi::{c_int, c_void};

pub unsafe fn tusk_swiglu_quant(
    gate_up_bf16: *const c_void,
    out_bf16: *mut c_void,
    out_q: *mut c_void,
    out_scales: *mut f32,
    m: c_int,
    m_pad: c_int,
    inter: c_int,
    quant_mode: c_int,
    stream: CudaStream,
) -> CudaError {
    let m_pad = m_pad.max(m);
    if m_pad <= 0 || inter <= 0 {
        return ffi::CUDA_SUCCESS;
    }
    let threads = if (inter & 7) == 0 && inter <= 12288 {
        512
    } else {
        256
    };
    launch!(kernel!("swiglu_quant_kernel"), m_pad, threads, 0, stream;
        gate_up_bf16, out_bf16, out_q, out_scales, m, m_pad, inter, quant_mode)
}

pub unsafe fn tusk_gelu_tanh_bias_bf16(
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
        launch!(kernel!("gelu_tanh_bias_vec8_kernel"), (m, (n_vec + 255) / 256), 256, 0, stream;
            x_bf16, bias_bf16, m, n)
    } else {
        launch!(kernel!("gelu_tanh_bias_scalar_kernel"), (m, (n + 255) / 256), 256, 0, stream;
            x_bf16, bias_bf16, m, n)
    }
}

pub unsafe fn tusk_gelu_exact_bias_bf16(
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
        launch!(kernel!("gelu_exact_bias_vec8_kernel"), (m, (n_vec + 255) / 256), 256, 0, stream;
            x_bf16, bias_bf16, m, n)
    } else {
        launch!(kernel!("gelu_exact_bias_scalar_kernel"), (m, (n + 255) / 256), 256, 0, stream;
            x_bf16, bias_bf16, m, n)
    }
}

pub unsafe fn tusk_embed_gather_bf16(
    table_bf16: *const c_void,
    token_ids: *const u32,
    out_bf16: *mut c_void,
    t: c_int,
    h: c_int,
    vocab_size: c_int,
    stream: CudaStream,
) -> CudaError {
    if t <= 0 || h <= 0 {
        return ffi::CUDA_SUCCESS;
    }
    launch!(kernel!("embed_gather_bf16_kernel"), t, 256, 0, stream;
        table_bf16, token_ids, out_bf16, t, h, vocab_size)
}

pub unsafe fn tusk_scatter_vision_embeds(
    prefix_embeds_bf16: *mut c_void,
    vis_embeds_bf16: *const c_void,
    vis_positions: *const i32,
    n_vis: c_int,
    h: c_int,
    stream: CudaStream,
) -> CudaError {
    if n_vis <= 0 || h <= 0 {
        return ffi::CUDA_SUCCESS;
    }
    launch!(kernel!("scatter_vision_embeds_kernel"), n_vis, 256, 0, stream;
        prefix_embeds_bf16, vis_embeds_bf16, vis_positions, n_vis, h)
}

pub unsafe fn tusk_gather_final_norm_f32(
    residual_bf16: *const c_void,
    delta_bf16: *const c_void,
    norm_w_bf16: *const c_void,
    end_indices: *const i32,
    out_f32: *mut f32,
    b: c_int,
    h: c_int,
    eps: f32,
    stream: CudaStream,
) -> CudaError {
    if b <= 0 || h <= 0 {
        return ffi::CUDA_SUCCESS;
    }
    launch!(kernel!("gather_final_norm_f32_kernel"), b, 256, 0, stream;
        residual_bf16, delta_bf16, norm_w_bf16, end_indices, out_f32, b, h, eps)
}

pub unsafe fn tusk_slot_readout_f32(
    h_f32: *const f32,
    slot_w_f32: *const f32,
    logits_f32: *mut f32,
    b: c_int,
    n_slots: c_int,
    h: c_int,
    stream: CudaStream,
) -> CudaError {
    if b <= 0 || n_slots <= 0 || h <= 0 {
        return ffi::CUDA_SUCCESS;
    }
    launch!(kernel!("slot_readout_f32_kernel"), (n_slots, (b + 3) / 4), 128, 0, stream;
        h_f32, slot_w_f32, logits_f32, b, n_slots, h)
}

pub unsafe fn tusk_f32_to_bf16(
    src: *const f32,
    dst_bf16: *mut c_void,
    n: i64,
    stream: CudaStream,
) -> CudaError {
    if n <= 0 {
        return ffi::CUDA_SUCCESS;
    }
    let blocks = ((n + 255) / 256) as i32;
    launch!(kernel!("f32_to_bf16_kernel"), blocks, 256, 0, stream; src, dst_bf16, n)
}
