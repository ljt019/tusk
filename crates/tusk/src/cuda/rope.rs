//! Host launchers for kernels/src/rope.rs.

use super::ffi::{self, CudaError, CudaStream};
use super::launch::{kernel, launch};
use parking_lot::Mutex;
use std::collections::HashMap;
use std::ffi::{c_int, c_void};

const CUDA_ERROR_INVALID_VALUE: CudaError = 1;

/// Device buffers of RoPE inverse frequencies, one per (length, rotary width, theta), uploaded on
/// first use and kept for the life of the process (kernels may still be reading them).
fn inv_freq(n: usize, denom: usize, theta: f64) -> Result<*const f32, CudaError> {
    struct Ptr(*mut c_void);
    // SAFETY: device pointers are plain addresses; this one is never freed.
    unsafe impl Send for Ptr {}
    static CACHE: Mutex<Option<HashMap<(usize, usize, u64), Ptr>>> = Mutex::new(None);
    let mut cache = CACHE.lock();
    let map = cache.get_or_insert_with(HashMap::new);
    let key = (n, denom, theta.to_bits());
    if let Some(p) = map.get(&key) {
        return Ok(p.0 as *const f32);
    }
    let host: Vec<f32> = (0..n)
        .map(|j| (1.0 / theta.powf((2.0 * j as f64) / denom as f64)) as f32)
        .collect();
    let mut dev = std::ptr::null_mut();
    unsafe {
        let err = ffi::cudaMalloc(&mut dev, n * 4);
        if err != ffi::CUDA_SUCCESS {
            return Err(err);
        }
        let err = ffi::cudaMemcpy(
            dev,
            host.as_ptr() as *const c_void,
            n * 4,
            ffi::CUDA_MEMCPY_HOST_TO_DEVICE,
        );
        if err != ffi::CUDA_SUCCESS {
            ffi::cudaFree(dev);
            return Err(err);
        }
    }
    map.insert(key, Ptr(dev));
    Ok(dev as *const f32)
}

pub unsafe fn tusk_attn_qkv_prep(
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
) -> CudaError {
    if t <= 0 {
        return ffi::CUDA_SUCCESS;
    }
    if head_dim <= 0
        || head_dim > 256
        || (head_dim & 31) != 0
        || rotary_dim <= 0
        || rotary_dim > 128
    {
        return CUDA_ERROR_INVALID_VALUE;
    }
    let freq = match inv_freq((rotary_dim / 2) as usize, rotary_dim as usize, rope_theta) {
        Ok(p) => p,
        Err(e) => return e,
    };
    launch!(kernel!("attn_qkv_prep_kernel"), (t, num_q_heads + num_kv_heads), head_dim, 0, stream;
        qkv_raw, q_norm_w, k_norm_w, freq, pos_t, pos_h, pos_w, q_out, gate_out, k_out, v_out,
        t, num_q_heads, num_kv_heads, head_dim, rotary_dim, sec1, sec2, eps, kv_head_major)
}

pub unsafe fn tusk_vision_pos_embed_add(
    hidden_bf16: *mut c_void,
    pos_embed_bf16: *const c_void,
    indices: *const i32,
    weights: *const f32,
    n: c_int,
    h: c_int,
    stream: CudaStream,
) -> CudaError {
    if n <= 0 || h <= 0 {
        return ffi::CUDA_SUCCESS;
    }
    launch!(kernel!("vision_pos_embed_add_kernel"), n, 256, 0, stream;
        hidden_bf16, pos_embed_bf16, indices, weights, n, h)
}

pub unsafe fn tusk_vision_qkv_rope(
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
) -> CudaError {
    if n <= 0 {
        return ffi::CUDA_SUCCESS;
    }
    if head_dim <= 0 || head_dim > 128 || (head_dim & 3) != 0 {
        return CUDA_ERROR_INVALID_VALUE;
    }
    let freq = match inv_freq((head_dim / 4) as usize, (head_dim / 2) as usize, rope_theta) {
        Ok(p) => p,
        Err(e) => return e,
    };
    let threads = (head_dim + 31) & !31;
    launch!(kernel!("vision_qkv_rope_kernel"), (n, num_heads), threads, 0, stream;
        qkv_bf16, pos_hw, freq, q_out, k_out, v_out, n, num_heads, head_dim)
}
