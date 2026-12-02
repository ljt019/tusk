use crate::config::VisionConfig;
use crate::cuda::{CublasContext, CudaStream, DeviceBuffer, cuda_check, ffi};
use crate::media::VisionBatchMeta;
use crate::weights::VisionWeights;
use anyhow::{Result, bail};

/// Runs the frozen 27-block `Qwen3_5VisionModel` + 2x2 `PatchMerger` in BF16.
/// Returns a GPU buffer of merged visual embeddings `[total_llm_tokens, out_hidden_size]` (BF16).
pub fn encode_vision_batch(
    vcfg: &VisionConfig,
    vw: &VisionWeights,
    meta: &VisionBatchMeta,
    cublas: &CublasContext,
    stream: &CudaStream,
) -> Result<DeviceBuffer> {
    let n = meta.total_patches;
    let h = vcfg.hidden_size; // 1152
    let inter = vcfg.intermediate_size; // 4304
    let num_heads = vcfg.num_heads; // 16
    let head_dim = vcfg.head_dim(); // 72
    let patch_dim = vcfg.patch_input_dim(); // 1536
    let merge_unit = vcfg.spatial_merge_size * vcfg.spatial_merge_size; // 4
    let merger_in = vcfg.merger_in_dim(); // 4608
    let out_h = vcfg.out_hidden_size; // 4096
    let num_merged = n / merge_unit;

    if n == 0 || n % merge_unit != 0 {
        bail!("invalid vision patch count {n} (merge_unit={merge_unit})");
    }

    // Upload pixel values (fp32 -> bf16 on GPU) and geometry arrays
    let d_pix_f32 = DeviceBuffer::from_slice(&meta.pixel_values)?;
    let d_pix_bf16 = DeviceBuffer::alloc(n * patch_dim * 2)?;
    unsafe {
        cuda_check(
            ffi::tusk_f32_to_bf16(
                d_pix_f32.as_ptr() as *const f32,
                d_pix_bf16.as_mut_ptr(),
                (n * patch_dim) as i64,
                stream.raw(),
            ),
            "vision pixel f32->bf16",
        )?;
    }

    let d_cu = DeviceBuffer::from_slice(&meta.cu_seqlens)?;
    let d_pos_hw = DeviceBuffer::from_slice(&meta.vision_pos_ids)?;
    let d_interp_idx = DeviceBuffer::from_slice(&meta.interp_indices)?;
    let d_interp_w = DeviceBuffer::from_slice(&meta.interp_weights)?;

    let mut hidden = DeviceBuffer::alloc(n * h * 2)?;
    let norm_buf = DeviceBuffer::alloc(n * h * 2)?;
    let qkv_buf = DeviceBuffer::alloc(n * 3 * h * 2)?;
    let q_buf = DeviceBuffer::alloc(n * h * 2)?;
    let k_buf = DeviceBuffer::alloc(n * h * 2)?;
    let v_buf = DeviceBuffer::alloc(n * h * 2)?;
    let attn_out = DeviceBuffer::alloc(n * h * 2)?;
    let proj_out = DeviceBuffer::alloc(n * h * 2)?;
    let mlp_mid = DeviceBuffer::alloc(n * inter * 2)?;

    // 1. Patch embedding: [N, 1536] @ [1152, 1536]^T + bias
    gemm_bf16_checked(
        cublas,
        &d_pix_bf16,
        &vw.patch_embed_w,
        &mut hidden,
        n,
        h,
        patch_dim,
        stream,
        "vision.patch_embed",
    )?;
    unsafe {
        cuda_check(
            ffi::tusk_add_bias_bf16(
                hidden.as_mut_ptr(),
                vw.patch_embed_b.as_ptr(),
                n as i32,
                h as i32,
                stream.raw(),
            ),
            "vision.patch_embed.bias",
        )?;
        // 2. Add bilinearly interpolated 48x48 pos_embed
        cuda_check(
            ffi::tusk_vision_pos_embed_add(
                hidden.as_mut_ptr(),
                vw.pos_embed.as_ptr(),
                d_interp_idx.as_ptr() as *const i32,
                d_interp_w.as_ptr() as *const f32,
                n as i32,
                h as i32,
                stream.raw(),
            ),
            "vision.pos_embed_add",
        )?;
    }

    let num_segs = meta.cu_seqlens.len() - 1;
    let eps = 1e-6f32;

    // 3. 27 bidirectional ViT blocks
    for blk in &vw.blocks {
        // norm1 -> qkv + bias -> 2D axial RoPE -> varlen bidirectional attn -> proj + bias -> residual add
        unsafe {
            cuda_check(
                ffi::tusk_layernorm_bf16(
                    hidden.as_ptr(),
                    blk.norm1_w.as_ptr(),
                    blk.norm1_b.as_ptr(),
                    norm_buf.as_mut_ptr(),
                    n as i32,
                    h as i32,
                    eps,
                    stream.raw(),
                ),
                "vision.norm1",
            )?;
        }
        gemm_bf16_checked(
            cublas,
            &norm_buf,
            &blk.qkv_w,
            &qkv_buf,
            n,
            3 * h,
            h,
            stream,
            "vision.attn.qkv",
        )?;
        unsafe {
            cuda_check(
                ffi::tusk_add_bias_bf16(
                    qkv_buf.as_mut_ptr(),
                    blk.qkv_b.as_ptr(),
                    n as i32,
                    (3 * h) as i32,
                    stream.raw(),
                ),
                "vision.attn.qkv.bias",
            )?;
            cuda_check(
                ffi::tusk_vision_qkv_rope(
                    qkv_buf.as_ptr(),
                    d_pos_hw.as_ptr() as *const i32,
                    q_buf.as_mut_ptr(),
                    k_buf.as_mut_ptr(),
                    v_buf.as_mut_ptr(),
                    n as i32,
                    num_heads as i32,
                    head_dim as i32,
                    vcfg.rope_parameters.rope_theta,
                    stream.raw(),
                ),
                "vision.qkv_rope",
            )?;
            cuda_check(
                ffi::tusk_vision_attn_varlen_d72(
                    q_buf.as_ptr(),
                    k_buf.as_ptr(),
                    v_buf.as_ptr(),
                    d_cu.as_ptr() as *const i32,
                    attn_out.as_mut_ptr(),
                    num_segs as i32,
                    meta.max_seqlen as i32,
                    num_heads as i32,
                    stream.raw(),
                ),
                "vision.attn",
            )?;
        }
        gemm_bf16_checked(
            cublas,
            &attn_out,
            &blk.proj_w,
            &proj_out,
            n,
            h,
            h,
            stream,
            "vision.attn.proj",
        )?;
        unsafe {
            cuda_check(
                ffi::tusk_add_bias_bf16(
                    proj_out.as_mut_ptr(),
                    blk.proj_b.as_ptr(),
                    n as i32,
                    h as i32,
                    stream.raw(),
                ),
                "vision.attn.proj.bias",
            )?;
            cuda_check(
                ffi::tusk_add_inplace_bf16(
                    hidden.as_mut_ptr(),
                    proj_out.as_ptr(),
                    (n * h) as i64,
                    stream.raw(),
                ),
                "vision.attn.residual",
            )?;

            // norm2 -> fc1 + bias + gelu_tanh -> fc2 + bias -> residual add
            cuda_check(
                ffi::tusk_layernorm_bf16(
                    hidden.as_ptr(),
                    blk.norm2_w.as_ptr(),
                    blk.norm2_b.as_ptr(),
                    norm_buf.as_mut_ptr(),
                    n as i32,
                    h as i32,
                    eps,
                    stream.raw(),
                ),
                "vision.norm2",
            )?;
        }
        gemm_bf16_checked(
            cublas,
            &norm_buf,
            &blk.fc1_w,
            &mlp_mid,
            n,
            inter,
            h,
            stream,
            "vision.mlp.fc1",
        )?;
        unsafe {
            cuda_check(
                ffi::tusk_gelu_tanh_bias_bf16(
                    mlp_mid.as_mut_ptr(),
                    blk.fc1_b.as_ptr(),
                    n as i32,
                    inter as i32,
                    stream.raw(),
                ),
                "vision.mlp.gelu_tanh",
            )?;
        }
        gemm_bf16_checked(
            cublas,
            &mlp_mid,
            &blk.fc2_w,
            &proj_out,
            n,
            h,
            inter,
            stream,
            "vision.mlp.fc2",
        )?;
        unsafe {
            cuda_check(
                ffi::tusk_add_bias_bf16(
                    proj_out.as_mut_ptr(),
                    blk.fc2_b.as_ptr(),
                    n as i32,
                    h as i32,
                    stream.raw(),
                ),
                "vision.mlp.fc2.bias",
            )?;
            cuda_check(
                ffi::tusk_add_inplace_bf16(
                    hidden.as_mut_ptr(),
                    proj_out.as_ptr(),
                    (n * h) as i64,
                    stream.raw(),
                ),
                "vision.mlp.residual",
            )?;
        }
    }

    // 4. PatchMerger (use_postshuffle_norm=False):
    //    LayerNorm(1152) on each patch -> view as [num_merged, 4608] -> fc1 + bias + exact GELU -> fc2 + bias
    unsafe {
        cuda_check(
            ffi::tusk_layernorm_bf16(
                hidden.as_ptr(),
                vw.merger_norm_w.as_ptr(),
                vw.merger_norm_b.as_ptr(),
                norm_buf.as_mut_ptr(),
                n as i32,
                h as i32,
                eps,
                stream.raw(),
            ),
            "vision.merger.norm",
        )?;
    }

    let merger_mid = DeviceBuffer::alloc(num_merged * merger_in * 2)?;
    let merged_out = DeviceBuffer::alloc(num_merged * out_h * 2)?;

    gemm_bf16_checked(
        cublas,
        &norm_buf, // contiguous [N, 1152] == [num_merged, 4608] because patches are already in 2x2 merge-block order!
        &vw.merger_fc1_w,
        &merger_mid,
        num_merged,
        merger_in,
        merger_in,
        stream,
        "vision.merger.fc1",
    )?;
    unsafe {
        cuda_check(
            ffi::tusk_gelu_exact_bias_bf16(
                merger_mid.as_mut_ptr(),
                vw.merger_fc1_b.as_ptr(),
                num_merged as i32,
                merger_in as i32,
                stream.raw(),
            ),
            "vision.merger.gelu",
        )?;
    }
    gemm_bf16_checked(
        cublas,
        &merger_mid,
        &vw.merger_fc2_w,
        &merged_out,
        num_merged,
        out_h,
        merger_in,
        stream,
        "vision.merger.fc2",
    )?;
    unsafe {
        cuda_check(
            ffi::tusk_add_bias_bf16(
                merged_out.as_mut_ptr(),
                vw.merger_fc2_b.as_ptr(),
                num_merged as i32,
                out_h as i32,
                stream.raw(),
            ),
            "vision.merger.fc2.bias",
        )?;
    }

    // Synchronize stream before dropping temporary vision buffers so no async kernel reads freed memory
    stream.synchronize()?;
    Ok(merged_out)
}

#[allow(clippy::too_many_arguments)]
fn gemm_bf16_checked(
    cublas: &CublasContext,
    x: &DeviceBuffer,
    w: &DeviceBuffer,
    y: &DeviceBuffer,
    m: usize,
    n: usize,
    k: usize,
    stream: &CudaStream,
    label: &str,
) -> Result<()> {
    let rc = unsafe {
        ffi::tusk_gemm_bf16(
            cublas.raw(),
            x.as_ptr(),
            w.as_ptr(),
            y.as_mut_ptr(),
            m as i32,
            n as i32,
            k as i32,
            stream.raw(),
        )
    };
    if rc != 0 {
        bail!("cuBLAS BF16 GEMM failed in {label} (rc={rc}, M={m}, N={n}, K={k})");
    }
    Ok(())
}
