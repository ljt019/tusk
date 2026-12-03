use crate::config::VisionConfig;
use crate::cuda::mlp::Gelu;
use crate::cuda::{self, AsDev, AsDevMut, CublasContext, CudaSlice, Stream, bf16};
use crate::media::VisionBatchMeta;
use crate::weights::VisionWeights;
use anyhow::{Context, Result, bail};

/// Runs the frozen 27-block `Qwen3_5VisionModel` + 2x2 `PatchMerger` in BF16.
/// Returns a GPU buffer of merged visual embeddings `[total_llm_tokens, out_hidden_size]` (BF16).
pub fn encode_vision_batch(
    vcfg: &VisionConfig,
    vw: &VisionWeights,
    meta: &VisionBatchMeta,
    cublas: &CublasContext,
    stream: &Stream,
) -> Result<CudaSlice<bf16>> {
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

    if n == 0 || !n.is_multiple_of(merge_unit) {
        bail!("invalid vision patch count {n} (merge_unit={merge_unit})");
    }

    // Upload pixel values (fp32 -> bf16 on GPU) and geometry arrays
    let d_pix_f32 = cuda::upload(stream, &meta.pixel_values)?;
    let mut d_pix_bf16 = cuda::alloc::<bf16>(stream, n * patch_dim)?;
    cuda::mlp::f32_to_bf16(d_pix_f32.dev(), d_pix_bf16.dev_mut(), n * patch_dim, stream)
        .context("vision.pixels_to_bf16")?;
    let d_cu = cuda::upload(stream, &meta.cu_seqlens)?;
    let d_pos_hw = cuda::upload(stream, &meta.vision_pos_ids)?;
    let d_interp_idx = cuda::upload(stream, &meta.interp_indices)?;
    let d_interp_w = cuda::upload(stream, &meta.interp_weights)?;

    let mut hidden = cuda::alloc::<bf16>(stream, n * h)?;
    let mut norm_buf = cuda::alloc::<bf16>(stream, n * h)?;
    let mut qkv_buf = cuda::alloc::<bf16>(stream, n * 3 * h)?;
    let mut q_buf = cuda::alloc::<bf16>(stream, n * h)?;
    let mut k_buf = cuda::alloc::<bf16>(stream, n * h)?;
    let mut v_buf = cuda::alloc::<bf16>(stream, n * h)?;
    let mut attn_out = cuda::alloc::<bf16>(stream, n * h)?;
    let mut proj_out = cuda::alloc::<bf16>(stream, n * h)?;
    let mut mlp_mid = cuda::alloc::<bf16>(stream, n * inter)?;

    let gemm = |x: &CudaSlice<bf16>,
                w: &CudaSlice<bf16>,
                y: &mut CudaSlice<bf16>,
                (m, n, k): (usize, usize, usize),
                label: &str| {
        cublas
            .gemm_bf16(x.dev(), w.dev(), y.dev_mut(), m, n, k, stream)
            .with_context(|| format!("cuBLAS BF16 GEMM in {label} (M={m}, N={n}, K={k})"))
    };

    // 1. Patch embedding (Conv3d as a GEMM) + bias
    gemm(
        &d_pix_bf16,
        &vw.patch_embed_w,
        &mut hidden,
        (n, h, patch_dim),
        "vision.patch_embed",
    )?;
    cuda::norm::add_bias(hidden.dev_mut(), vw.patch_embed_b.dev(), n, h, stream)
        .context("vision.patch_embed.bias")?;

    // 2. Bilinear-interpolated learned position embedding
    // SAFETY: `interp_indices` are rows of the [num_grid^2, h] position-embedding table.
    unsafe {
        cuda::rope::vision_pos_embed_add(
            hidden.dev_mut(),
            vw.pos_embed.dev(),
            d_interp_idx.dev(),
            d_interp_w.dev(),
            n,
            h,
            stream,
        )
    }
    .context("vision.pos_embed_add")?;

    let num_segs = meta.cu_seqlens.len() - 1;
    let eps = 1e-6f32;

    // 3. 27 bidirectional ViT blocks
    for blk in &vw.blocks {
        // norm1 -> qkv + bias -> 2D axial RoPE -> varlen bidirectional attn -> proj + bias -> residual add
        cuda::norm::layernorm(
            hidden.dev(),
            blk.norm1_w.dev(),
            blk.norm1_b.dev(),
            norm_buf.dev_mut(),
            n,
            h,
            eps,
            stream,
        )
        .context("vision.norm1")?;
        gemm(
            &norm_buf,
            &blk.qkv_w,
            &mut qkv_buf,
            (n, 3 * h, h),
            "vision.attn.qkv",
        )?;
        cuda::norm::add_bias(qkv_buf.dev_mut(), blk.qkv_b.dev(), n, 3 * h, stream)
            .context("vision.attn.qkv.bias")?;
        cuda::rope::vision_qkv_rope(
            qkv_buf.dev(),
            d_pos_hw.dev(),
            q_buf.dev_mut(),
            k_buf.dev_mut(),
            v_buf.dev_mut(),
            n,
            num_heads,
            head_dim,
            vcfg.rope_parameters.rope_theta,
            stream,
        )
        .context("vision.rope")?;
        // SAFETY: `cu_seqlens` partitions the n patches into segments of at most max_seqlen.
        unsafe {
            cuda::attention::vision_attn_varlen_d72(
                q_buf.dev(),
                k_buf.dev(),
                v_buf.dev(),
                d_cu.dev(),
                attn_out.dev_mut(),
                num_segs,
                meta.max_seqlen,
                num_heads,
                stream,
            )
        }
        .context("vision.attn")?;
        gemm(
            &attn_out,
            &blk.proj_w,
            &mut proj_out,
            (n, h, h),
            "vision.attn.proj",
        )?;
        cuda::norm::add_bias(proj_out.dev_mut(), blk.proj_b.dev(), n, h, stream)
            .context("vision.attn.proj.bias")?;
        cuda::norm::add_inplace(hidden.dev_mut(), proj_out.dev(), n * h, stream)
            .context("vision.attn.residual")?;

        // norm2 -> fc1 + bias + GELU(tanh) -> fc2 + bias -> residual add
        cuda::norm::layernorm(
            hidden.dev(),
            blk.norm2_w.dev(),
            blk.norm2_b.dev(),
            norm_buf.dev_mut(),
            n,
            h,
            eps,
            stream,
        )
        .context("vision.norm2")?;
        gemm(
            &norm_buf,
            &blk.fc1_w,
            &mut mlp_mid,
            (n, inter, h),
            "vision.mlp.fc1",
        )?;
        cuda::mlp::gelu_bias(
            Gelu::Tanh,
            mlp_mid.dev_mut(),
            blk.fc1_b.dev(),
            n,
            inter,
            stream,
        )
        .context("vision.mlp.gelu_tanh")?;
        gemm(
            &mlp_mid,
            &blk.fc2_w,
            &mut proj_out,
            (n, h, inter),
            "vision.mlp.fc2",
        )?;
        cuda::norm::add_bias(proj_out.dev_mut(), blk.fc2_b.dev(), n, h, stream)
            .context("vision.mlp.fc2.bias")?;
        cuda::norm::add_inplace(hidden.dev_mut(), proj_out.dev(), n * h, stream)
            .context("vision.mlp.residual")?;
    }

    // 4. PatchMerger (use_postshuffle_norm=False):
    //    LayerNorm(1152) on each patch -> view as [num_merged, 4608] -> fc1 + bias + exact GELU -> fc2 + bias
    cuda::norm::layernorm(
        hidden.dev(),
        vw.merger_norm_w.dev(),
        vw.merger_norm_b.dev(),
        norm_buf.dev_mut(),
        n,
        h,
        eps,
        stream,
    )
    .context("vision.merger.norm")?;

    let mut merger_mid = cuda::alloc::<bf16>(stream, num_merged * merger_in)?;
    let mut merged_out = cuda::alloc::<bf16>(stream, num_merged * out_h)?;

    // [N, 1152] is contiguous [num_merged, 4608]: patches are already in 2x2 merge-block order.
    gemm(
        &norm_buf,
        &vw.merger_fc1_w,
        &mut merger_mid,
        (num_merged, merger_in, merger_in),
        "vision.merger.fc1",
    )?;
    cuda::mlp::gelu_bias(
        Gelu::Exact,
        merger_mid.dev_mut(),
        vw.merger_fc1_b.dev(),
        num_merged,
        merger_in,
        stream,
    )
    .context("vision.merger.gelu")?;
    gemm(
        &merger_mid,
        &vw.merger_fc2_w,
        &mut merged_out,
        (num_merged, out_h, merger_in),
        "vision.merger.fc2",
    )?;
    cuda::norm::add_bias(
        merged_out.dev_mut(),
        vw.merger_fc2_b.dev(),
        num_merged,
        out_h,
        stream,
    )
    .context("vision.merger.fc2.bias")?;

    // Temporaries are freed in stream order, after the kernels that read them.
    Ok(merged_out)
}
