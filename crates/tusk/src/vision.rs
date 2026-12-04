use crate::config::VisionConfig;
use crate::cuda::mlp::Gelu;
use crate::cuda::{self, CublasContext, CudaSlice, CudaViewMut, RowIndices, SeqLens, Stream, bf16};
use crate::media::VisionBatchMeta;
use crate::weights::VisionWeights;
use anyhow::{Context, Result, bail};

#[inline]
const fn align128(n: usize) -> usize {
    (n + 127) & !127
}

/// Pre-allocated metadata buffers for the ViT encoder (allocated once at startup when vision is
/// enabled; activations themselves reuse the LLM `work_arena` and `normed` buffers).
pub struct VisionScratch {
    pub max_patches: usize,
    pub max_segs: usize,
    pub d_cu: CudaSlice<i32>,
    pub d_pos_hw: CudaSlice<i32>,
    pub d_interp_idx: CudaSlice<i32>,
    pub d_interp_w: CudaSlice<f32>,
    pub d_scatter_pos: CudaSlice<i32>,
}

impl VisionScratch {
    pub fn alloc(
        stream: &Stream,
        max_patches: usize,
        max_segs: usize,
        max_llm_tokens: usize,
    ) -> Result<Self> {
        Ok(Self {
            max_patches,
            max_segs,
            d_cu: cuda::alloc::<i32>(stream, max_segs + 1)?,
            d_pos_hw: cuda::alloc::<i32>(stream, max_patches * 2)?,
            d_interp_idx: cuda::alloc::<i32>(stream, max_patches * 4)?,
            d_interp_w: cuda::alloc::<f32>(stream, max_patches * 4)?,
            d_scatter_pos: cuda::alloc::<i32>(stream, max_llm_tokens)?,
        })
    }

    pub fn estimate_bytes(max_patches: usize, max_segs: usize, max_llm_tokens: usize) -> usize {
        ((max_segs + 1) + max_patches * 2 + max_patches * 4 + max_llm_tokens) * size_of::<i32>()
            + max_patches * 4 * size_of::<f32>()
    }

    pub fn vram_bytes(&self) -> usize {
        self.d_cu.num_bytes()
            + self.d_pos_hw.num_bytes()
            + self.d_interp_idx.num_bytes()
            + self.d_interp_w.num_bytes()
            + self.d_scatter_pos.num_bytes()
    }
}

/// Peak `bf16` elements needed inside `work_arena` to run a chunk of `n` ViT patches.
pub fn vision_arena_bf16_elems(vcfg: &VisionConfig, n: usize) -> usize {
    let h = vcfg.hidden_size;
    let inter = vcfg.intermediate_size;
    let patch_dim = vcfg.patch_input_dim();
    let vis_h = align128(n * h);
    let pix = vis_h + align128(n * patch_dim);
    let attn = vis_h + align128(n * 3 * h) + 3 * align128(n * h);
    let mlp = vis_h + align128(n * h) + align128(n * inter);
    pix.max(attn).max(mlp)
}

/// Largest patch chunk `n` (multiple of `merge_unit`) that fits inside `arena_bf16_len`.
pub fn max_vision_chunk_patches(vcfg: &VisionConfig, arena_bf16_len: usize) -> usize {
    let merge_unit = vcfg.spatial_merge_size * vcfg.spatial_merge_size;
    let h = vcfg.hidden_size;
    let per_patch_upper = (7 * h)
        .max(2 * h + vcfg.intermediate_size)
        .max(h + vcfg.patch_input_dim());
    if per_patch_upper == 0 || arena_bf16_len < 640 {
        return 0;
    }
    let mut n = ((arena_bf16_len - 640) / per_patch_upper) / merge_unit * merge_unit;
    while n > 0 && vision_arena_bf16_elems(vcfg, n) > arena_bf16_len {
        n = n.saturating_sub(merge_unit);
    }
    n
}

/// Runs the frozen 27-block `Qwen3_5VisionModel` + 2x2 `PatchMerger` in BF16 with **zero**
/// runtime GPU allocations, reusing `work_arena` for block activations and writing the merged
/// visual embeddings `[total_llm_tokens, out_hidden_size]` directly into `merged_out`.
#[allow(clippy::too_many_arguments)]
pub fn encode_vision_batch(
    vcfg: &VisionConfig,
    vw: &VisionWeights,
    meta: &VisionBatchMeta,
    work_arena: &mut CudaSlice<bf16>,
    vsc: &mut VisionScratch,
    mut merged_out: CudaViewMut<'_, bf16>,
    cublas: &CublasContext,
    stream: &Stream,
) -> Result<()> {
    let total_n = meta.total_patches;
    let merge_unit = vcfg.spatial_merge_size * vcfg.spatial_merge_size; // 4
    let out_h = vcfg.out_hidden_size; // 4096

    if total_n == 0 || !total_n.is_multiple_of(merge_unit) {
        bail!("invalid vision patch count {total_n} (merge_unit={merge_unit})");
    }
    let total_merged = total_n / merge_unit;
    if merged_out.len() < total_merged * out_h {
        bail!(
            "vision merged_out too small: {} < {}",
            merged_out.len(),
            total_merged * out_h
        );
    }

    let max_chunk = max_vision_chunk_patches(vcfg, work_arena.len()).min(vsc.max_patches);
    if max_chunk < merge_unit {
        bail!("vision arena too small for even one merged patch");
    }

    // Segments in `meta.cu_seqlens` are independent (images / video frames), so pack as many
    // consecutive segments as fit in `max_chunk` patches and `vsc.max_segs`.
    let num_segs = meta.cu_seqlens.len().saturating_sub(1);
    let mut seg_lo = 0usize;
    let mut multi_chunk = false;
    while seg_lo < num_segs {
        let p_start = meta.cu_seqlens[seg_lo] as usize;
        let mut seg_hi = seg_lo;
        while seg_hi < num_segs {
            let next_p = meta.cu_seqlens[seg_hi + 1] as usize;
            let chunk_patches = next_p - p_start;
            let chunk_segs = seg_hi + 1 - seg_lo;
            if chunk_patches > max_chunk || chunk_segs > vsc.max_segs {
                if seg_hi == seg_lo {
                    bail!(
                        "single vision image/frame ({chunk_patches} patches) exceeds pre-allocated \
                         vision scratch ({max_chunk} patches); increase --max-branch-tokens"
                    );
                }
                break;
            }
            seg_hi += 1;
        }
        let p_end = meta.cu_seqlens[seg_hi] as usize;
        let merged_start = p_start / merge_unit;
        let merged_count = (p_end - p_start) / merge_unit;
        if multi_chunk {
            stream.synchronize()?;
        }
        encode_vision_chunk(
            vcfg,
            vw,
            meta,
            seg_lo..seg_hi,
            work_arena,
            vsc,
            merged_out.slice_mut(merged_start * out_h..(merged_start + merged_count) * out_h),
            cublas,
            stream,
        )?;
        seg_lo = seg_hi;
        multi_chunk = true;
    }

    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn encode_vision_chunk(
    vcfg: &VisionConfig,
    vw: &VisionWeights,
    meta: &VisionBatchMeta,
    segs: std::ops::Range<usize>,
    work_arena: &mut CudaSlice<bf16>,
    vsc: &mut VisionScratch,
    mut merged_out: CudaViewMut<'_, bf16>,
    cublas: &CublasContext,
    stream: &Stream,
) -> Result<()> {
    let p_start = meta.cu_seqlens[segs.start] as usize;
    let p_end = meta.cu_seqlens[segs.end] as usize;
    let n = p_end - p_start;
    let h = vcfg.hidden_size; // 1152
    let inter = vcfg.intermediate_size; // 4304
    let num_heads = vcfg.num_heads; // 16
    let head_dim = vcfg.head_dim(); // 72
    let patch_dim = vcfg.patch_input_dim(); // 1536
    let merge_unit = vcfg.spatial_merge_size * vcfg.spatial_merge_size; // 4
    let merger_in = vcfg.merger_in_dim(); // 4608
    let out_h = vcfg.out_hidden_size; // 4096
    let num_merged = n / merge_unit;

    // Non-overlapping bf16 regions inside `work_arena`:
    //   [0..o1]   vis_hidden  [n, h]
    //   [o1..o2]  qkv_buf     [n, 3*h]  (also pix_bf16 [n, patch_dim] in step 1,
    //                                    attn_out / norm2 / proj_out [n, h] later)
    //   [o2..o3]  q_buf       [n, h]    (also norm1 / attn proj_out)
    //   [o3..o4]  k_buf       [n, h]
    //   [o4..o5]  v_buf       [n, h]
    //   [o_mlp..] mlp_mid     [n, inter] (starts at o1 + align128(n*h), used in MLP & PatchMerger)
    let o1 = align128(n * h);
    let o2 = o1 + align128(n * 3 * h);
    let o3 = o2 + align128(n * h);
    let o4 = o3 + align128(n * h);
    let o_mlp = o1 + align128(n * h);

    // Stage metadata & bf16 pixels into pre-allocated device buffers (stream-ordered, 0 allocs).
    let cu_local: Vec<i32> = meta.cu_seqlens[segs.start..=segs.end]
        .iter()
        .map(|&v| v - p_start as i32)
        .collect();
    let d_cu = SeqLens::write_into(stream, &mut vsc.d_cu, &cu_local)?;
    cuda::write(
        stream,
        &meta.vision_pos_ids[p_start * 2..p_end * 2],
        vsc.d_pos_hw.as_view_mut(),
    )?;
    let d_interp_idx = RowIndices::write_into(
        stream,
        &mut vsc.d_interp_idx,
        &meta.interp_indices[p_start * 4..p_end * 4],
        vw.pos_embed.len() / h,
    )?;
    cuda::write(
        stream,
        &meta.interp_weights[p_start * 4..p_end * 4],
        vsc.d_interp_w.as_view_mut(),
    )?;

    // Convert f32 pixels to bf16 on CPU (exact IEEE RNE, halves PCIe copy) into `work_arena[o1..]`.
    let pix_bf16: Vec<bf16> = meta.pixel_values[p_start * patch_dim..p_end * patch_dim]
        .iter()
        .map(|&v| bf16::from_f32(v))
        .collect();
    cuda::write(
        stream,
        &pix_bf16,
        work_arena.slice_mut(o1..o1 + n * patch_dim),
    )?;

    // 1. Patch embedding (Conv3d as a GEMM) + bias -> vis_hidden [0..n*h]
    {
        let (mut hidden, rest) = work_arena.split_at_mut(o1);
        cublas
            .gemm_bf16(
                rest.as_view().slice(..n * patch_dim),
                vw.patch_embed_w.as_view(),
                hidden.slice_mut(..n * h),
                n,
                h,
                patch_dim,
                stream,
            )
            .with_context(|| {
                format!("cuBLAS BF16 GEMM in vision.patch_embed (M={n}, N={h}, K={patch_dim})")
            })?;
    }
    cuda::norm::add_bias(
        work_arena.slice_mut(..n * h),
        vw.patch_embed_b.as_view(),
        n,
        h,
        stream,
    )
    .context("vision.patch_embed.bias")?;

    // 2. Bilinear-interpolated learned position embedding
    cuda::rope::vision_pos_embed_add(
        work_arena.slice_mut(..n * h),
        vw.pos_embed.as_view(),
        &d_interp_idx,
        vsc.d_interp_w.slice(..n * 4),
        n,
        h,
        stream,
    )
    .context("vision.pos_embed_add")?;

    let eps = 1e-6f32;

    // 3. 27 bidirectional ViT blocks
    for blk in &vw.blocks {
        // norm1: hidden [0] -> q_buf [o2]
        {
            let (hidden, mut tail) = work_arena.split_at_mut(o2);
            cuda::norm::layernorm(
                hidden.as_view().slice(..n * h),
                blk.norm1_w.as_view(),
                blk.norm1_b.as_view(),
                tail.slice_mut(..n * h),
                n,
                h,
                eps,
                stream,
            )
            .context("vision.norm1")?;
        }
        // qkv GEMM: q_buf [o2] -> qkv_buf [o1]
        {
            let (_, mut tail) = work_arena.split_at_mut(o1);
            let (mut qkv, rest) = tail.split_at_mut(o2 - o1);
            cublas
                .gemm_bf16(
                    rest.as_view().slice(..n * h),
                    blk.qkv_w.as_view(),
                    qkv.slice_mut(..n * 3 * h),
                    n,
                    3 * h,
                    h,
                    stream,
                )
                .with_context(|| {
                    format!(
                        "cuBLAS BF16 GEMM in vision.attn.qkv (M={n}, N={}, K={h})",
                        3 * h
                    )
                })?;
        }
        cuda::norm::add_bias(
            work_arena.slice_mut(o1..o1 + n * 3 * h),
            blk.qkv_b.as_view(),
            n,
            3 * h,
            stream,
        )
        .context("vision.attn.qkv.bias")?;
        // 2D axial RoPE: qkv_buf [o1] -> q [o2], k [o3], v [o4]
        {
            let (_, mut tail) = work_arena.split_at_mut(o1);
            let (qkv, mut rest) = tail.split_at_mut(o2 - o1);
            let (mut q, mut rest) = rest.split_at_mut(o3 - o2);
            let (mut k, mut v) = rest.split_at_mut(o4 - o3);
            cuda::rope::vision_qkv_rope(
                qkv.as_view().slice(..n * 3 * h),
                vsc.d_pos_hw.slice(..n * 2),
                q.slice_mut(..n * h),
                k.slice_mut(..n * h),
                v.slice_mut(..n * h),
                n,
                num_heads,
                head_dim,
                vcfg.rope_parameters.rope_theta,
                stream,
            )
            .context("vision.rope")?;
        }
        // varlen bidirectional attention: q [o2], k [o3], v [o4] -> attn_out [o1]
        {
            let (_, mut tail) = work_arena.split_at_mut(o1);
            let (mut attn_out, rest) = tail.split_at_mut(o2 - o1);
            let r = rest.into_view();
            cuda::attention::vision_attn_varlen(
                r.slice(..n * h),
                r.slice(o3 - o2..o3 - o2 + n * h),
                r.slice(o4 - o2..o4 - o2 + n * h),
                &d_cu,
                attn_out.slice_mut(..n * h),
                num_heads,
                head_dim,
                stream,
            )
            .context("vision.attn")?;
        }
        // proj GEMM: attn_out [o1] -> proj_out [o2]
        {
            let (_, mut tail) = work_arena.split_at_mut(o1);
            let (attn_out, mut proj_out) = tail.split_at_mut(o2 - o1);
            cublas
                .gemm_bf16(
                    attn_out.as_view().slice(..n * h),
                    blk.proj_w.as_view(),
                    proj_out.slice_mut(..n * h),
                    n,
                    h,
                    h,
                    stream,
                )
                .with_context(|| {
                    format!("cuBLAS BF16 GEMM in vision.attn.proj (M={n}, N={h}, K={h})")
                })?;
        }
        cuda::norm::add_bias(
            work_arena.slice_mut(o2..o2 + n * h),
            blk.proj_b.as_view(),
            n,
            h,
            stream,
        )
        .context("vision.attn.proj.bias")?;
        {
            let (mut hidden, tail) = work_arena.split_at_mut(o2);
            cuda::norm::add_inplace(
                hidden.slice_mut(..n * h),
                tail.as_view().slice(..n * h),
                n * h,
                stream,
            )
            .context("vision.attn.residual")?;
        }

        // norm2: hidden [0] -> norm_buf [o1]
        {
            let (hidden, mut norm_buf) = work_arena.split_at_mut(o1);
            cuda::norm::layernorm(
                hidden.as_view().slice(..n * h),
                blk.norm2_w.as_view(),
                blk.norm2_b.as_view(),
                norm_buf.slice_mut(..n * h),
                n,
                h,
                eps,
                stream,
            )
            .context("vision.norm2")?;
        }
        // fc1 GEMM: norm_buf [o1] -> mlp_mid [o_mlp]
        {
            let (_, mut tail) = work_arena.split_at_mut(o1);
            let (norm_buf, mut mlp_mid) = tail.split_at_mut(o_mlp - o1);
            cublas
                .gemm_bf16(
                    norm_buf.as_view().slice(..n * h),
                    blk.fc1_w.as_view(),
                    mlp_mid.slice_mut(..n * inter),
                    n,
                    inter,
                    h,
                    stream,
                )
                .with_context(|| {
                    format!("cuBLAS BF16 GEMM in vision.mlp.fc1 (M={n}, N={inter}, K={h})")
                })?;
        }
        cuda::mlp::gelu_bias(
            Gelu::Tanh,
            work_arena.slice_mut(o_mlp..o_mlp + n * inter),
            blk.fc1_b.as_view(),
            n,
            inter,
            stream,
        )
        .context("vision.mlp.gelu_tanh")?;
        // fc2 GEMM: mlp_mid [o_mlp] -> proj_out [o1]
        {
            let (_, mut tail) = work_arena.split_at_mut(o1);
            let (mut proj_out, mlp_mid) = tail.split_at_mut(o_mlp - o1);
            cublas
                .gemm_bf16(
                    mlp_mid.as_view().slice(..n * inter),
                    blk.fc2_w.as_view(),
                    proj_out.slice_mut(..n * h),
                    n,
                    h,
                    inter,
                    stream,
                )
                .with_context(|| {
                    format!("cuBLAS BF16 GEMM in vision.mlp.fc2 (M={n}, N={h}, K={inter})")
                })?;
        }
        cuda::norm::add_bias(
            work_arena.slice_mut(o1..o1 + n * h),
            blk.fc2_b.as_view(),
            n,
            h,
            stream,
        )
        .context("vision.mlp.fc2.bias")?;
        {
            let (mut hidden, tail) = work_arena.split_at_mut(o1);
            cuda::norm::add_inplace(
                hidden.slice_mut(..n * h),
                tail.as_view().slice(..n * h),
                n * h,
                stream,
            )
            .context("vision.mlp.residual")?;
        }
    }

    // 4. PatchMerger (use_postshuffle_norm=False):
    //    LayerNorm(1152) on each patch [0] -> [o1] -> view as [num_merged, 4608]
    //    -> fc1 [o_mlp] + bias + exact GELU -> fc2 -> merged_out (in scratch.normed) + bias
    {
        let (hidden, mut norm_buf) = work_arena.split_at_mut(o1);
        cuda::norm::layernorm(
            hidden.as_view().slice(..n * h),
            vw.merger_norm_w.as_view(),
            vw.merger_norm_b.as_view(),
            norm_buf.slice_mut(..n * h),
            n,
            h,
            eps,
            stream,
        )
        .context("vision.merger.norm")?;
    }
    {
        let (_, mut tail) = work_arena.split_at_mut(o1);
        let (norm_buf, mut merger_mid) = tail.split_at_mut(o_mlp - o1);
        cublas
            .gemm_bf16(
                norm_buf.as_view().slice(..num_merged * merger_in),
                vw.merger_fc1_w.as_view(),
                merger_mid.slice_mut(..num_merged * merger_in),
                num_merged,
                merger_in,
                merger_in,
                stream,
            )
            .with_context(|| {
                format!("cuBLAS BF16 GEMM in vision.merger.fc1 (M={num_merged}, N={merger_in}, K={merger_in})")
            })?;
    }
    cuda::mlp::gelu_bias(
        Gelu::Exact,
        work_arena.slice_mut(o_mlp..o_mlp + num_merged * merger_in),
        vw.merger_fc1_b.as_view(),
        num_merged,
        merger_in,
        stream,
    )
    .context("vision.merger.gelu")?;
    cublas
        .gemm_bf16(
            work_arena.slice(o_mlp..o_mlp + num_merged * merger_in),
            vw.merger_fc2_w.as_view(),
            merged_out.slice_mut(..num_merged * out_h),
            num_merged,
            out_h,
            merger_in,
            stream,
        )
        .with_context(|| {
            format!(
                "cuBLAS BF16 GEMM in vision.merger.fc2 (M={num_merged}, N={out_h}, K={merger_in})"
            )
        })?;
    cuda::norm::add_bias(
        merged_out.slice_mut(..num_merged * out_h),
        vw.merger_fc2_b.as_view(),
        num_merged,
        out_h,
        stream,
    )
    .context("vision.merger.fc2.bias")?;

    Ok(())
}
