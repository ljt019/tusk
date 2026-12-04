use crate::cache::{CacheStats, PrefixLayout, PrefixPool, PrefixState};
use crate::config::{FullAttentionMode, ModelConfig};
use crate::cuda::{
    self, CublasContext, CudaSlice, CudaView, CudaViewMut, GpuInfo, PrefixLens, PtrPacker,
    RowIndices, SealGuard, SeqLens, Stream, TokToBranch, bf16, init_device,
};
use crate::media::{
    MediaPolicy, PreprocessedImage, VisionBatchMeta, build_vision_batch_meta,
    compute_prefix_mrope_positions, load_image_bytes, load_video_frames, preprocess_image_bytes,
    preprocess_video,
};
use crate::prompt::{
    ElephantTokenizer, NONE_DESCRIPTION, NONE_OPTION, PROMPT_VERSION, RenderedQuestion,
    render_question,
};
use crate::schema::{
    MediaItem, Question, SystemOneRequest, SystemOneResponse, Usage, make_choice, make_noul,
    make_score, softmax,
};
use crate::vision::{VisionScratch, encode_vision_batch, max_vision_chunk_patches};
use crate::weights::{
    EmbedStorage, LinearData, LinearWeight, LoadOptions, ModelWeights, QuantMode, TokenMixerWeights,
};
use anyhow::{Context, Result, bail};
use indexmap::IndexMap;
use serde_json::{Value, json};
use sha2::{Digest, Sha256};
use std::path::PathBuf;
use std::sync::Arc;
use std::time::Instant;
use tracing::{info, warn};

/// Upper bound on branches packed into one suffix micro-batch (keeps pre-allocated readout/pointer
/// metadata bounded to ~9 MiB regardless of how many tiny branches arrive together).
pub const MAX_MICROBATCH_BRANCHES: usize = 512;

/// Outcome of [`ElephantEngine::prefill_cold_prefixes`].
pub enum PrefillBatchOutcome {
    /// All requested prefixes were prefilled and committed to the prefix slab.
    Ready(Vec<Arc<PrefixState>>),
    /// The prefix slab could not simultaneously reserve spans for all prefixes while the caller's
    /// active group holds pins (no reservations remain held).
    NeedSpace,
}

#[derive(Debug, Clone)]
pub struct EngineConfig {
    pub model_spec: String,
    pub device_id: i32,
    pub quant: QuantMode,
    pub cpu_embed_override: Option<bool>,
    pub load_vision: bool,
    pub gpu_memory_utilization: f64,
    pub max_branch_tokens: usize,
    pub max_batch_suffix_tokens: usize,
    pub max_request_tokens: usize,
    pub prefix_cache_mb: Option<usize>,
    pub media_root: Option<PathBuf>,
    pub allow_local_paths: bool,
    pub allow_remote_media: bool,
    pub max_image_bytes: usize,
    /// Calibration file overriding the model directory's `calibration.json`.
    pub calibration_path: Option<PathBuf>,
    pub fork_mode: ForkMode,
}

/// How a request's question branches run after the shared prefix (qev's `--fork-mode`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ForkMode {
    /// Measure `Batched` against `Sequential` at startup and use `Batched` if they agree.
    Auto,
    /// All branches packed into ragged suffix batches.
    Batched,
    /// One forward per branch.
    Sequential,
}

/// Max |Δlogit| between batched and sequential branches that `ForkMode::Auto` accepts (qev's default).
const FORK_TOLERANCE: f64 = 5e-2;

#[allow(dead_code)]
#[derive(Debug, Clone)]
pub struct EngineInfo {
    pub model_path: String,
    pub model_type: String,
    pub sm_code: i32,
    pub quant_mode: &'static str,
    pub fp8_outer_vec: bool,
    pub cpu_embed: bool,
    pub multimodal: bool,
    pub attention: &'static str,
    pub readout: &'static str,
    pub calibration: String,
    pub resident_vram_bytes: usize,
    pub scratch_vram_bytes: usize,
    pub prefix_pool_bytes: usize,
    /// Total fixed VRAM owned by this engine instance (weights + scratch + cuBLAS + prefix pool +
    /// driver/context overhead).
    pub vram_budget_bytes: usize,
    pub gpu_memory_utilization: f64,
    pub num_quantized_layers: usize,
    /// Resolved fork mode: "batched" or "sequential".
    pub fork_mode: &'static str,
    /// Batched-vs-sequential difference measured by `ForkMode::Auto`.
    pub fork_max_abs_diff: Option<f64>,
}

#[inline]
fn align16(n: usize) -> usize {
    (n + 15) & !15
}

/// 128 bf16 elements = 256 bytes, matching GPU cache-line alignment inside `work_arena`.
#[inline]
fn align128(n: usize) -> usize {
    (n + 127) & !127
}

/// Pre-allocated GPU scratchpad sized once at startup for `t_cap = align16(max_tokens)` and
/// `max_branches`. Pre-padding rows to multiples of 16 eliminates ALL D2D pad/unpad copies inside
/// cuBLASLt. Mutually-exclusive phases (GDN, FullAttn, MLP, and ViT) share a single `work_arena`,
/// keeping peak scratch VRAM compact with zero runtime allocations.
struct ScratchBuffers {
    cap_tokens: usize, // always multiple of 16
    max_branches: usize,
    hidden: CudaSlice<bf16>,    // [T_cap, H]
    normed: CudaSlice<bf16>,    // [T_cap, H] (also vision merged_out before layer 0)
    act_q: CudaSlice<u8>,       // [T_cap, max(H, inter)] int8/fp8
    act_scales: CudaSlice<f32>, // [T_cap]
    mixer_out: CudaSlice<bf16>, // [T_cap, H]
    /// Shared phase arena (GDN / FullAttn / MLP / ViT), carved via `split_at_mut`.
    work_arena: CudaSlice<bf16>,
    gdn_qkvz: Region, // gdn_core reuses offset 0 after qkvz is consumed
    gdn_core: Region,
    gdn_q: Region,
    gdn_k: Region,
    gdn_v: Region,
    gdn_z: Region,
    gdn_a: Region,
    gdn_b: Region,
    attn_qkv_raw: Region, // attn_out reuses offset 0 after qkv_raw is consumed
    attn_out: Region,
    attn_q: Region,
    attn_gate: Region,
    attn_k_suf: Region,
    attn_v_suf: Region,
    mlp_gate_up: Region,
    mlp_mid: Region,
    // Embedding transfer staging
    token_ids_gpu: CudaSlice<u32>,
    pinned_embeds: Option<cuda::Pinned<bf16>>,
    // Pre-allocated prefix M-RoPE + cu_seqlens buffers (zero per-prefill uploads!)
    d_pos_t: CudaSlice<i32>,
    d_pos_h: CudaSlice<i32>,
    d_pos_w: CudaSlice<i32>,
    d_cu_prefix: CudaSlice<i32>,
    // Pre-allocated suffix batch metadata buffers
    d_cu: CudaSlice<i32>,
    d_tok2br: CudaSlice<i32>,
    d_prefix_lens: CudaSlice<i32>,
    d_pos: CudaSlice<i32>,
    d_ends: CudaSlice<i32>,
    d_ptr_table: CudaSlice<u64>, // packed [(2*n_full + 2*n_gdn) * max_branches] device addresses
    d_h_readout: CudaSlice<f32>,
    d_logits: CudaSlice<f32>,
    // Pre-allocated ViT metadata (activations live in `work_arena` and `normed`)
    vision: Option<VisionScratch>,
}

/// A bf16 region of `work_arena`: element offset and element count.
#[derive(Clone, Copy, Default)]
struct Region {
    off: usize,
    len: usize,
}

impl Region {
    fn range(self) -> std::ops::Range<usize> {
        self.off..self.off + self.len
    }
}

/// Debug aid: when `TUSK_DUMP_DIR` is set, writes the first `rows` rows of `buf` (bf16 `[rows, h]`)
/// to `<dir>/<tag>.bin`. Used to compare per-layer hidden states against a reference model.
fn debug_dump_bf16(
    stream: &Stream,
    buf: CudaView<bf16>,
    rows: usize,
    h: usize,
    tag: &str,
) -> Result<()> {
    let Some(dir) = std::env::var_os("TUSK_DUMP_DIR") else {
        return Ok(());
    };
    let host = cuda::download(stream, buf, rows * h)?;
    let bytes: Vec<u8> = host.iter().flat_map(|v| v.to_le_bytes()).collect();
    std::fs::write(std::path::Path::new(&dir).join(format!("{tag}.bin")), bytes)?;
    Ok(())
}

/// Order of quantized prefix GEMMs within one prefill, for `TUSK_DUMP_DIR` file names.
static DUMP_LINEAR_SEQ: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);

/// Debug aid: when `TUSK_DUMP_DIR` is set, writes a quantized prefix GEMM's operands and output
/// (`x_q` [m, k] 8-bit, `x_scales` [m] f32, `y` [m, n] bf16, concatenated) to
/// `<dir>/lin_<seq>_<label>_m<m>_n<n>_k<k>.bin`.
fn debug_dump_linear(
    stream: &Stream,
    label: &str,
    (x_q, x_scales): (CudaView<u8>, CudaView<f32>),
    y: CudaView<bf16>,
    (m, n, k): (usize, usize, usize),
) -> Result<()> {
    let Some(dir) = std::env::var_os("TUSK_DUMP_DIR") else {
        return Ok(());
    };
    if !label.starts_with("prefix.") {
        return Ok(());
    }
    let mut bytes = cuda::download(stream, x_q, m * k)?;
    for v in cuda::download(stream, x_scales, m)? {
        bytes.extend_from_slice(&v.to_le_bytes());
    }
    for v in cuda::download(stream, y, m * n)? {
        bytes.extend_from_slice(&v.to_le_bytes());
    }
    let seq = DUMP_LINEAR_SEQ.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    std::fs::write(
        std::path::Path::new(&dir).join(format!("lin_{seq:03}_{label}_m{m}_n{n}_k{k}.bin")),
        bytes,
    )?;
    Ok(())
}

/// Debug aid: writes a JSON value to `<TUSK_DUMP_DIR>/<tag>.json` when the variable is set.
fn debug_dump_json(tag: &str, value: &serde_json::Value) -> Result<()> {
    let Some(dir) = std::env::var_os("TUSK_DUMP_DIR") else {
        return Ok(());
    };
    std::fs::write(
        std::path::Path::new(&dir).join(format!("{tag}.json")),
        serde_json::to_vec(value)?,
    )?;
    Ok(())
}

struct ArenaPlan {
    arena_elems: usize,
    gdn_qkvz: Region,
    gdn_core: Region,
    gdn_q: Region,
    gdn_k: Region,
    gdn_v: Region,
    gdn_z: Region,
    gdn_a: Region,
    gdn_b: Region,
    attn_qkv_raw: Region,
    attn_out: Region,
    attn_q: Region,
    attn_gate: Region,
    attn_k_suf: Region,
    attn_v_suf: Region,
    mlp_gate_up: Region,
    mlp_mid: Region,
}

impl ArenaPlan {
    fn compute(t_pad: usize, cfg: &ModelConfig, quant: QuantMode) -> Self {
        let inter = cfg.text.intermediate_size;
        let kd = cfg.text.gdn_key_dim();
        let vd = cfg.text.gdn_value_dim();
        let cd = cfg.text.gdn_conv_dim();
        let vh = cfg.text.linear_num_value_heads;
        let qh = cfg.text.num_attention_heads;
        let kvh = cfg.text.num_key_value_heads;
        let hd = cfg.text.head_dim;

        struct Layout(usize);
        impl Layout {
            fn take(&mut self, elems: usize) -> Region {
                let r = Region {
                    off: self.0,
                    len: elems,
                };
                self.0 += align128(elems);
                r
            }
        }

        // Phase A: GDN (gdn_core reuses offset 0 after gdn_qkvz is consumed)
        let mut a = Layout(0);
        let gdn_qkvz = a.take(t_pad * (cd + vd));
        let gdn_core = Region {
            off: 0,
            len: t_pad * vd,
        };
        let gdn_q = a.take(t_pad * kd);
        let gdn_k = a.take(t_pad * kd);
        let gdn_v = a.take(t_pad * vd);
        let gdn_z = a.take(t_pad * vd);
        let gdn_a = a.take(t_pad * vh);
        let gdn_b = a.take(t_pad * vh);

        // Phase B: FullAttn (attn_out reuses offset 0 after attn_qkv_raw is consumed)
        let qkv_raw_w = qh * 2 * hd + 2 * kvh * hd;
        let mut b = Layout(0);
        let attn_qkv_raw = b.take(t_pad * qkv_raw_w);
        let attn_out = Region {
            off: 0,
            len: t_pad * qh * hd,
        };
        let attn_q = b.take(t_pad * qh * hd);
        let attn_gate = b.take(t_pad * qh * hd);
        let attn_k_suf = b.take(t_pad * kvh * hd);
        let attn_v_suf = b.take(t_pad * kvh * hd);

        // Phase C: MLP
        let mut c = Layout(0);
        let mlp_gate_up = c.take(t_pad * 2 * inter);
        // bf16 SwiGLU output for the down projection (BF16 and INT8 modes; FP8 quantizes it fused)
        let mlp_mid = if quant != QuantMode::Fp8 {
            c.take(t_pad * inter)
        } else {
            Region { off: c.0, len: 0 }
        };

        Self {
            arena_elems: a.0.max(b.0).max(c.0),
            gdn_qkvz,
            gdn_core,
            gdn_q,
            gdn_k,
            gdn_v,
            gdn_z,
            gdn_a,
            gdn_b,
            attn_qkv_raw,
            attn_out,
            attn_q,
            attn_gate,
            attn_k_suf,
            attn_v_suf,
            mlp_gate_up,
            mlp_mid,
        }
    }
}

impl ScratchBuffers {
    fn vision_dims(
        cfg: &ModelConfig,
        arena_elems: usize,
        t_pad: usize,
        has_vision: bool,
    ) -> Option<(usize, usize)> {
        if !has_vision {
            return None;
        }
        let vcfg = cfg.vision.as_ref()?;
        let merge_unit = vcfg.spatial_merge_size * vcfg.spatial_merge_size;
        let max_patches = max_vision_chunk_patches(vcfg, arena_elems).min(t_pad * merge_unit);
        let max_segs = t_pad.min(4096);
        Some((max_patches, max_segs))
    }

    /// Exact GPU byte footprint of [`ScratchBuffers::alloc`] for the given capacity parameters.
    fn estimate_vram_bytes(
        t_cap: usize,
        max_branches: usize,
        cfg: &ModelConfig,
        quant: QuantMode,
        cpu_embed: bool,
        has_vision: bool,
        n_slots: usize,
    ) -> usize {
        let t_pad = align16(t_cap.max(16));
        let h = cfg.text.hidden_size;
        let inter = cfg.text.intermediate_size;
        let vd = cfg.text.gdn_value_dim();
        let normed_w = h.max(vd);
        let act_w = h
            .max(inter)
            .max(vd)
            .max(cfg.text.num_attention_heads * cfg.text.head_dim);
        let n_ptr_tables =
            2 * cfg.text.num_full_attention_layers() + 2 * cfg.text.num_linear_attention_layers();
        let plan = ArenaPlan::compute(t_pad, cfg, quant);

        let mut bytes = 0usize;
        bytes += (2 * t_pad * h + t_pad * normed_w) * size_of::<bf16>(); // hidden, mixer_out, normed
        if quant != QuantMode::Bf16 {
            bytes += t_pad * act_w * size_of::<u8>(); // act_q
            bytes += t_pad * size_of::<f32>(); // act_scales
        }
        bytes += plan.arena_elems * size_of::<bf16>(); // work_arena
        if !cpu_embed {
            bytes += t_pad * size_of::<u32>(); // token_ids_gpu
        }
        bytes += (3 * t_pad + 2) * size_of::<i32>(); // d_pos_{t,h,w}, d_cu_prefix
        bytes +=
            ((max_branches + 1) + t_pad + max_branches + t_pad + max_branches) * size_of::<i32>(); // d_cu, d_tok2br, d_prefix_lens, d_pos, d_ends
        bytes += n_ptr_tables * max_branches * size_of::<u64>(); // d_ptr_table
        bytes += (max_branches * h + max_branches * n_slots) * size_of::<f32>(); // readout, logits
        if let Some((max_patches, max_segs)) =
            Self::vision_dims(cfg, plan.arena_elems, t_pad, has_vision)
        {
            bytes += VisionScratch::estimate_bytes(max_patches, max_segs, t_pad);
        }
        bytes
    }

    #[allow(clippy::too_many_arguments)]
    fn alloc(
        stream: &Stream,
        t_cap: usize,
        max_branches: usize,
        cfg: &ModelConfig,
        quant: QuantMode,
        cpu_embed: bool,
        has_vision: bool,
        n_slots: usize,
    ) -> Result<Self> {
        let t_pad = align16(t_cap.max(16));
        let h = cfg.text.hidden_size;
        let inter = cfg.text.intermediate_size;
        let vd = cfg.text.gdn_value_dim();
        let normed_w = h.max(vd);
        let act_w = h
            .max(inter)
            .max(vd)
            .max(cfg.text.num_attention_heads * cfg.text.head_dim);
        let n_ptr_tables =
            2 * cfg.text.num_full_attention_layers() + 2 * cfg.text.num_linear_attention_layers();
        let plan = ArenaPlan::compute(t_pad, cfg, quant);

        let hidden = cuda::alloc::<bf16>(stream, t_pad * h)?;
        let normed = cuda::alloc::<bf16>(stream, t_pad * normed_w)?;
        let (act_q, act_scales) = if quant != QuantMode::Bf16 {
            (
                cuda::alloc::<u8>(stream, t_pad * act_w)?,
                cuda::alloc::<f32>(stream, t_pad)?,
            )
        } else {
            (stream.null()?, stream.null()?)
        };
        let mixer_out = cuda::alloc::<bf16>(stream, t_pad * h)?;
        let work_arena = cuda::alloc::<bf16>(stream, plan.arena_elems)?;
        let token_ids_gpu = if !cpu_embed {
            cuda::alloc::<u32>(stream, t_pad)?
        } else {
            stream.null()?
        };
        let mut pinned_embeds = None;
        if cpu_embed {
            cuda::grow_pinned(&mut pinned_embeds, t_pad * h)?;
        }

        let d_pos_t = cuda::alloc::<i32>(stream, t_pad)?;
        let d_pos_h = cuda::alloc::<i32>(stream, t_pad)?;
        let d_pos_w = cuda::alloc::<i32>(stream, t_pad)?;
        let d_cu_prefix = cuda::alloc::<i32>(stream, 2)?;

        let d_cu = cuda::alloc::<i32>(stream, max_branches + 1)?;
        let d_tok2br = cuda::alloc::<i32>(stream, t_pad)?;
        let d_prefix_lens = cuda::alloc::<i32>(stream, max_branches)?;
        let d_pos = cuda::alloc::<i32>(stream, t_pad)?;
        let d_ends = cuda::alloc::<i32>(stream, max_branches)?;
        let d_ptr_table = cuda::alloc::<u64>(stream, n_ptr_tables * max_branches)?;
        let d_h_readout = cuda::alloc::<f32>(stream, max_branches * h)?;
        let d_logits = cuda::alloc::<f32>(stream, max_branches * n_slots)?;

        let vision = if let Some((max_patches, max_segs)) =
            Self::vision_dims(cfg, plan.arena_elems, t_pad, has_vision)
        {
            Some(VisionScratch::alloc(stream, max_patches, max_segs, t_pad)?)
        } else {
            None
        };

        Ok(Self {
            cap_tokens: t_pad,
            max_branches,
            hidden,
            normed,
            act_q,
            act_scales,
            mixer_out,
            work_arena,
            gdn_qkvz: plan.gdn_qkvz,
            gdn_core: plan.gdn_core,
            gdn_q: plan.gdn_q,
            gdn_k: plan.gdn_k,
            gdn_v: plan.gdn_v,
            gdn_z: plan.gdn_z,
            gdn_a: plan.gdn_a,
            gdn_b: plan.gdn_b,
            attn_qkv_raw: plan.attn_qkv_raw,
            attn_out: plan.attn_out,
            attn_q: plan.attn_q,
            attn_gate: plan.attn_gate,
            attn_k_suf: plan.attn_k_suf,
            attn_v_suf: plan.attn_v_suf,
            mlp_gate_up: plan.mlp_gate_up,
            mlp_mid: plan.mlp_mid,
            token_ids_gpu,
            pinned_embeds,
            d_pos_t,
            d_pos_h,
            d_pos_w,
            d_cu_prefix,
            d_cu,
            d_tok2br,
            d_prefix_lens,
            d_pos,
            d_ends,
            d_ptr_table,
            d_h_readout,
            d_logits,
            vision,
        })
    }

    fn vram_bytes(&self) -> usize {
        self.hidden.num_bytes()
            + self.normed.num_bytes()
            + self.act_q.num_bytes()
            + self.act_scales.num_bytes()
            + self.mixer_out.num_bytes()
            + self.work_arena.num_bytes()
            + self.token_ids_gpu.num_bytes()
            + self.d_pos_t.num_bytes()
            + self.d_pos_h.num_bytes()
            + self.d_pos_w.num_bytes()
            + self.d_cu_prefix.num_bytes()
            + self.d_cu.num_bytes()
            + self.d_tok2br.num_bytes()
            + self.d_prefix_lens.num_bytes()
            + self.d_pos.num_bytes()
            + self.d_ends.num_bytes()
            + self.d_ptr_table.num_bytes()
            + self.d_h_readout.num_bytes()
            + self.d_logits.num_bytes()
            + self.vision.as_ref().map_or(0, VisionScratch::vram_bytes)
    }
}

/// Per-branch slot logits, plus each branch's final readout hidden state when requested.
pub type BranchOutputs = (Vec<Vec<f64>>, Option<Vec<Vec<f32>>>);

/// One prepared branch (suffix) to evaluate off a shared read-only `PrefixState`.
pub struct SuffixBranch {
    pub prefix: Arc<PrefixState>,
    pub suffix_ids: Vec<u32>,
    pub n_slots: usize,
}

/// Prepared request ready for prefix prefill (if cache miss) + batched suffix scoring.
#[allow(dead_code)]
pub struct PreparedRequest {
    pub req: SystemOneRequest,
    pub debias: usize,
    pub debug: bool,
    pub rendered: Vec<RenderedQuestion>,
    /// Per rendered branch: `(qid, original_option_order, chunk_index)`
    pub owners: Vec<(String, Vec<usize>, Option<usize>)>,
    pub prefix_ids: Vec<u32>,
    pub mm_token_type_ids: Vec<i32>,
    pub suffixes: Vec<Vec<u32>>,
    pub images: Vec<PreprocessedImage>,
    pub cache_key: [u8; 32],
    pub first_prompt: String,
    pub total_tokens: usize,
    pub render_s: f64,
    pub media_load_s: f64,
}

impl PreparedRequest {
    /// One suffix branch per rendered question branch, all sharing `prefix`.
    pub fn branches(&self, prefix: &Arc<PrefixState>) -> Vec<SuffixBranch> {
        self.suffixes
            .iter()
            .zip(&self.rendered)
            .map(|(suf, r)| SuffixBranch {
                prefix: prefix.clone(),
                suffix_ids: suf.clone(),
                n_slots: r.n_slots,
            })
            .collect()
    }
}

pub struct ElephantEngine {
    pub cfg: ModelConfig,
    pub gpu: GpuInfo,
    pub tokenizer: ElephantTokenizer,
    pub weights: ModelWeights,
    pub cublas: CublasContext,
    pub stream: Stream,
    pub prefix_cache: PrefixPool,
    scratch: ScratchBuffers,
    pub info: EngineInfo,
    pub max_branch_tokens: usize,
    pub max_batch_suffix_tokens: usize,
    pub max_request_tokens: usize,
    pub media: MediaPolicy,
    /// Keeps `cuda::alloc` / `cuda::grow_pinned` sealed for the lifetime of this engine.
    _seal: SealGuard,
}

/// Largest `max_branch_tokens` whose `ScratchBuffers + 1 full PrefixState` fits inside `avail`.
#[allow(clippy::too_many_arguments)]
fn max_fitting_branch_tokens(
    avail: usize,
    max_cap: usize,
    cfg: &ModelConfig,
    layout: &PrefixLayout,
    quant: QuantMode,
    cpu_embed: bool,
    has_vision: bool,
    n_slots: usize,
) -> usize {
    let fits = |t: usize| -> bool {
        let scratch = ScratchBuffers::estimate_vram_bytes(
            t,
            MAX_MICROBATCH_BRANCHES,
            cfg,
            quant,
            cpu_embed,
            has_vision,
            n_slots,
        );
        let prefix = layout.bytes_for(t);
        scratch.saturating_add(prefix) <= avail
    };
    if !fits(64) {
        return 0;
    }
    let mut lo = 64usize;
    let mut hi = max_cap.max(64);
    while lo < hi {
        let mid = lo + (hi - lo).div_ceil(2);
        if fits(mid) {
            lo = mid;
        } else {
            hi = mid - 1;
        }
    }
    // Round down to a clean multiple of 64.
    lo & !63
}

/// Runs one dummy `M = 16` GEMM per unique decoder and vision linear shape into `scratch` so
/// cuBLASLt heuristic plans and lazy SASS cubins are resident before sizing the prefix pool.
fn warm_cublas_shapes(
    weights: &ModelWeights,
    cublas: &CublasContext,
    scratch: &mut ScratchBuffers,
    stream: &Stream,
) -> Result<()> {
    let m = 16usize;
    let mut seen_dec = std::collections::HashSet::new();
    let mut warm_linear = |w: &LinearWeight| -> Result<()> {
        if !seen_dec.insert((w.out_features, w.in_features, w.quant as u8)) {
            return Ok(());
        }
        let (n, k) = (w.out_features, w.in_features);
        match &w.data {
            LinearData::Bf16(wd) => {
                let (x_buf, mut y_buf) = scratch.work_arena.split_at_mut(align128(m * k));
                cublas.gemm_bf16(
                    x_buf.as_view().slice(..m * k),
                    wd.as_view(),
                    y_buf.slice_mut(..m * n),
                    m,
                    n,
                    k,
                    stream,
                )?;
            }
            LinearData::Quant { q, scales } => {
                // Warm both fused path and (for INT8) cuBLASLt fallback path.
                cublas.gemm_w8a8(
                    w.quant,
                    (scratch.act_q.slice(..m * k), scratch.act_scales.slice(..m)),
                    (q.as_view(), scales.as_view()),
                    scratch.work_arena.slice_mut(..m * n),
                    m,
                    m,
                    n,
                    k,
                    stream,
                )?;
                if w.quant == QuantMode::Int8 {
                    cublas.set_force_cublaslt(true);
                    let r = cublas.gemm_w8a8(
                        w.quant,
                        (scratch.act_q.slice(..m * k), scratch.act_scales.slice(..m)),
                        (q.as_view(), scales.as_view()),
                        scratch.work_arena.slice_mut(..m * n),
                        m,
                        m,
                        n,
                        k,
                        stream,
                    );
                    cublas.set_force_cublaslt(false);
                    r?;
                }
            }
        }
        Ok(())
    };

    for layer in &weights.layers {
        match &layer.mixer {
            TokenMixerWeights::Gdn(g) => {
                warm_linear(&g.qkvz_proj)?;
                warm_linear(&g.out_proj)?;
            }
            TokenMixerWeights::FullAttn(a) => {
                warm_linear(&a.qkv_proj)?;
                warm_linear(&a.o_proj)?;
            }
        }
        warm_linear(&layer.gate_up_proj)?;
        warm_linear(&layer.down_proj)?;
    }

    if let Some(vw) = &weights.vision {
        let mut seen_vis = std::collections::HashSet::new();
        let mut warm_vis = |w: &CudaSlice<bf16>, n: usize, k: usize| -> Result<()> {
            if !seen_vis.insert((n, k)) {
                return Ok(());
            }
            let (x_buf, mut y_buf) = scratch.work_arena.split_at_mut(align128(m * k));
            cublas.gemm_bf16(
                x_buf.as_view().slice(..m * k),
                w.as_view(),
                y_buf.slice_mut(..m * n),
                m,
                n,
                k,
                stream,
            )
        };
        let patch_dim = vw.patch_embed_w.len() / vw.patch_embed_b.len();
        let h = vw.patch_embed_b.len();
        warm_vis(&vw.patch_embed_w, h, patch_dim)?;
        if let Some(blk) = vw.blocks.first() {
            let inter = blk.fc1_b.len();
            warm_vis(&blk.qkv_w, 3 * h, h)?;
            warm_vis(&blk.proj_w, h, h)?;
            warm_vis(&blk.fc1_w, inter, h)?;
            warm_vis(&blk.fc2_w, h, inter)?;
        }
        let merger_in = vw.merger_fc1_b.len();
        let out_h = vw.merger_fc2_b.len();
        warm_vis(&vw.merger_fc1_w, merger_in, merger_in)?;
        warm_vis(&vw.merger_fc2_w, out_h, merger_in)?;
    }
    Ok(())
}

impl ElephantEngine {
    pub fn load(ecfg: EngineConfig) -> Result<Self> {
        let t0 = Instant::now();
        if !(0.0..=1.0).contains(&ecfg.gpu_memory_utilization) || ecfg.gpu_memory_utilization <= 0.0
        {
            bail!(
                "--gpu-memory-utilization must be in (0.0, 1.0], got {}",
                ecfg.gpu_memory_utilization
            );
        }
        if ecfg.max_branch_tokens == 0 {
            bail!("--max-branch-tokens must be > 0");
        }
        let mut cfg = ModelConfig::load(&ecfg.model_spec)?;
        if let Some(path) = &ecfg.calibration_path {
            cfg.calibration = crate::config::CalibrationConfig::load(path)?;
        }
        let fork_mode = ecfg.fork_mode;
        let gpu = init_device(ecfg.device_id)?;
        let gib = (1u64 << 30) as f64;
        let target_bytes = (gpu.total_bytes as f64 * ecfg.gpu_memory_utilization) as usize;
        if target_bytes > gpu.free_bytes {
            let max_util =
                ((gpu.free_bytes as f64 / gpu.total_bytes as f64) * 100.0).floor() / 100.0;
            bail!(
                "requested --gpu-memory-utilization {:.2} ({:.2} GiB of {:.2} GiB) exceeds free \
                 VRAM on device {} ({:.2} GiB free); pass --gpu-memory-utilization <= {:.2}",
                ecfg.gpu_memory_utilization,
                target_bytes as f64 / gib,
                gpu.total_bytes as f64 / gib,
                gpu.device_id,
                gpu.free_bytes as f64 / gib,
                max_util.max(0.05),
            );
        }

        let stream = cuda::new_stream()?;
        cuda::launch::preload_module()?;
        let cublas = CublasContext::new(ecfg.device_id)?;
        cublas.preallocate_scratch(ecfg.quant, &stream)?;
        if ecfg.quant != QuantMode::Bf16 {
            match crate::gemm_tune::load_and_apply(&gpu) {
                Ok(Some(path)) => info!("W8A8 GEMM: tuned table {}", path.display()),
                Ok(None) => info!(
                    "W8A8 GEMM: built-in table (run `tusk tune-gemm` to tune it for this GPU)"
                ),
                Err(e) => warn!("W8A8 GEMM: ignoring tuning table: {e:#}"),
            }
        }

        let tokenizer = ElephantTokenizer::from_dir(
            &cfg.model_dir,
            cfg.n_slots,
            cfg.image_token_id,
            cfg.video_token_id,
            cfg.vision_start_token_id,
            cfg.vision_end_token_id,
        )?;

        let weights = ModelWeights::load(
            &cfg,
            &gpu,
            &tokenizer.slot_ids,
            &LoadOptions {
                quant: ecfg.quant,
                cpu_embed_override: ecfg.cpu_embed_override,
                load_vision: ecfg.load_vision,
                vram_budget_bytes: target_bytes,
            },
            &stream,
        )?;

        let cpu_embed = matches!(weights.embed_tokens, EmbedStorage::Cpu { .. });
        let has_vision = weights.vision.is_some();
        let layout = PrefixLayout::from_config(&cfg.text);
        let t_cap = align16(
            ecfg.max_branch_tokens
                .max(ecfg.max_batch_suffix_tokens)
                .max(16),
        );
        let min_prefix_bytes = layout.bytes_for(ecfg.max_branch_tokens);
        let driver_cap = 384 * 1024 * 1024 + (gpu.sm_count as usize) * 2 * 1024 * 1024;
        let est_scratch = ScratchBuffers::estimate_vram_bytes(
            t_cap,
            MAX_MICROBATCH_BRANCHES,
            &cfg,
            weights.quant_mode,
            cpu_embed,
            has_vision,
            tokenizer.slot_ids.len(),
        );
        let base_fixed = weights.resident_vram_bytes + cublas.vram_bytes();
        // Check before allocating scratch so we fail fast with an exact breakdown instead of OOMing.
        let (free_after_weights, _) = crate::cuda::mem_info()?;
        let est_driver = gpu
            .total_bytes
            .saturating_sub(free_after_weights)
            .saturating_sub(base_fixed)
            .min(driver_cap);
        let avail_for_scratch_and_pool = target_bytes
            .saturating_sub(base_fixed + est_driver)
            .min(free_after_weights.saturating_sub(64 * 1024 * 1024));
        if est_scratch + min_prefix_bytes > avail_for_scratch_and_pool {
            let max_fit = max_fitting_branch_tokens(
                avail_for_scratch_and_pool,
                ecfg.max_branch_tokens,
                &cfg,
                &layout,
                weights.quant_mode,
                cpu_embed,
                has_vision,
                tokenizer.slot_ids.len(),
            );
            bail!(
                "VRAM budget ({:.2} GiB at --gpu-memory-utilization {:.2}, {:.2} GiB free after \
                 weights) cannot fit --max-branch-tokens {} (weights={:.2} GiB, cuBLAS={:.0} MiB, \
                 driver~{:.2} GiB, scratch={:.2} GiB, 1 max prefix={:.2} GiB; need {:.2} GiB for \
                 scratch+prefix, have {:.2} GiB). {}",
                target_bytes as f64 / gib,
                ecfg.gpu_memory_utilization,
                free_after_weights as f64 / gib,
                ecfg.max_branch_tokens,
                weights.resident_vram_bytes as f64 / gib,
                cublas.vram_bytes() as f64 / (1024.0 * 1024.0),
                est_driver as f64 / gib,
                est_scratch as f64 / gib,
                min_prefix_bytes as f64 / gib,
                (est_scratch + min_prefix_bytes) as f64 / gib,
                avail_for_scratch_and_pool as f64 / gib,
                if max_fit > 0 {
                    format!(
                        "Pass --max-branch-tokens {max_fit} (or lower) or raise --gpu-memory-utilization."
                    )
                } else {
                    "Try --no-vision, --cpu-embed, or a higher --gpu-memory-utilization."
                        .to_string()
                }
            );
        }

        let mut scratch = ScratchBuffers::alloc(
            &stream,
            t_cap,
            MAX_MICROBATCH_BRANCHES,
            &cfg,
            weights.quant_mode,
            cpu_embed,
            has_vision,
            tokenizer.slot_ids.len(),
        )?;

        // Warm RoPE tables and cuBLASLt shapes BEFORE measuring free VRAM for the prefix slab,
        // so lazy driver/cuBLAS SASS allocations are already accounted for.
        cuda::rope::warm_inv_freq(
            &stream,
            cfg.text.rotary_dim(),
            cfg.text.rope_parameters.rope_theta,
            cfg.vision
                .as_ref()
                .filter(|_| has_vision)
                .map(|v| (v.head_dim(), v.rope_parameters.rope_theta)),
        )?;
        warm_cublas_shapes(&weights, &cublas, &mut scratch, &stream)?;
        stream.synchronize()?;

        // Measure exact remaining budget for the pre-allocated unified prefix slab.
        let (free_now, _) = crate::cuda::mem_info()?;
        let tracked = weights.resident_vram_bytes + scratch.vram_bytes() + cublas.vram_bytes();
        let own_driver = gpu
            .total_bytes
            .saturating_sub(free_now)
            .saturating_sub(tracked)
            .min(driver_cap);
        let avail_in_budget = target_bytes.saturating_sub(tracked + own_driver);
        let avail_physical = free_now.saturating_sub(64 * 1024 * 1024);
        let pool_bytes = avail_in_budget.min(avail_physical);
        if pool_bytes < min_prefix_bytes {
            let max_fit = max_fitting_branch_tokens(
                avail_in_budget.min(avail_physical) + scratch.vram_bytes(),
                ecfg.max_branch_tokens,
                &cfg,
                &layout,
                weights.quant_mode,
                cpu_embed,
                has_vision,
                tokenizer.slot_ids.len(),
            );
            bail!(
                "prefix slab ({:.2} GiB remaining after warmup; free={:.2} GiB) cannot hold one \
                 {}-token prefix ({:.2} GiB). {}",
                pool_bytes as f64 / gib,
                free_now as f64 / gib,
                ecfg.max_branch_tokens,
                min_prefix_bytes as f64 / gib,
                if max_fit > 0 {
                    format!(
                        "Pass --max-branch-tokens {max_fit} (or lower) or raise --gpu-memory-utilization."
                    )
                } else {
                    "Try --no-vision, --cpu-embed, or a higher --gpu-memory-utilization."
                        .to_string()
                }
            );
        }

        let retain_max_bytes = ecfg.prefix_cache_mb.map(|mb| mb * 1024 * 1024);
        let prefix_cache = PrefixPool::new(&stream, &cfg.text, pool_bytes, retain_max_bytes)?;
        stream.synchronize()?;

        let total_owned = tracked + prefix_cache.pool_bytes() + own_driver;
        let info = EngineInfo {
            model_path: cfg.model_dir.display().to_string(),
            model_type: cfg.model_type.clone(),
            sm_code: gpu.sm_code(),
            quant_mode: weights.quant_mode.name(),
            fp8_outer_vec: cublas.fp8_outer_vec_supported,
            cpu_embed,
            multimodal: has_vision,
            attention: match cfg.full_attention_mode {
                FullAttentionMode::BlockBidirectional => "block_bidirectional",
                FullAttentionMode::Causal => "causal",
            },
            readout: "slot_lm",
            calibration: cfg.calibration.source.clone(),
            resident_vram_bytes: weights.resident_vram_bytes,
            scratch_vram_bytes: scratch.vram_bytes() + cublas.vram_bytes(),
            prefix_pool_bytes: prefix_cache.pool_bytes(),
            vram_budget_bytes: total_owned,
            gpu_memory_utilization: ecfg.gpu_memory_utilization,
            num_quantized_layers: weights.num_quantized_layers,
            fork_mode: "batched",
            fork_max_abs_diff: None,
        };

        let prefill_cap = cuda::gemm_w8a8::prefill_batch_token_cap(
            gpu.sm_code(),
            weights.quant_mode == QuantMode::Fp8,
        )
        .min(scratch.cap_tokens);
        info!(
            "ElephantEngine ready in {:.2}s | sm_{} | quant={} | fp8_outer_vec={} | attn={} | \
             vram={:.2} GiB (weights={:.2}, scratch={:.2}, prefix_pool={:.2}, util={:.2}) | \
             max_branch_tokens={} | prefill_batch_cap={}",
            t0.elapsed().as_secs_f64(),
            info.sm_code,
            info.quant_mode,
            info.fp8_outer_vec,
            info.attention,
            info.vram_budget_bytes as f64 / gib,
            info.resident_vram_bytes as f64 / gib,
            info.scratch_vram_bytes as f64 / gib,
            info.prefix_pool_bytes as f64 / gib,
            info.gpu_memory_utilization,
            ecfg.max_branch_tokens,
            prefill_cap,
        );

        // Seal CUDA allocations BEFORE the fork self-check so startup itself verifies zero
        // runtime device allocations on the forward path.
        let _seal = SealGuard::seal();

        let mut engine = Self {
            cfg,
            gpu,
            tokenizer,
            weights,
            cublas,
            stream,
            prefix_cache,
            scratch,
            info,
            max_branch_tokens: ecfg.max_branch_tokens,
            max_batch_suffix_tokens: ecfg.max_batch_suffix_tokens,
            max_request_tokens: ecfg.max_request_tokens,
            media: MediaPolicy {
                media_root: ecfg.media_root,
                allow_local_paths: ecfg.allow_local_paths,
                allow_remote: ecfg.allow_remote_media,
                max_image_bytes: ecfg.max_image_bytes,
                allow_private_addrs: false,
            },
            _seal,
        };
        engine.resolve_fork_mode(fork_mode)?;
        Ok(engine)
    }

    pub fn cache_stats(&self) -> CacheStats {
        self.prefix_cache.stats()
    }

    /// Prepares a request (CPU work: validate, load/preprocess images, render prompts, tokenize).
    pub fn prepare_request(
        &self,
        req: SystemOneRequest,
        debias: usize,
        debug: bool,
    ) -> Result<PreparedRequest> {
        let t0 = Instant::now();
        req.validate()?;

        let media_items = req.media.as_deref().unwrap_or(&[]);
        if !media_items.is_empty() && self.weights.vision.is_none() {
            bail!("request contains media, but engine was started with --no-vision");
        }
        let mut images = Vec::with_capacity(media_items.len());
        let mut image_hashes = Vec::with_capacity(media_items.len());
        let mut image_token_counts = Vec::with_capacity(media_items.len());
        let t_media_start = Instant::now();
        // Images and video temporal patches, in prompt order (each video becomes one entry per
        // pair of frames; the vision tower and positions treat each like an image).
        for (i, item) in media_items.iter().enumerate() {
            let preps = match item {
                MediaItem::Image { .. } => {
                    let raw = load_image_bytes(item, &self.media)?;
                    vec![preprocess_image_bytes(&raw, &self.cfg.image_processor)?]
                }
                MediaItem::Video { frames, .. } => {
                    let raws = load_video_frames(frames, &self.media)
                        .with_context(|| format!("media[{i}] (video)"))?;
                    preprocess_video(&raws, &self.cfg.video_processor)
                        .with_context(|| format!("media[{i}] (video)"))?
                }
            };
            for prep in preps {
                image_hashes.push(prep.content_hash);
                image_token_counts.push(prep.num_llm_tokens);
                images.push(prep);
            }
        }
        let media_load_s = t_media_start.elapsed().as_secs_f64();

        let max_slots = self.tokenizer.slot_ids.len();
        let mut rendered = Vec::new();
        let mut owners = Vec::new();

        for (qid, q) in &req.questions {
            if let Question::Choice {
                instructions,
                criteria,
            } = q
            {
                if criteria.len() > max_slots {
                    // Chunked path (> max_slots options, adds NONE_OPTION per chunk)
                    let names: Vec<String> = criteria.keys().cloned().collect();
                    let n_chunks = names.len().div_ceil(max_slots - 1);
                    let chunk_sz = names.len().div_ceil(n_chunks);
                    for (ci, chunk) in names.chunks(chunk_sz).enumerate() {
                        let mut sub_crit = IndexMap::with_capacity(chunk.len() + 1);
                        for n in chunk {
                            sub_crit.insert(n.clone(), criteria[n].clone());
                        }
                        sub_crit.insert(
                            NONE_OPTION.to_string(),
                            Value::String(NONE_DESCRIPTION.to_string()),
                        );
                        let sub_q = Question::Choice {
                            instructions: instructions.clone(),
                            criteria: sub_crit,
                        };
                        let r = render_question(qid, &sub_q, None)?;
                        let ord: Vec<usize> = (0..r.n_slots).collect();
                        rendered.push(r);
                        owners.push((qid.clone(), ord, Some(ci)));
                    }
                    continue;
                }
            }

            let base = render_question(qid, q, None)?;
            let k = base.n_slots;
            let n_shifts = if k > 1 { debias.max(1).min(k) } else { 1 };
            for s in 0..n_shifts {
                let order: Vec<usize> = (0..k).map(|i| (i + s) % k).collect();
                let r = if s == 0 {
                    base.clone()
                } else {
                    render_question(qid, q, Some(&order))?
                };
                rendered.push(r);
                owners.push((qid.clone(), order, None));
            }
        }

        let enforce_noncausal =
            self.cfg.full_attention_mode == FullAttentionMode::BlockBidirectional;
        let tok = self.tokenizer.split_prefix_and_suffixes(
            &req.state,
            &rendered,
            media_items,
            &image_token_counts,
            enforce_noncausal,
        )?;

        let p_len = tok.prefix_ids.len();
        let longest = p_len + tok.suffixes.iter().map(Vec::len).max().unwrap_or(0);
        let total = p_len + tok.suffixes.iter().map(Vec::len).sum::<usize>();
        if longest > self.max_branch_tokens {
            bail!(
                "state plus longest question is {longest} tokens, limit is {}",
                self.max_branch_tokens
            );
        }
        if total > self.max_request_tokens {
            bail!(
                "request is {total} tokens, limit is {}",
                self.max_request_tokens
            );
        }

        let cache_key = PrefixPool::compute_key(&tok.prefix_ids, &image_hashes);
        let render_s = t0.elapsed().as_secs_f64() - media_load_s;

        Ok(PreparedRequest {
            req,
            debias,
            debug,
            rendered,
            owners,
            prefix_ids: tok.prefix_ids,
            mm_token_type_ids: tok.mm_token_type_ids,
            suffixes: tok.suffixes,
            images,
            cache_key,
            first_prompt: tok.first_prompt,
            total_tokens: total,
            render_s,
            media_load_s,
        })
    }

    /// Runs a single request end-to-end (convenience wrapper over `prefill_prefix` + `run_suffixes_batch`).
    /// Settles `info.fork_mode`. `Auto` runs a sample request's branches packed and one by one and
    /// keeps `batched` only if their slot logits agree within `FORK_TOLERANCE`, like qev.
    fn resolve_fork_mode(&mut self, requested: ForkMode) -> Result<()> {
        self.info.fork_mode = match requested {
            ForkMode::Batched => "batched",
            ForkMode::Sequential => "sequential",
            ForkMode::Auto => {
                let diff = self.fork_self_check()?;
                self.info.fork_max_abs_diff = Some(diff);
                if diff <= FORK_TOLERANCE {
                    "batched"
                } else {
                    tracing::warn!(
                        "batched branches differ from sequential by {diff:.3e} (> {FORK_TOLERANCE}); \
                         using fork_mode=sequential"
                    );
                    "sequential"
                }
            }
        };
        info!(
            "fork_mode={} (batched vs sequential max |Δlogit| = {})",
            self.info.fork_mode,
            self.info
                .fork_max_abs_diff
                .map_or("not measured".to_string(), |d| format!("{d:.3e}"))
        );
        Ok(())
    }

    fn fork_self_check(&mut self) -> Result<f64> {
        let prep = self.prepare_request(crate::verify::sample_text_request(), 1, false)?;
        let (prefix, _) = self.get_or_prefill_prefix(&prep)?;
        let branches = prep.branches(&prefix);
        let (packed, _) = self.run_suffixes_batch(&branches, false)?;
        let mut max_diff = 0.0_f64;
        for (b, packed_row) in branches.iter().zip(&packed) {
            let (solo, _) = self.run_suffixes_batch(std::slice::from_ref(b), false)?;
            for (a, s) in packed_row.iter().zip(&solo[0]) {
                max_diff = max_diff.max((a - s).abs());
            }
        }
        // Drop the probe's Arc<PrefixState> handles so the slab entry unpins before reset.
        drop(branches);
        drop(prefix);
        self.prefix_cache.reset();
        Ok(max_diff)
    }

    /// Whether branches must run one at a time (`fork_mode=sequential`).
    pub fn fork_sequential(&self) -> bool {
        self.info.fork_mode == "sequential"
    }

    /// Runs branches honouring the fork mode and pre-allocated micro-batch caps (token count and
    /// branch count), whether called from `decide` / `ask` / `bench` / `verify` or the server.
    pub fn run_branches(
        &mut self,
        branches: &[SuffixBranch],
        return_hidden: bool,
    ) -> Result<BranchOutputs> {
        if branches.is_empty() {
            return Ok((Vec::new(), None));
        }
        let sequential = self.fork_sequential();
        let max_tokens = self.max_batch_suffix_tokens;
        let max_branches = self.scratch.max_branches;
        if !sequential
            && branches.len() <= max_branches
            && branches.iter().map(|b| b.suffix_ids.len()).sum::<usize>() <= max_tokens
        {
            return self.run_suffixes_batch(branches, return_hidden);
        }
        let mut logits = Vec::with_capacity(branches.len());
        let mut hidden = return_hidden.then(|| Vec::with_capacity(branches.len()));
        let mut cursor = 0usize;
        while cursor < branches.len() {
            let mut end = cursor;
            let mut tok_sum = 0usize;
            while end < branches.len() {
                let l = branches[end].suffix_ids.len();
                if end > cursor
                    && (sequential || tok_sum + l > max_tokens || end - cursor >= max_branches)
                {
                    break;
                }
                tok_sum += l;
                end += 1;
            }
            let (l, h) = self.run_suffixes_batch(&branches[cursor..end], return_hidden)?;
            logits.extend(l);
            if let (Some(dst), Some(src)) = (hidden.as_mut(), h) {
                dst.extend(src);
            }
            cursor = end;
        }
        Ok((logits, hidden))
    }

    pub fn decide(
        &mut self,
        req: SystemOneRequest,
        debias: usize,
        debug: bool,
    ) -> Result<(SystemOneResponse, Value)> {
        let prep = self.prepare_request(req, debias, debug)?;
        let t_fwd = Instant::now();
        let (prefix_state, cache_hit) = self.get_or_prefill_prefix(&prep)?;
        let branches = prep.branches(&prefix_state);
        let (slot_logits, hidden_opt) = self.run_branches(&branches, debug)?;
        let forward_s = t_fwd.elapsed().as_secs_f64();
        self.assemble_response(
            &prep,
            &slot_logits,
            hidden_opt.as_deref(),
            cache_hit,
            forward_s,
        )
    }

    /// Whether a `prefix_len`-token prefix can be reserved inside the pre-allocated prefix slab
    /// right now without disturbing live pinned prefixes held by the caller's active group.
    pub fn prefix_fits(&mut self, key: &[u8; 32], prefix_len: usize) -> bool {
        self.prefix_cache.can_fit(key, prefix_len)
    }

    /// Maximum total tokens packed into one ragged multi-prefix prefill pass (tuned per GPU via
    /// `tusk tune-gemm`, falling back to built-in per-SM defaults, clamped to scratch capacity).
    pub fn prefill_batch_token_cap(&self) -> usize {
        cuda::gemm_w8a8::prefill_batch_token_cap(
            self.gpu.sm_code(),
            self.weights.quant_mode == QuantMode::Fp8,
        )
        .min(self.scratch.cap_tokens)
    }

    /// Maximum number of distinct prefixes packed into one ragged prefill pass.
    pub fn max_prefill_batch_size(&self) -> usize {
        self.scratch.max_branches
    }

    /// Looks up a prefix in the cache (updating LRU / hit-miss counters) without prefilling.
    pub fn try_get_cached_prefix(&mut self, key: &[u8; 32]) -> Option<Arc<PrefixState>> {
        self.prefix_cache.get(key)
    }

    /// Prefills one cold (cache-miss) prefix via the solo single-prefix path and commits it.
    pub fn prefill_cold_prefix(&mut self, prep: &PreparedRequest) -> Result<Arc<PrefixState>> {
        let vis_meta = if !prep.images.is_empty() {
            let vcfg = self.cfg.vision.as_ref().unwrap();
            Some(build_vision_batch_meta(
                &prep.images,
                vcfg.spatial_merge_size,
                vcfg.num_grid_per_side(),
            ))
        } else {
            None
        };

        let p_len = prep.prefix_ids.len();
        let Some((unit_off, units)) = self.prefix_cache.reserve(p_len) else {
            bail!(
                "prefix slab cannot reserve {} tokens ({:.1} MiB) while active group holds pins",
                p_len,
                self.prefix_cache.layout().bytes_for(p_len) as f64 / (1024.0 * 1024.0)
            );
        };
        let state = match self.prefill_prefix_into(
            unit_off,
            units,
            &prep.prefix_ids,
            &prep.mm_token_type_ids,
            vis_meta.as_ref(),
        ) {
            Ok(s) => s,
            Err(e) => {
                self.prefix_cache.cancel_reservation(unit_off);
                return Err(e);
            }
        };
        let arc = Arc::new(state);
        self.prefix_cache.commit(prep.cache_key, arc.clone());
        Ok(arc)
    }

    pub fn get_or_prefill_prefix(
        &mut self,
        prep: &PreparedRequest,
    ) -> Result<(Arc<PrefixState>, bool)> {
        if let Some(cached) = self.try_get_cached_prefix(&prep.cache_key) {
            return Ok((cached, true));
        }
        Ok((self.prefill_cold_prefix(prep)?, false))
    }

    /// Prefills a batch of distinct cold (cache-miss) prefixes in a single ragged GPU forward
    /// pass (or delegates to the untouched solo path when `preps.len() == 1`).
    ///
    /// Returns [`PrefillBatchOutcome::NeedSpace`] (with all partial reservations cancelled) if the
    /// prefix slab cannot simultaneously hold every prefix in the batch alongside currently pinned
    /// entries.
    pub fn prefill_cold_prefixes(
        &mut self,
        preps: &[&PreparedRequest],
    ) -> Result<PrefillBatchOutcome> {
        if preps.is_empty() {
            return Ok(PrefillBatchOutcome::Ready(Vec::new()));
        }
        if preps.len() == 1 {
            let p = preps[0];
            if !self.prefix_fits(&p.cache_key, p.prefix_ids.len()) {
                return Ok(PrefillBatchOutcome::NeedSpace);
            }
            return Ok(PrefillBatchOutcome::Ready(vec![
                self.prefill_cold_prefix(p)?,
            ]));
        }

        let num_prefixes = preps.len();
        let total_p: usize = preps.iter().map(|p| p.prefix_ids.len()).sum();
        let p_pad = align16(total_p);
        if p_pad > self.scratch.cap_tokens {
            bail!(
                "ragged prefix batch tokens {total_p} (padded {p_pad}) exceeds scratch capacity {}",
                self.scratch.cap_tokens
            );
        }
        if num_prefixes > self.scratch.max_branches {
            bail!(
                "ragged prefix batch count {num_prefixes} exceeds cap {}",
                self.scratch.max_branches
            );
        }
        if preps.iter().any(|p| p.prefix_ids.is_empty()) {
            bail!("ragged prefix batch requires non-empty prefixes");
        }

        let vis_metas: Vec<Option<VisionBatchMeta>> = preps
            .iter()
            .map(|prep| {
                if !prep.images.is_empty() {
                    let vcfg = self.cfg.vision.as_ref().unwrap();
                    Some(build_vision_batch_meta(
                        &prep.images,
                        vcfg.spatial_merge_size,
                        vcfg.num_grid_per_side(),
                    ))
                } else {
                    None
                }
            })
            .collect();

        // Reserve all disjoint spans up front; roll back cleanly if VRAM is tight.
        let mut reservations: Vec<(usize, usize, usize)> = Vec::with_capacity(num_prefixes);
        for prep in preps {
            let p_len = prep.prefix_ids.len();
            let Some((unit_off, units)) = self.prefix_cache.reserve(p_len) else {
                for &(off, _, _) in &reservations {
                    self.prefix_cache.cancel_reservation(off);
                }
                return Ok(PrefillBatchOutcome::NeedSpace);
            };
            reservations.push((unit_off, units, p_len));
        }

        let states = match self.prefill_prefixes_into(&reservations, preps, &vis_metas) {
            Ok(s) => s,
            Err(e) => {
                for &(off, _, _) in &reservations {
                    self.prefix_cache.cancel_reservation(off);
                }
                return Err(e);
            }
        };

        let mut arcs = Vec::with_capacity(num_prefixes);
        for (prep, state) in preps.iter().zip(states) {
            let arc = Arc::new(state);
            self.prefix_cache.commit(prep.cache_key, arc.clone());
            arcs.push(arc);
        }
        Ok(PrefillBatchOutcome::Ready(arcs))
    }

    /// Embeds token IDs into `self.scratch.hidden` (`[T, H]` bf16), handling both GPU-resident
    /// `embed_tokens` and CPU-pinned `embed_tokens` (used on 12 GB RTX 3060).
    fn embed_tokens_into_hidden(&mut self, token_ids: &[u32]) -> Result<()> {
        let t = token_ids.len();
        let h = self.cfg.text.hidden_size;
        let sc = &mut self.scratch;
        match &self.weights.embed_tokens {
            EmbedStorage::Gpu(table) => {
                cuda::write(&self.stream, token_ids, sc.token_ids_gpu.as_view_mut())?;
                cuda::mlp::embed_gather(
                    table.as_view(),
                    sc.token_ids_gpu.as_view(),
                    sc.hidden.as_view_mut(),
                    t,
                    h,
                    self.cfg.text.vocab_size,
                    &self.stream,
                )
                .context("embed_gather_bf16")?;
            }
            EmbedStorage::Cpu {
                table,
                vocab_size,
                hidden_size,
            } => {
                let row_elems = *hidden_size;
                let total_elems = t * row_elems;
                let pinned = sc
                    .pinned_embeds
                    .as_mut()
                    .context("pinned embedding staging not allocated")?;
                // The previous gather's copy out of this staging buffer must have finished.
                self.stream.synchronize()?;
                let dst = &mut pinned.as_mut_slice()?[..total_elems];
                let vmax = *vocab_size;
                for (i, &tid) in token_ids.iter().enumerate() {
                    let tid = tid as usize;
                    if tid >= vmax {
                        bail!("token id {tid} out of vocab range {vmax}");
                    }
                    table.read_bf16_at(
                        tid * row_elems,
                        &mut dst[i * row_elems..(i + 1) * row_elems],
                    )?;
                }
                let src = &pinned.as_slice()?[..total_elems];
                cuda::write(&self.stream, src, sc.hidden.as_view_mut())?;
            }
        }
        Ok(())
    }

    /// Runs a linear layer (`BF16`, `FP8 W8A8`, or `INT8 W8A8`) from bf16 activations `x` (BF16
    /// and INT8; INT8 quantizes them into `act` here, with the Hadamard rotation) or from `act`
    /// already quantized (FP8) into `y`. `m_cap` is the pre-padded row capacity (`align16(m)`)
    /// so cuBLASLt runs directly in-place with zero D2D pad/unpad copies.
    fn run_linear(
        cublas: &CublasContext,
        stream: &Stream,
        w: &LinearWeight,
        x: CudaView<bf16>,
        (act_q, act_scales): (&mut CudaSlice<u8>, &mut CudaSlice<f32>),
        mut y: CudaViewMut<bf16>,
        m: usize,
        m_cap: usize,
        label: &str,
    ) -> Result<()> {
        let (n, k) = (w.out_features, w.in_features);
        let gemm_ctx = || {
            format!(
                "GEMM in {label} (quant={}, M={m}, N={n}, K={k})",
                w.quant.name()
            )
        };
        match &w.data {
            LinearData::Bf16(wd) => cublas
                .gemm_bf16(x, wd.as_view(), y, m, n, k, stream)
                .with_context(gemm_ctx)?,
            LinearData::Quant { q, scales } => {
                if w.quant == QuantMode::Int8 {
                    // INT8 activations are Hadamard-rotated to match the weights (see quant.rs).
                    // Every producer writes the activation as bf16 in INT8 mode; quantize it here.
                    cuda::quant::hadamard_quantize_rows_int8(
                        x,
                        act_q.as_view_mut(),
                        act_scales.as_view_mut(),
                        m,
                        m_cap,
                        k,
                        stream,
                    )
                    .context("hadamard_quantize_activations")?;
                }
                cublas
                    .gemm_w8a8(
                        w.quant,
                        (act_q.as_view(), act_scales.as_view()),
                        (q.as_view(), scales.as_view()),
                        y.slice_mut(..),
                        m,
                        m_cap,
                        n,
                        k,
                        stream,
                    )
                    .with_context(gemm_ctx)?;
                debug_dump_linear(
                    stream,
                    label,
                    (act_q.as_view(), act_scales.as_view()),
                    y.as_view(),
                    (m, n, k),
                )?;
            }
        }
        Ok(())
    }

    /// FP8 mode quantizes some activations separately (fused kernels cover the rest); BF16 and
    /// INT8 need nothing here.
    fn quantize_activations(
        quant: QuantMode,
        x: CudaView<bf16>,
        (act_q, act_scales): (&mut CudaSlice<u8>, &mut CudaSlice<f32>),
        m: usize,
        m_pad: usize,
        k: usize,
        stream: &Stream,
    ) -> Result<()> {
        match quant {
            QuantMode::Fp8 => cuda::quant::quantize_tokens_fp8(
                x,
                act_q.as_view_mut(),
                act_scales.as_view_mut(),
                m,
                m_pad,
                k,
                stream,
            )
            .context("quantize_tokens_fp8"),
            QuantMode::Bf16 | QuantMode::Int8 => Ok(()),
        }
    }

    /// Block 0 Prefix Prefill: processes `prefix_ids` (+ optional vision features) through all
    /// 32 layers, writing the 24 GDN states and 8 FullAttn KV pairs directly into the reserved
    /// span `(unit_off, units)` of `self.prefix_cache` with zero runtime GPU allocations.
    fn prefill_prefix_into(
        &mut self,
        unit_off: usize,
        units: usize,
        prefix_ids: &[u32],
        mm_token_type_ids: &[i32],
        vis_meta: Option<&VisionBatchMeta>,
    ) -> Result<PrefixState> {
        let p_len = prefix_ids.len();
        let p_pad = align16(p_len);
        if p_pad > self.scratch.cap_tokens {
            bail!(
                "prefix length {p_len} (padded {p_pad}) exceeds pre-allocated scratch capacity {}",
                self.scratch.cap_tokens
            );
        }
        debug_dump_json(
            "prefix_meta",
            &serde_json::json!({ "prefix_ids": prefix_ids }),
        )?;
        DUMP_LINEAR_SEQ.store(0, std::sync::atomic::Ordering::Relaxed);

        // 1. Token embeddings
        self.embed_tokens_into_hidden(prefix_ids)?;

        // 2. Vision encoder + scatter into prefix embeddings (if multimodal), reusing `work_arena`
        //    and `normed` (both 100% idle before layer 0) with zero GPU allocations.
        let image_grids: &[[usize; 3]] = vis_meta.map(|m| m.grids.as_slice()).unwrap_or(&[]);
        if let Some(meta) = vis_meta {
            let vcfg = self.cfg.vision.as_ref().unwrap();
            let vw = self.weights.vision.as_ref().unwrap();
            let vsc = self
                .scratch
                .vision
                .as_mut()
                .context("vision scratch not pre-allocated")?;
            let out_h = self.cfg.text.hidden_size;
            encode_vision_batch(
                vcfg,
                vw,
                meta,
                &mut self.scratch.work_arena,
                vsc,
                self.scratch
                    .normed
                    .slice_mut(..meta.total_llm_tokens * out_h),
                &self.cublas,
                &self.stream,
            )?;
            let vis_positions: Vec<i32> = prefix_ids
                .iter()
                .enumerate()
                .filter_map(|(i, &tok)| {
                    if tok == self.cfg.image_token_id || tok == self.cfg.video_token_id {
                        Some(i as i32)
                    } else {
                        None
                    }
                })
                .collect();
            if vis_positions.len() != meta.total_llm_tokens {
                bail!(
                    "vision scatter mismatch: {} placeholder tokens vs {} merged vision tokens",
                    vis_positions.len(),
                    meta.total_llm_tokens
                );
            }
            let d_vis_pos = RowIndices::write_into(
                &self.stream,
                &mut vsc.d_scatter_pos,
                &vis_positions,
                p_len,
            )?;
            cuda::mlp::scatter_vision_embeds(
                self.scratch.hidden.as_view_mut(),
                self.scratch.normed.slice(..meta.total_llm_tokens * out_h),
                &d_vis_pos,
                vis_positions.len(),
                out_h,
                &self.stream,
            )
            .context("scatter_vision_embeds")?;
        }

        // 3. 3D M-RoPE positions for the prefix (written into pre-allocated scratch buffers)
        let merge_sz = self
            .cfg
            .vision
            .as_ref()
            .map(|v| v.spatial_merge_size)
            .unwrap_or(2);
        let (pos_t, pos_h, pos_w, rope_delta) =
            compute_prefix_mrope_positions(mm_token_type_ids, image_grids, merge_sz)?;
        debug_dump_json(
            "prefix_positions",
            &serde_json::json!({
                "mm_token_type_ids": mm_token_type_ids,
                "pos": [&pos_t, &pos_h, &pos_w],
                "rope_delta": rope_delta,
                "grids": image_grids,
            }),
        )?;
        if let Some(meta) = vis_meta
            && let Some(dir) = std::env::var_os("TUSK_DUMP_DIR")
        {
            let bytes: Vec<u8> = meta
                .pixel_values
                .iter()
                .flat_map(|v| v.to_le_bytes())
                .collect();
            std::fs::write(std::path::Path::new(&dir).join("pixel_values.bin"), bytes)?;
        }

        let h = self.cfg.text.hidden_size;
        let inter = self.cfg.text.intermediate_size;
        let eps = self.cfg.text.rms_norm_eps;
        let qh = self.cfg.text.num_attention_heads;
        let kvh = self.cfg.text.num_key_value_heads;
        let hd = self.cfg.text.head_dim;
        let rot_dim = self.cfg.text.rotary_dim();
        let [_, sec1, sec2] = self.cfg.text.rope_parameters.mrope_section;
        let rope_theta = self.cfg.text.rope_parameters.rope_theta;
        let is_causal = self.cfg.full_attention_mode == FullAttentionMode::Causal;

        let kd = self.cfg.text.gdn_key_dim();
        let vd = self.cfg.text.gdn_value_dim();
        let kh_gdn = self.cfg.text.linear_num_key_heads;
        let vh_gdn = self.cfg.text.linear_num_value_heads;
        let v_dim_head = self.cfg.text.linear_value_head_dim;

        let qmode = self.weights.quant_mode;
        // Fused kernels quantize activations for FP8; for BF16 and INT8 they write bf16 (INT8
        // quantizes with a Hadamard rotation in `run_linear`).
        let bf16_acts = qmode != QuantMode::Fp8;

        let st = &self.stream;
        let cb = &self.cublas;
        let sc = &mut self.scratch;
        let pool = &mut self.prefix_cache;

        cuda::write(st, &pos_t, sc.d_pos_t.as_view_mut())?;
        cuda::write(st, &pos_h, sc.d_pos_h.as_view_mut())?;
        cuda::write(st, &pos_w, sc.d_pos_w.as_view_mut())?;
        let cu_prefix_view = SeqLens::write_into(st, &mut sc.d_cu_prefix, &[0i32, p_len as i32])?;

        // Fused quantized output of the norm / SwiGLU kernels (FP8 only; see `bf16_acts`).
        macro_rules! qout {
            () => {
                (!bf16_acts).then(|| cuda::norm::QuantOut {
                    mode: qmode,
                    q: sc.act_q.as_view_mut(),
                    scales: sc.act_scales.as_view_mut(),
                })
            };
        }
        macro_rules! act {
            () => {
                (&mut sc.act_q, &mut sc.act_scales)
            };
        }

        let mut gdn_idx = 0usize;
        let mut full_idx = 0usize;

        // 4. Decoder layers (32 for elephant-1)
        for (li, layer) in self.weights.layers.iter().enumerate() {
            // Fused residual add of previous layer's MLP down_proj (li > 0) + input RMSNorm + quant!
            let need_bf16_norm = matches!(layer.mixer, TokenMixerWeights::Gdn(_)) || bf16_acts;
            cuda::norm::rmsnorm_zc_fused(
                sc.hidden.as_view_mut(),
                (li > 0).then(|| sc.mixer_out.as_view()),
                layer.input_layernorm_w.as_view(),
                need_bf16_norm.then(|| sc.normed.as_view_mut()),
                qout!(),
                p_len,
                p_pad,
                h,
                eps,
                st,
            )
            .context("prefix.input_layernorm")?;
            debug_dump_bf16(
                st,
                sc.hidden.as_view(),
                p_len,
                h,
                &format!("prefix_L{li:02}"),
            )?;

            match &layer.mixer {
                TokenMixerWeights::Gdn(gdn) => {
                    // Fused qkvz_proj [P, 12288]
                    Self::run_linear(
                        cb,
                        st,
                        &gdn.qkvz_proj,
                        sc.normed.as_view(),
                        act!(),
                        sc.work_arena.slice_mut(sc.gdn_qkvz.range()),
                        p_len,
                        p_pad,
                        "prefix.gdn.qkvz_proj",
                    )?;
                    // Fused batch-invariant BF16 gate projections: in_proj_a [P, 32] & in_proj_b [P, 32]
                    {
                        let (_, mut tail) = sc.work_arena.split_at_mut(sc.gdn_a.off);
                        let (mut a_buf, mut b_buf) = tail.split_at_mut(sc.gdn_b.off - sc.gdn_a.off);
                        cuda::gdn::gdn_ab_proj(
                            sc.normed.as_view(),
                            gdn.in_proj_a.as_view(),
                            gdn.in_proj_b.as_view(),
                            a_buf.slice_mut(..sc.gdn_a.len),
                            b_buf.slice_mut(..sc.gdn_b.len),
                            p_len,
                            vh_gdn,
                            h,
                            st,
                        )
                        .context("prefix.gdn.ab_proj")?;
                    }

                    // Write prefix conv state [conv_dim, 3] bf16 directly into the pre-allocated slab.
                    {
                        let conv_range = pool.gdn_conv_range(unit_off, gdn_idx);
                        let mut slab_bf16 = pool.slab_mut_bf16()?;
                        let (qkvz, mut rest) = sc.work_arena.split_at_mut(sc.gdn_q.off);
                        let (mut q, mut rest) = rest.split_at_mut(sc.gdn_k.off - sc.gdn_q.off);
                        let (mut k, mut rest) = rest.split_at_mut(sc.gdn_v.off - sc.gdn_k.off);
                        let (mut v, mut rest) = rest.split_at_mut(sc.gdn_z.off - sc.gdn_v.off);
                        cuda::gdn::gdn_conv1d_prefix(
                            qkvz.slice(..sc.gdn_qkvz.len),
                            gdn.conv1d_w.as_view(),
                            Some(slab_bf16.slice_mut(conv_range)),
                            cuda::gdn::ConvOut {
                                q: q.slice_mut(..sc.gdn_q.len),
                                k: k.slice_mut(..sc.gdn_k.len),
                                v: v.slice_mut(..sc.gdn_v.len),
                                z: rest.slice_mut(..sc.gdn_z.len),
                            },
                            p_len,
                            kd,
                            vd,
                            st,
                        )
                        .context("prefix.gdn_conv1d")?;
                    }
                    // Write prefix recurrent state [vh, 128, 128] fp32 directly into the slab.
                    {
                        let rec_range = pool.gdn_rec_range(unit_off, gdn_idx);
                        let mut slab_f32 = pool.slab_mut_f32()?;
                        let (mut core_area, tail) = sc.work_arena.split_at_mut(sc.gdn_q.off);
                        let tail = tail.into_view();
                        let base = sc.gdn_q.off;
                        let r_tail = |r: Region| tail.slice(r.off - base..r.off - base + r.len);
                        cuda::gdn::gdn_recurrence(
                            cuda::gdn::RecurrenceIn {
                                q: r_tail(sc.gdn_q),
                                k: r_tail(sc.gdn_k),
                                v: r_tail(sc.gdn_v),
                                a_proj: r_tail(sc.gdn_a),
                                b_proj: r_tail(sc.gdn_b),
                                a_log: gdn.a_log.as_view(),
                                dt_bias: gdn.dt_bias.as_view(),
                            },
                            &cu_prefix_view,
                            None,
                            cuda::gdn::RecurrenceFinalState::Contiguous(
                                slab_f32.slice_mut(rec_range),
                            ),
                            core_area.slice_mut(..sc.gdn_core.len),
                            kh_gdn,
                            vh_gdn,
                            st,
                        )
                        .context("prefix.gdn_recurrence")?;
                    }
                    cuda::norm::rmsnorm_gated_quant(
                        sc.work_arena.slice(sc.gdn_core.range()),
                        sc.work_arena.slice(sc.gdn_z.range()),
                        gdn.norm_w.as_view(),
                        (bf16_acts || vd > 6144).then(|| sc.normed.as_view_mut()),
                        qout!(),
                        p_len,
                        p_pad,
                        vh_gdn,
                        v_dim_head,
                        eps,
                        st,
                    )
                    .context("prefix.gdn_rmsnorm_gated")?;

                    Self::run_linear(
                        cb,
                        st,
                        &gdn.out_proj,
                        sc.normed.as_view(),
                        act!(),
                        sc.mixer_out.as_view_mut(),
                        p_len,
                        p_pad,
                        "prefix.gdn.out_proj",
                    )?;

                    gdn_idx += 1;
                }
                TokenMixerWeights::FullAttn(attn) => {
                    Self::run_linear(
                        cb,
                        st,
                        &attn.qkv_proj,
                        sc.normed.as_view(),
                        act!(),
                        sc.work_arena.slice_mut(sc.attn_qkv_raw.range()),
                        p_len,
                        p_pad,
                        "prefix.attn.qkv_proj",
                    )?;

                    // Write head-major KV cache [kvh, P, 256] bf16 directly into the slab.
                    {
                        let (k_range, v_range) = pool.full_kv_ranges(unit_off, p_len, full_idx);
                        let mut slab_bf16 = pool.slab_mut_bf16()?;
                        let (_, mut kv_tail) = slab_bf16.split_at_mut(k_range.start);
                        let (mut k_mut, mut v_rest) =
                            kv_tail.split_at_mut(v_range.start - k_range.start);
                        let (raw, mut rest) = sc.work_arena.split_at_mut(sc.attn_q.off);
                        let (mut q, mut rest) = rest.split_at_mut(sc.attn_gate.off - sc.attn_q.off);
                        cuda::rope::attn_qkv_prep(
                            &cuda::rope::QkvPrepShape {
                                t: p_len,
                                num_q_heads: qh,
                                num_kv_heads: kvh,
                                head_dim: hd,
                                rotary_dim: rot_dim,
                                sec1: sec1 as i32,
                                sec2: sec2 as i32,
                                rope_theta,
                                eps,
                                kv_head_major: true, // head-major prefix cache!
                            },
                            raw.slice(..sc.attn_qkv_raw.len),
                            attn.q_norm_w.as_view(),
                            attn.k_norm_w.as_view(),
                            (
                                sc.d_pos_t.slice(..p_len),
                                sc.d_pos_h.slice(..p_len),
                                sc.d_pos_w.slice(..p_len),
                            ),
                            q.slice_mut(..sc.attn_q.len),
                            rest.slice_mut(..sc.attn_gate.len),
                            k_mut.slice_mut(..k_range.len()),
                            v_rest.slice_mut(..v_range.len()),
                            st,
                        )
                        .context("prefix.attn_qkv_prep")?;
                    }
                    {
                        let k_view = pool.full_k_view_at(unit_off, p_len, full_idx)?;
                        let v_view = pool.full_v_view_at(unit_off, p_len, full_idx)?;
                        let (mut out_area, tail) = sc.work_arena.split_at_mut(sc.attn_q.off);
                        let tail = tail.into_view();
                        let base = sc.attn_q.off;
                        let r_tail = |r: Region| tail.slice(r.off - base..r.off - base + r.len);
                        cuda::attention::attn_prefill_d256(
                            r_tail(sc.attn_q),
                            r_tail(sc.attn_gate),
                            k_view,
                            v_view,
                            out_area.slice_mut(..sc.attn_out.len),
                            p_len,
                            qh,
                            kvh,
                            is_causal,
                            st,
                        )
                        .context("prefix.attn_prefill")?;
                    }

                    Self::quantize_activations(
                        qmode,
                        sc.work_arena.slice(sc.attn_out.range()),
                        act!(),
                        p_len,
                        p_pad,
                        qh * hd,
                        st,
                    )?;
                    Self::run_linear(
                        cb,
                        st,
                        &attn.o_proj,
                        sc.work_arena.slice(sc.attn_out.range()),
                        act!(),
                        sc.mixer_out.as_view_mut(),
                        p_len,
                        p_pad,
                        "prefix.attn.o_proj",
                    )?;

                    full_idx += 1;
                }
            }

            // Fused residual += mixer_out + post_attention_layernorm + dynamic quant -> gate_up_proj
            cuda::norm::rmsnorm_zc_fused(
                sc.hidden.as_view_mut(),
                Some(sc.mixer_out.as_view()),
                layer.post_attention_layernorm_w.as_view(),
                bf16_acts.then(|| sc.normed.as_view_mut()),
                qout!(),
                p_len,
                p_pad,
                h,
                eps,
                st,
            )
            .context("prefix.post_attention_layernorm")?;

            Self::run_linear(
                cb,
                st,
                &layer.gate_up_proj,
                sc.normed.as_view(),
                act!(),
                sc.work_arena.slice_mut(sc.mlp_gate_up.range()),
                p_len,
                p_pad,
                "prefix.mlp.gate_up",
            )?;

            {
                let (gate_up, mut mid) = sc.work_arena.split_at_mut(sc.mlp_mid.off);
                cuda::mlp::swiglu_quant(
                    gate_up.slice(..sc.mlp_gate_up.len),
                    bf16_acts.then(|| mid.slice_mut(..sc.mlp_mid.len)),
                    qout!(),
                    p_len,
                    p_pad,
                    inter,
                    st,
                )
                .context("prefix.mlp.swiglu")?;
            }

            // down_proj writes into mixer_out, which is fused as `delta` into next layer's input_layernorm!
            Self::run_linear(
                cb,
                st,
                &layer.down_proj,
                sc.work_arena.slice(sc.mlp_mid.range()),
                act!(),
                sc.mixer_out.as_view_mut(),
                p_len,
                p_pad,
                "prefix.mlp.down",
            )?;
        }

        Ok(PrefixState {
            prefix_len: p_len,
            rope_delta,
            unit_off,
            units,
        })
    }

    /// Block 0 Ragged Multi-Prefix Prefill: processes `B >= 2` distinct cold prefixes packed back
    /// to back through all decoder layers in ONE forward pass, writing each prefix's GDN conv/
    /// recurrent states and head-major FullAttn KV pairs directly into its reserved slab span with
    /// zero runtime GPU allocations.
    fn prefill_prefixes_into(
        &mut self,
        reservations: &[(usize, usize, usize)],
        preps: &[&PreparedRequest],
        vis_metas: &[Option<VisionBatchMeta>],
    ) -> Result<Vec<PrefixState>> {
        let num_prefixes = preps.len();
        let total_p: usize = preps.iter().map(|p| p.prefix_ids.len()).sum();
        let p_pad = align16(total_p);
        if p_pad > self.scratch.cap_tokens {
            bail!(
                "ragged prefix total {total_p} (padded {p_pad}) exceeds scratch capacity {}",
                self.scratch.cap_tokens
            );
        }

        // 1. Concatenate token IDs and build ragged index arrays.
        let mut all_ids = Vec::with_capacity(total_p);
        let mut cu_seqlens = Vec::with_capacity(num_prefixes + 1);
        let mut token_to_branch = Vec::with_capacity(total_p);
        let mut prefix_lens = Vec::with_capacity(num_prefixes);
        cu_seqlens.push(0i32);
        for (bi, prep) in preps.iter().enumerate() {
            let p_len = prep.prefix_ids.len();
            all_ids.extend_from_slice(&prep.prefix_ids);
            token_to_branch.resize(token_to_branch.len() + p_len, bi as i32);
            prefix_lens.push(p_len as i32);
            cu_seqlens.push(*cu_seqlens.last().unwrap() + p_len as i32);
        }

        // 2. Token embeddings for all packed prefixes in one shot.
        self.embed_tokens_into_hidden(&all_ids)?;

        // 3. Per-prefix vision encoder + scatter into `hidden[p_start..p_end]` (if multimodal),
        //    reusing `work_arena` and `normed` sequentially per prefix before layer 0.
        let out_h = self.cfg.text.hidden_size;
        for (bi, (prep, vis_meta)) in preps.iter().zip(vis_metas.iter()).enumerate() {
            let Some(meta) = vis_meta.as_ref() else {
                continue;
            };
            let vcfg = self.cfg.vision.as_ref().unwrap();
            let vw = self.weights.vision.as_ref().unwrap();
            let vsc = self
                .scratch
                .vision
                .as_mut()
                .context("vision scratch not pre-allocated")?;
            encode_vision_batch(
                vcfg,
                vw,
                meta,
                &mut self.scratch.work_arena,
                vsc,
                self.scratch
                    .normed
                    .slice_mut(..meta.total_llm_tokens * out_h),
                &self.cublas,
                &self.stream,
            )?;
            let p_start = cu_seqlens[bi];
            let vis_positions: Vec<i32> = prep
                .prefix_ids
                .iter()
                .enumerate()
                .filter_map(|(i, &tok)| {
                    if tok == self.cfg.image_token_id || tok == self.cfg.video_token_id {
                        Some(p_start + i as i32)
                    } else {
                        None
                    }
                })
                .collect();
            if vis_positions.len() != meta.total_llm_tokens {
                bail!(
                    "vision scatter mismatch: {} placeholder tokens vs {} merged vision tokens",
                    vis_positions.len(),
                    meta.total_llm_tokens
                );
            }
            let d_vis_pos = RowIndices::write_into(
                &self.stream,
                &mut vsc.d_scatter_pos,
                &vis_positions,
                total_p,
            )?;
            cuda::mlp::scatter_vision_embeds(
                self.scratch.hidden.as_view_mut(),
                self.scratch.normed.slice(..meta.total_llm_tokens * out_h),
                &d_vis_pos,
                vis_positions.len(),
                out_h,
                &self.stream,
            )
            .context("ragged_prefix.scatter_vision_embeds")?;
        }

        // 4. Concatenated 3D M-RoPE positions (each prefix independent) + per-prefix rope_delta.
        let merge_sz = self
            .cfg
            .vision
            .as_ref()
            .map(|v| v.spatial_merge_size)
            .unwrap_or(2);
        let mut pos_t = Vec::with_capacity(total_p);
        let mut pos_h = Vec::with_capacity(total_p);
        let mut pos_w = Vec::with_capacity(total_p);
        let mut rope_deltas = Vec::with_capacity(num_prefixes);
        for (prep, vis_meta) in preps.iter().zip(vis_metas.iter()) {
            let grids: &[[usize; 3]] = vis_meta.as_ref().map(|m| m.grids.as_slice()).unwrap_or(&[]);
            let (pt, ph, pw, delta) =
                compute_prefix_mrope_positions(&prep.mm_token_type_ids, grids, merge_sz)?;
            pos_t.extend_from_slice(&pt);
            pos_h.extend_from_slice(&ph);
            pos_w.extend_from_slice(&pw);
            rope_deltas.push(delta);
        }

        let h = self.cfg.text.hidden_size;
        let inter = self.cfg.text.intermediate_size;
        let eps = self.cfg.text.rms_norm_eps;
        let qh = self.cfg.text.num_attention_heads;
        let kvh = self.cfg.text.num_key_value_heads;
        let hd = self.cfg.text.head_dim;
        let rot_dim = self.cfg.text.rotary_dim();
        let [_, sec1, sec2] = self.cfg.text.rope_parameters.mrope_section;
        let rope_theta = self.cfg.text.rope_parameters.rope_theta;
        let is_causal = self.cfg.full_attention_mode == FullAttentionMode::Causal;

        let kd = self.cfg.text.gdn_key_dim();
        let vd = self.cfg.text.gdn_value_dim();
        let kh_gdn = self.cfg.text.linear_num_key_heads;
        let vh_gdn = self.cfg.text.linear_num_value_heads;
        let v_dim_head = self.cfg.text.linear_value_head_dim;

        let qmode = self.weights.quant_mode;
        let bf16_acts = qmode != QuantMode::Fp8;

        let st = &self.stream;
        let cb = &self.cublas;
        let sc = &mut self.scratch;
        let pool = &mut self.prefix_cache;

        cuda::write(st, &pos_t, sc.d_pos_t.as_view_mut())?;
        cuda::write(st, &pos_h, sc.d_pos_h.as_view_mut())?;
        cuda::write(st, &pos_w, sc.d_pos_w.as_view_mut())?;
        let d_cu = SeqLens::write_into(st, &mut sc.d_cu, &cu_seqlens)?;
        let d_tok2br =
            TokToBranch::write_into(st, &mut sc.d_tok2br, &cu_seqlens, &token_to_branch)?;
        let d_prefix_lens = PrefixLens::write_into(st, &mut sc.d_prefix_lens, &prefix_lens)?;

        // Pack all per-layer destination slab pointers into ONE H2D transfer (exclusively
        // borrowing `pool` for the duration of the 32-layer loop).
        let (packed_ptrs, slots) =
            pool.pack_reserved_ptrs(reservations, &d_prefix_lens, st, &mut sc.d_ptr_table)?;

        macro_rules! qout {
            () => {
                (!bf16_acts).then(|| cuda::norm::QuantOut {
                    mode: qmode,
                    q: sc.act_q.as_view_mut(),
                    scales: sc.act_scales.as_view_mut(),
                })
            };
        }
        macro_rules! act {
            () => {
                (&mut sc.act_q, &mut sc.act_scales)
            };
        }

        let mut gdn_idx = 0usize;
        let mut full_idx = 0usize;

        for (li, layer) in self.weights.layers.iter().enumerate() {
            let need_bf16_norm = matches!(layer.mixer, TokenMixerWeights::Gdn(_)) || bf16_acts;
            cuda::norm::rmsnorm_zc_fused(
                sc.hidden.as_view_mut(),
                (li > 0).then(|| sc.mixer_out.as_view()),
                layer.input_layernorm_w.as_view(),
                need_bf16_norm.then(|| sc.normed.as_view_mut()),
                qout!(),
                total_p,
                p_pad,
                h,
                eps,
                st,
            )
            .context("ragged_prefix.input_layernorm")?;

            match &layer.mixer {
                TokenMixerWeights::Gdn(gdn) => {
                    Self::run_linear(
                        cb,
                        st,
                        &gdn.qkvz_proj,
                        sc.normed.as_view(),
                        act!(),
                        sc.work_arena.slice_mut(sc.gdn_qkvz.range()),
                        total_p,
                        p_pad,
                        "ragged_prefix.gdn.qkvz_proj",
                    )?;
                    {
                        let (_, mut tail) = sc.work_arena.split_at_mut(sc.gdn_a.off);
                        let (mut a_buf, mut b_buf) = tail.split_at_mut(sc.gdn_b.off - sc.gdn_a.off);
                        cuda::gdn::gdn_ab_proj(
                            sc.normed.as_view(),
                            gdn.in_proj_a.as_view(),
                            gdn.in_proj_b.as_view(),
                            a_buf.slice_mut(..sc.gdn_a.len),
                            b_buf.slice_mut(..sc.gdn_b.len),
                            total_p,
                            vh_gdn,
                            h,
                            st,
                        )
                        .context("ragged_prefix.gdn.ab_proj")?;
                    }
                    {
                        let (qkvz, mut rest) = sc.work_arena.split_at_mut(sc.gdn_q.off);
                        let (mut q, mut rest) = rest.split_at_mut(sc.gdn_k.off - sc.gdn_q.off);
                        let (mut k, mut rest) = rest.split_at_mut(sc.gdn_v.off - sc.gdn_k.off);
                        let (mut v, mut rest) = rest.split_at_mut(sc.gdn_z.off - sc.gdn_v.off);
                        cuda::gdn::gdn_conv1d_prefix_ragged(
                            qkvz.slice(..sc.gdn_qkvz.len),
                            gdn.conv1d_w.as_view(),
                            &d_cu,
                            &d_tok2br,
                            packed_ptrs.get(slots.conv_slots[gdn_idx]),
                            cuda::gdn::ConvOut {
                                q: q.slice_mut(..sc.gdn_q.len),
                                k: k.slice_mut(..sc.gdn_k.len),
                                v: v.slice_mut(..sc.gdn_v.len),
                                z: rest.slice_mut(..sc.gdn_z.len),
                            },
                            kd,
                            vd,
                            st,
                        )
                        .context("ragged_prefix.gdn_conv1d")?;
                    }
                    {
                        let (mut core_area, tail) = sc.work_arena.split_at_mut(sc.gdn_q.off);
                        let tail = tail.into_view();
                        let base = sc.gdn_q.off;
                        let r_tail = |r: Region| tail.slice(r.off - base..r.off - base + r.len);
                        cuda::gdn::gdn_recurrence(
                            cuda::gdn::RecurrenceIn {
                                q: r_tail(sc.gdn_q),
                                k: r_tail(sc.gdn_k),
                                v: r_tail(sc.gdn_v),
                                a_proj: r_tail(sc.gdn_a),
                                b_proj: r_tail(sc.gdn_b),
                                a_log: gdn.a_log.as_view(),
                                dt_bias: gdn.dt_bias.as_view(),
                            },
                            &d_cu,
                            None,
                            cuda::gdn::RecurrenceFinalState::Scattered(
                                packed_ptrs.get(slots.rec_slots[gdn_idx]),
                            ),
                            core_area.slice_mut(..sc.gdn_core.len),
                            kh_gdn,
                            vh_gdn,
                            st,
                        )
                        .context("ragged_prefix.gdn_recurrence")?;
                    }
                    cuda::norm::rmsnorm_gated_quant(
                        sc.work_arena.slice(sc.gdn_core.range()),
                        sc.work_arena.slice(sc.gdn_z.range()),
                        gdn.norm_w.as_view(),
                        (bf16_acts || vd > 6144).then(|| sc.normed.as_view_mut()),
                        qout!(),
                        total_p,
                        p_pad,
                        vh_gdn,
                        v_dim_head,
                        eps,
                        st,
                    )
                    .context("ragged_prefix.gdn_rmsnorm_gated")?;

                    Self::run_linear(
                        cb,
                        st,
                        &gdn.out_proj,
                        sc.normed.as_view(),
                        act!(),
                        sc.mixer_out.as_view_mut(),
                        total_p,
                        p_pad,
                        "ragged_prefix.gdn.out_proj",
                    )?;
                    gdn_idx += 1;
                }
                TokenMixerWeights::FullAttn(attn) => {
                    Self::run_linear(
                        cb,
                        st,
                        &attn.qkv_proj,
                        sc.normed.as_view(),
                        act!(),
                        sc.work_arena.slice_mut(sc.attn_qkv_raw.range()),
                        total_p,
                        p_pad,
                        "ragged_prefix.attn.qkv_proj",
                    )?;
                    {
                        let (raw, mut rest) = sc.work_arena.split_at_mut(sc.attn_q.off);
                        let (mut q, mut rest) = rest.split_at_mut(sc.attn_gate.off - sc.attn_q.off);
                        cuda::rope::attn_qkv_prep_ragged(
                            &cuda::rope::QkvPrepShape {
                                t: total_p,
                                num_q_heads: qh,
                                num_kv_heads: kvh,
                                head_dim: hd,
                                rotary_dim: rot_dim,
                                sec1: sec1 as i32,
                                sec2: sec2 as i32,
                                rope_theta,
                                eps,
                                kv_head_major: true,
                            },
                            raw.slice(..sc.attn_qkv_raw.len),
                            attn.q_norm_w.as_view(),
                            attn.k_norm_w.as_view(),
                            (
                                sc.d_pos_t.slice(..total_p),
                                sc.d_pos_h.slice(..total_p),
                                sc.d_pos_w.slice(..total_p),
                            ),
                            &d_cu,
                            &d_tok2br,
                            q.slice_mut(..sc.attn_q.len),
                            rest.slice_mut(..sc.attn_gate.len),
                            packed_ptrs.get(slots.k_slots[full_idx]),
                            packed_ptrs.get(slots.v_slots[full_idx]),
                            st,
                        )
                        .context("ragged_prefix.attn_qkv_prep")?;
                    }
                    {
                        let (mut out_area, tail) = sc.work_arena.split_at_mut(sc.attn_q.off);
                        let tail = tail.into_view();
                        let base = sc.attn_q.off;
                        let r_tail = |r: Region| tail.slice(r.off - base..r.off - base + r.len);
                        cuda::attention::attn_prefill_d256_ragged(
                            r_tail(sc.attn_q),
                            r_tail(sc.attn_gate),
                            &d_cu,
                            packed_ptrs.get(slots.k_slots[full_idx]),
                            packed_ptrs.get(slots.v_slots[full_idx]),
                            out_area.slice_mut(..sc.attn_out.len),
                            qh,
                            kvh,
                            is_causal,
                            st,
                        )
                        .context("ragged_prefix.attn_prefill")?;
                    }
                    Self::quantize_activations(
                        qmode,
                        sc.work_arena.slice(sc.attn_out.range()),
                        act!(),
                        total_p,
                        p_pad,
                        qh * hd,
                        st,
                    )?;
                    Self::run_linear(
                        cb,
                        st,
                        &attn.o_proj,
                        sc.work_arena.slice(sc.attn_out.range()),
                        act!(),
                        sc.mixer_out.as_view_mut(),
                        total_p,
                        p_pad,
                        "ragged_prefix.attn.o_proj",
                    )?;
                    full_idx += 1;
                }
            }

            cuda::norm::rmsnorm_zc_fused(
                sc.hidden.as_view_mut(),
                Some(sc.mixer_out.as_view()),
                layer.post_attention_layernorm_w.as_view(),
                bf16_acts.then(|| sc.normed.as_view_mut()),
                qout!(),
                total_p,
                p_pad,
                h,
                eps,
                st,
            )
            .context("ragged_prefix.post_attention_layernorm")?;

            Self::run_linear(
                cb,
                st,
                &layer.gate_up_proj,
                sc.normed.as_view(),
                act!(),
                sc.work_arena.slice_mut(sc.mlp_gate_up.range()),
                total_p,
                p_pad,
                "ragged_prefix.mlp.gate_up",
            )?;

            {
                let (gate_up, mut mid) = sc.work_arena.split_at_mut(sc.mlp_mid.off);
                cuda::mlp::swiglu_quant(
                    gate_up.slice(..sc.mlp_gate_up.len),
                    bf16_acts.then(|| mid.slice_mut(..sc.mlp_mid.len)),
                    qout!(),
                    total_p,
                    p_pad,
                    inter,
                    st,
                )
                .context("ragged_prefix.mlp.swiglu")?;
            }

            Self::run_linear(
                cb,
                st,
                &layer.down_proj,
                sc.work_arena.slice(sc.mlp_mid.range()),
                act!(),
                sc.mixer_out.as_view_mut(),
                total_p,
                p_pad,
                "ragged_prefix.mlp.down",
            )?;
        }

        let mut states = Vec::with_capacity(num_prefixes);
        for (&(unit_off, units, p_len), &rope_delta) in reservations.iter().zip(rope_deltas.iter())
        {
            states.push(PrefixState {
                prefix_len: p_len,
                rope_delta,
                unit_off,
                units,
            });
        }
        Ok(states)
    }

    /// Block 1 Zero-Copy Ragged Multi-Branch Suffix Forward:
    /// Packs ALL branches (even from different requests with different `PrefixState`s!) into one
    /// unpadded ragged sequence, shares prefix KV and GDN states read-only with ZERO copies,
    /// gathers the final readout hidden state `h[end_b]` in fp32, and multiplies by 4 MiB `slot_w`.
    pub fn run_suffixes_batch(
        &mut self,
        branches: &[SuffixBranch],
        return_hidden_f32: bool,
    ) -> Result<BranchOutputs> {
        if branches.is_empty() {
            return Ok((Vec::new(), None));
        }

        let num_branches = branches.len();
        let total_t: usize = branches.iter().map(|b| b.suffix_ids.len()).sum();
        let t_pad = align16(total_t);
        if t_pad > self.scratch.cap_tokens {
            bail!(
                "suffix batch tokens {total_t} (padded {t_pad}) exceeds pre-allocated scratch \
                 capacity {}",
                self.scratch.cap_tokens
            );
        }
        if num_branches > self.scratch.max_branches {
            bail!(
                "suffix batch branch count {num_branches} exceeds pre-allocated cap {}",
                self.scratch.max_branches
            );
        }
        let h = self.cfg.text.hidden_size;
        let n_slots_all = self.tokenizer.slot_ids.len();
        let n_full = self.cfg.text.num_full_attention_layers();
        let n_gdn = self.cfg.text.num_linear_attention_layers();
        let n_ptr_tables = 2 * n_full + 2 * n_gdn;

        let mut all_ids = Vec::with_capacity(total_t);
        let mut cu_seqlens = Vec::with_capacity(num_branches + 1);
        let mut token_to_branch = Vec::with_capacity(total_t);
        let mut prefix_lens = Vec::with_capacity(num_branches);
        let mut end_indices = Vec::with_capacity(num_branches);
        let mut pos_1d = Vec::with_capacity(total_t);

        cu_seqlens.push(0i32);
        for (bi, br) in branches.iter().enumerate() {
            let p_len = br.prefix.prefix_len as i32;
            let delta = br.prefix.rope_delta;
            prefix_lens.push(p_len);
            for (loc, &tid) in br.suffix_ids.iter().enumerate() {
                all_ids.push(tid);
                token_to_branch.push(bi as i32);
                pos_1d.push(p_len + (loc as i32) + delta);
            }
            let next_end = *cu_seqlens.last().unwrap() + br.suffix_ids.len() as i32;
            end_indices.push(next_end - 1);
            cu_seqlens.push(next_end);
        }

        self.embed_tokens_into_hidden(&all_ids)?;

        let inter = self.cfg.text.intermediate_size;
        let eps = self.cfg.text.rms_norm_eps;
        let qh = self.cfg.text.num_attention_heads;
        let kvh = self.cfg.text.num_key_value_heads;
        let hd = self.cfg.text.head_dim;
        let rot_dim = self.cfg.text.rotary_dim();
        let [_, sec1, sec2] = self.cfg.text.rope_parameters.mrope_section;
        let rope_theta = self.cfg.text.rope_parameters.rope_theta;
        let is_causal = self.cfg.full_attention_mode == FullAttentionMode::Causal;

        let kd = self.cfg.text.gdn_key_dim();
        let vd = self.cfg.text.gdn_value_dim();
        let cd = self.cfg.text.gdn_conv_dim();
        let kh_gdn = self.cfg.text.linear_num_key_heads;
        let vh_gdn = self.cfg.text.linear_num_value_heads;
        let v_dim_head = self.cfg.text.linear_value_head_dim;

        let st = &self.stream;
        let cb = &self.cublas;
        let sc = &mut self.scratch;
        let pool = &self.prefix_cache;
        let d_cu = SeqLens::write_into(st, &mut sc.d_cu, &cu_seqlens)?;
        let d_tok2br =
            TokToBranch::write_into(st, &mut sc.d_tok2br, &cu_seqlens, &token_to_branch)?;
        let d_prefix_lens = PrefixLens::write_into(st, &mut sc.d_prefix_lens, &prefix_lens)?;
        cuda::write(st, &pos_1d, sc.d_pos.as_view_mut())?;
        let d_ends = RowIndices::write_into(st, &mut sc.d_ends, &end_indices, total_t)?;

        // Pack all per-layer pointer tables into ONE contiguous H2D transfer (zero allocations!)
        let mut packer = PtrPacker::with_capacity(n_ptr_tables * num_branches);
        let k_slots: Vec<_> = (0..n_full)
            .map(|fl| {
                let views: Vec<_> = branches
                    .iter()
                    .map(|br| pool.full_k_view(&br.prefix, fl))
                    .collect::<Result<_>>()?;
                packer.push_scaled(views, &d_prefix_lens, kvh * hd)
            })
            .collect::<Result<_>>()?;
        let v_slots: Vec<_> = (0..n_full)
            .map(|fl| {
                let views: Vec<_> = branches
                    .iter()
                    .map(|br| pool.full_v_view(&br.prefix, fl))
                    .collect::<Result<_>>()?;
                packer.push_scaled(views, &d_prefix_lens, kvh * hd)
            })
            .collect::<Result<_>>()?;
        let rec_slots: Vec<_> = (0..n_gdn)
            .map(|gl| {
                let views: Vec<_> = branches
                    .iter()
                    .map(|br| pool.gdn_recurrent_view(&br.prefix, gl))
                    .collect::<Result<_>>()?;
                packer.push_fixed(views, vh_gdn * 128 * 128)
            })
            .collect::<Result<_>>()?;
        let conv_slots: Vec<_> = (0..n_gdn)
            .map(|gl| {
                let views: Vec<_> = branches
                    .iter()
                    .map(|br| pool.gdn_conv_view(&br.prefix, gl))
                    .collect::<Result<_>>()?;
                packer.push_fixed(views, cd * 3)
            })
            .collect::<Result<_>>()?;
        let packed_ptrs = packer.write_into(st, &mut sc.d_ptr_table)?;

        let qmode = self.weights.quant_mode;
        // Fused kernels quantize activations for FP8; for BF16 and INT8 they write bf16 (INT8
        // quantizes with a Hadamard rotation in `run_linear`).
        let bf16_acts = qmode != QuantMode::Fp8;
        macro_rules! qout {
            () => {
                (!bf16_acts).then(|| cuda::norm::QuantOut {
                    mode: qmode,
                    q: sc.act_q.as_view_mut(),
                    scales: sc.act_scales.as_view_mut(),
                })
            };
        }
        macro_rules! act {
            () => {
                (&mut sc.act_q, &mut sc.act_scales)
            };
        }

        let mut gdn_idx = 0usize;
        let mut full_idx = 0usize;

        for (li, layer) in self.weights.layers.iter().enumerate() {
            // Fused residual add of previous layer's MLP down_proj (li > 0) + input RMSNorm + quant!
            let need_bf16_norm = matches!(layer.mixer, TokenMixerWeights::Gdn(_)) || bf16_acts;
            cuda::norm::rmsnorm_zc_fused(
                sc.hidden.as_view_mut(),
                (li > 0).then(|| sc.mixer_out.as_view()),
                layer.input_layernorm_w.as_view(),
                need_bf16_norm.then(|| sc.normed.as_view_mut()),
                qout!(),
                total_t,
                t_pad,
                h,
                eps,
                st,
            )
            .context("suffix.input_layernorm")?;
            debug_dump_bf16(
                st,
                sc.hidden.as_view(),
                total_t,
                h,
                &format!("suffix_L{li:02}"),
            )?;

            match &layer.mixer {
                TokenMixerWeights::Gdn(gdn) => {
                    Self::run_linear(
                        cb,
                        st,
                        &gdn.qkvz_proj,
                        sc.normed.as_view(),
                        act!(),
                        sc.work_arena.slice_mut(sc.gdn_qkvz.range()),
                        total_t,
                        t_pad,
                        "suffix.gdn.qkvz_proj",
                    )?;
                    {
                        let (_, mut tail) = sc.work_arena.split_at_mut(sc.gdn_a.off);
                        let (mut a_buf, mut b_buf) = tail.split_at_mut(sc.gdn_b.off - sc.gdn_a.off);
                        cuda::gdn::gdn_ab_proj(
                            sc.normed.as_view(),
                            gdn.in_proj_a.as_view(),
                            gdn.in_proj_b.as_view(),
                            a_buf.slice_mut(..sc.gdn_a.len),
                            b_buf.slice_mut(..sc.gdn_b.len),
                            total_t,
                            vh_gdn,
                            h,
                            st,
                        )
                        .context("suffix.gdn.ab_proj")?;
                    }
                    {
                        let (qkvz, mut rest) = sc.work_arena.split_at_mut(sc.gdn_q.off);
                        let (mut q, mut rest) = rest.split_at_mut(sc.gdn_k.off - sc.gdn_q.off);
                        let (mut k, mut rest) = rest.split_at_mut(sc.gdn_v.off - sc.gdn_k.off);
                        let (mut v, mut rest) = rest.split_at_mut(sc.gdn_z.off - sc.gdn_v.off);
                        cuda::gdn::gdn_conv1d_suffix_ragged(
                            qkvz.slice(..sc.gdn_qkvz.len),
                            gdn.conv1d_w.as_view(),
                            &d_cu,
                            &d_tok2br,
                            packed_ptrs.get(conv_slots[gdn_idx]),
                            cuda::gdn::ConvOut {
                                q: q.slice_mut(..sc.gdn_q.len),
                                k: k.slice_mut(..sc.gdn_k.len),
                                v: v.slice_mut(..sc.gdn_v.len),
                                z: rest.slice_mut(..sc.gdn_z.len),
                            },
                            kd,
                            vd,
                            st,
                        )
                        .context("suffix.gdn_conv1d")?;
                    }
                    {
                        let (mut core_area, tail) = sc.work_arena.split_at_mut(sc.gdn_q.off);
                        let tail = tail.into_view();
                        let base = sc.gdn_q.off;
                        let r_tail = |r: Region| tail.slice(r.off - base..r.off - base + r.len);
                        cuda::gdn::gdn_recurrence(
                            cuda::gdn::RecurrenceIn {
                                q: r_tail(sc.gdn_q),
                                k: r_tail(sc.gdn_k),
                                v: r_tail(sc.gdn_v),
                                a_proj: r_tail(sc.gdn_a),
                                b_proj: r_tail(sc.gdn_b),
                                a_log: gdn.a_log.as_view(),
                                dt_bias: gdn.dt_bias.as_view(),
                            },
                            &d_cu,
                            Some(packed_ptrs.get(rec_slots[gdn_idx])),
                            cuda::gdn::RecurrenceFinalState::None,
                            core_area.slice_mut(..sc.gdn_core.len),
                            kh_gdn,
                            vh_gdn,
                            st,
                        )
                        .context("suffix.gdn_recurrence")?;
                    }
                    cuda::norm::rmsnorm_gated_quant(
                        sc.work_arena.slice(sc.gdn_core.range()),
                        sc.work_arena.slice(sc.gdn_z.range()),
                        gdn.norm_w.as_view(),
                        (bf16_acts || vd > 6144).then(|| sc.normed.as_view_mut()),
                        qout!(),
                        total_t,
                        t_pad,
                        vh_gdn,
                        v_dim_head,
                        eps,
                        st,
                    )
                    .context("suffix.gdn_rmsnorm_gated")?;
                    Self::run_linear(
                        cb,
                        st,
                        &gdn.out_proj,
                        sc.normed.as_view(),
                        act!(),
                        sc.mixer_out.as_view_mut(),
                        total_t,
                        t_pad,
                        "suffix.gdn.out_proj",
                    )?;
                    gdn_idx += 1;
                }
                TokenMixerWeights::FullAttn(attn) => {
                    Self::run_linear(
                        cb,
                        st,
                        &attn.qkv_proj,
                        sc.normed.as_view(),
                        act!(),
                        sc.work_arena.slice_mut(sc.attn_qkv_raw.range()),
                        total_t,
                        t_pad,
                        "suffix.attn.qkv_proj",
                    )?;
                    // Suffix positions are 1D (T == H == W == pos_1d)
                    {
                        let (raw, mut rest) = sc.work_arena.split_at_mut(sc.attn_q.off);
                        let (mut q, mut rest) = rest.split_at_mut(sc.attn_gate.off - sc.attn_q.off);
                        let (mut gate, mut rest) =
                            rest.split_at_mut(sc.attn_k_suf.off - sc.attn_gate.off);
                        let (mut k_suf, mut rest) =
                            rest.split_at_mut(sc.attn_v_suf.off - sc.attn_k_suf.off);
                        cuda::rope::attn_qkv_prep(
                            &cuda::rope::QkvPrepShape {
                                t: total_t,
                                num_q_heads: qh,
                                num_kv_heads: kvh,
                                head_dim: hd,
                                rotary_dim: rot_dim,
                                sec1: sec1 as i32,
                                sec2: sec2 as i32,
                                rope_theta,
                                eps,
                                kv_head_major: false, // token-major for ragged suffixes
                            },
                            raw.slice(..sc.attn_qkv_raw.len),
                            attn.q_norm_w.as_view(),
                            attn.k_norm_w.as_view(),
                            (sc.d_pos.as_view(), sc.d_pos.as_view(), sc.d_pos.as_view()),
                            q.slice_mut(..sc.attn_q.len),
                            gate.slice_mut(..sc.attn_gate.len),
                            k_suf.slice_mut(..sc.attn_k_suf.len),
                            rest.slice_mut(..sc.attn_v_suf.len),
                            st,
                        )
                        .context("suffix.attn_qkv_prep")?;
                    }
                    {
                        let (mut out_area, tail) = sc.work_arena.split_at_mut(sc.attn_q.off);
                        let tail = tail.into_view();
                        let base = sc.attn_q.off;
                        let r_tail = |r: Region| tail.slice(r.off - base..r.off - base + r.len);
                        cuda::attention::attn_suffix_splitkv_d256(
                            cuda::attention::SuffixIn {
                                q: r_tail(sc.attn_q),
                                gate: r_tail(sc.attn_gate),
                                k: r_tail(sc.attn_k_suf),
                                v: r_tail(sc.attn_v_suf),
                            },
                            &d_cu,
                            &d_prefix_lens,
                            packed_ptrs.get(k_slots[full_idx]),
                            packed_ptrs.get(v_slots[full_idx]),
                            out_area.slice_mut(..sc.attn_out.len),
                            qh,
                            kvh,
                            is_causal,
                            st,
                        )
                        .context("suffix.attn_splitkv")?;
                    }
                    Self::quantize_activations(
                        qmode,
                        sc.work_arena.slice(sc.attn_out.range()),
                        act!(),
                        total_t,
                        t_pad,
                        qh * hd,
                        st,
                    )?;
                    Self::run_linear(
                        cb,
                        st,
                        &attn.o_proj,
                        sc.work_arena.slice(sc.attn_out.range()),
                        act!(),
                        sc.mixer_out.as_view_mut(),
                        total_t,
                        t_pad,
                        "suffix.attn.o_proj",
                    )?;
                    full_idx += 1;
                }
            }

            // Fused residual += mixer_out + post_attention_layernorm + quant
            cuda::norm::rmsnorm_zc_fused(
                sc.hidden.as_view_mut(),
                Some(sc.mixer_out.as_view()),
                layer.post_attention_layernorm_w.as_view(),
                bf16_acts.then(|| sc.normed.as_view_mut()),
                qout!(),
                total_t,
                t_pad,
                h,
                eps,
                st,
            )
            .context("suffix.post_attention_layernorm")?;

            Self::run_linear(
                cb,
                st,
                &layer.gate_up_proj,
                sc.normed.as_view(),
                act!(),
                sc.work_arena.slice_mut(sc.mlp_gate_up.range()),
                total_t,
                t_pad,
                "suffix.mlp.gate_up",
            )?;

            {
                let (gate_up, mut mid) = sc.work_arena.split_at_mut(sc.mlp_mid.off);
                cuda::mlp::swiglu_quant(
                    gate_up.slice(..sc.mlp_gate_up.len),
                    bf16_acts.then(|| mid.slice_mut(..sc.mlp_mid.len)),
                    qout!(),
                    total_t,
                    t_pad,
                    inter,
                    st,
                )
                .context("suffix.mlp.swiglu")?;
            }

            // down_proj writes into mixer_out, fused as `delta` into next layer's input_layernorm
            // (and into gather_final_norm_f32 after the last layer)!
            Self::run_linear(
                cb,
                st,
                &layer.down_proj,
                sc.work_arena.slice(sc.mlp_mid.range()),
                act!(),
                sc.mixer_out.as_view_mut(),
                total_t,
                t_pad,
                "suffix.mlp.down",
            )?;
        }

        // Gather ONLY the `num_branches` final readout tokens (fusing last layer's residual add + final RMSNorm) in fp32!
        cuda::mlp::gather_final_norm(
            sc.hidden.as_view(),
            Some(sc.mixer_out.as_view()),
            self.weights.final_norm_w.as_view(),
            &d_ends,
            sc.d_h_readout.as_view_mut(),
            num_branches,
            h,
            eps,
            st,
        )
        .context("suffix.gather_final_norm")?;

        // Batch-invariant fp32 readout against 4 MiB slot_w [256, 4096]
        cuda::mlp::slot_readout(
            sc.d_h_readout.as_view(),
            self.weights.slot_w_f32.as_view(),
            sc.d_logits.as_view_mut(),
            num_branches,
            n_slots_all,
            h,
            st,
        )
        .context("suffix.slot_readout_f32")?;

        let host_logits = cuda::download(st, sc.d_logits.as_view(), num_branches * n_slots_all)?;
        let mut host_hidden_opt = if return_hidden_f32 {
            Some(cuda::download(
                st,
                sc.d_h_readout.as_view(),
                num_branches * h,
            )?)
        } else {
            None
        };

        debug_dump_json(
            "suffix_meta",
            &serde_json::json!({
                "suffix_ids": all_ids,
                "cu_seqlens": cu_seqlens,
                "prefix_lens": prefix_lens,
                "slot_ids": self.tokenizer.slot_ids,
                "logits": host_logits,
            }),
        )?;

        let mut out_logits = Vec::with_capacity(num_branches);
        for (bi, br) in branches.iter().enumerate() {
            let row = &host_logits[bi * n_slots_all..bi * n_slots_all + br.n_slots];
            out_logits.push(row.iter().map(|&v| v as f64).collect());
        }

        let out_hidden = host_hidden_opt.take().map(|flat| {
            (0..num_branches)
                .map(|bi| flat[bi * h..(bi + 1) * h].to_vec())
                .collect()
        });

        Ok((out_logits, out_hidden))
    }

    /// Assembles the TypeSafe-compatible `SystemOneResponse` + metadata dict from raw branch slot logits.
    pub fn assemble_response(
        &self,
        prep: &PreparedRequest,
        branch_logits: &[Vec<f64>],
        branch_hidden_f32: Option<&[Vec<f32>]>,
        cache_hit: bool,
        forward_s: f64,
    ) -> Result<(SystemOneResponse, Value)> {
        let mut acc: IndexMap<String, BranchAcc> = IndexMap::new();
        let mut chunked: IndexMap<String, ChunkAcc> = IndexMap::new();

        for (bi, ((r, (qid, order, ci)), logits)) in prep
            .rendered
            .iter()
            .zip(prep.owners.iter())
            .zip(branch_logits.iter())
            .enumerate()
        {
            let temp = self.cfg.calibration.temperature(r.kind, r.n_slots);
            let probs = softmax(logits, temp);
            let mass = if prep.debug {
                if let Some(hs) = branch_hidden_f32 {
                    self.weights
                        .cpu_lm_head
                        .compute_allowed_mass(&hs[bi], logits)?
                } else {
                    f64::NAN
                }
            } else {
                f64::NAN
            };

            if ci.is_some() {
                let c = chunked.entry(qid.clone()).or_default();
                let none_idx = r
                    .labels
                    .iter()
                    .position(|l| l == NONE_OPTION)
                    .unwrap_or(r.labels.len() - 1);
                let none_p = probs[none_idx];
                let keep = (1.0 - none_p).max(1e-9);
                for (lab, &p) in r.labels.iter().zip(probs.iter()) {
                    if lab != NONE_OPTION {
                        c.scores.insert(lab.clone(), (p / keep, keep));
                    }
                }
                c.weights.push(keep);
                c.mass += mass;
                c.n += 1;
                c.logits.push(logits.clone());
                continue;
            }

            let slot = acc.entry(qid.clone()).or_insert_with(|| BranchAcc {
                kind: r.kind,
                probs: vec![0.0; r.n_slots],
                labels: vec![String::new(); r.n_slots],
                descriptions: vec![Value::Null; r.n_slots],
                n: 0,
                mass: 0.0,
                logits: Vec::new(),
            });
            for (pos_i, &orig_i) in order.iter().enumerate() {
                slot.probs[orig_i] += probs[pos_i];
                slot.labels[orig_i] = r.labels[pos_i].clone();
                slot.descriptions[orig_i] = r.descriptions[pos_i].clone();
            }
            slot.n += 1;
            slot.mass += mass;
            slot.logits.push(logits.clone());
        }

        let mut answers = IndexMap::with_capacity(prep.req.questions.len());
        let mut diag = serde_json::Map::new();

        for qid in prep.req.questions.keys() {
            if let Some(c) = chunked.get(qid) {
                let total_w: f64 = {
                    let s: f64 = c.weights.iter().sum();
                    if s > 0.0 { s } else { 1.0 }
                };
                if let Question::Choice { criteria, .. } = &prep.req.questions[qid] {
                    let names: Vec<String> = criteria.keys().cloned().collect();
                    let probs: Vec<f64> = names
                        .iter()
                        .map(|n| {
                            let (p_cond, w) = c.scores[n];
                            p_cond * (w / total_w)
                        })
                        .collect();
                    answers.insert(qid.clone(), make_choice(&names, &probs));
                    if prep.debug {
                        diag.insert(
                            qid.clone(),
                            json!({
                                "allowed_token_mass": c.mass / (c.n as f64),
                                "slot_logits": c.logits,
                                "chunks": c.n,
                                "temperature": self.cfg.calibration.temperature("choice", self.tokenizer.slot_ids.len()),
                            }),
                        );
                    }
                }
            } else if let Some(slot) = acc.get(qid) {
                let probs: Vec<f64> = slot.probs.iter().map(|&p| p / (slot.n as f64)).collect();
                let ans = match slot.kind {
                    "noul" => make_noul(probs[0]),
                    "choice" => make_choice(&slot.labels, &probs),
                    _ => make_score(&slot.descriptions, &probs),
                };
                answers.insert(qid.clone(), ans);
                if prep.debug {
                    diag.insert(
                        qid.clone(),
                        json!({
                            "allowed_token_mass": slot.mass / (slot.n as f64),
                            "slot_logits": slot.logits,
                            "temperature": self.cfg.calibration.temperature(slot.kind, probs.len()),
                        }),
                    );
                }
            }
        }

        let mut sha = Sha256::new();
        sha.update(prep.first_prompt.as_bytes());
        let prompt_sha256 = format!("{:x}", sha.finalize());

        let resp = SystemOneResponse {
            model: String::new(),
            answers,
            usage: Usage {
                input_tokens: prep.total_tokens,
                output_tokens: prep.req.questions.len(),
            },
        };

        let mut meta = json!({
            "engine": "tusk",
            "prompt_version": PROMPT_VERSION,
            "prompt_sha256": prompt_sha256,
            "attention": self.info.attention,
            "quant_mode": self.info.quant_mode,
            "fork_mode": self.info.fork_mode,
            "prefix_tokens": prep.prefix_ids.len(),
            "prefix_cache_hit": cache_hit,
            "branches": prep.rendered.len(),
            "media": {
                "images": prep.images.iter().filter(|p| !p.is_video).count(),
                "videos": prep.req.media.as_deref().unwrap_or(&[]).iter()
                    .filter(|m| matches!(m, MediaItem::Video { .. })).count(),
                "video_patches": prep.images.iter().filter(|p| p.is_video).count(),
                "load_s": prep.media_load_s,
            },
            "timing": {
                "render_s": prep.render_s,
                "forward_s": forward_s,
                "total_s": prep.render_s + prep.media_load_s + forward_s,
            },
        });
        if prep.debug {
            meta["diagnostics"] = Value::Object(diag);
        }

        Ok((resp, meta))
    }
}

struct BranchAcc {
    kind: &'static str,
    probs: Vec<f64>,
    labels: Vec<String>,
    descriptions: Vec<Value>,
    n: usize,
    mass: f64,
    logits: Vec<Vec<f64>>,
}

#[derive(Default)]
struct ChunkAcc {
    scores: IndexMap<String, (f64, f64)>,
    weights: Vec<f64>,
    mass: f64,
    n: usize,
    logits: Vec<Vec<f64>>,
}
