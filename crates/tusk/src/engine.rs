use crate::cache::{CacheStats, PrefixCache, PrefixState};
use crate::config::{FullAttentionMode, ModelConfig};
use crate::cuda::{
    self, CublasContext, CudaSlice, CudaView, CudaViewMut, GpuInfo, PrefixLens, PtrPacker,
    RowIndices, RowIndicesBuf, SeqLens, SeqLensBuf, Stream, TokToBranch, bf16, init_device,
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
use crate::vision::encode_vision_batch;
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

#[derive(Debug, Clone)]
pub struct EngineConfig {
    pub model_spec: String,
    pub device_id: i32,
    pub quant: QuantMode,
    pub cpu_embed_override: Option<bool>,
    pub load_vision: bool,
    pub max_branch_tokens: usize,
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

/// Reusable GPU scratchpad grown lazily to max active token batch `align16(T)`.
/// Pre-padding rows to multiples of 16 eliminates ALL D2D pad/unpad copies inside cuBLASLt.
/// Mutually-exclusive phases (GDN, FullAttn, MLP) share a single `work_arena` buffer,
/// reducing peak scratch VRAM by ~2.5x vs separate allocations.
struct ScratchBuffers {
    stream: Stream,
    cap_tokens: usize,          // always multiple of 16
    hidden: CudaSlice<bf16>,    // [T_pad, H]
    normed: CudaSlice<bf16>,    // [T_pad, H]
    act_q: CudaSlice<u8>,       // [T_pad, max(H, inter)] int8/fp8
    act_scales: CudaSlice<f32>, // [T_pad]
    mixer_out: CudaSlice<bf16>, // [T_pad, H]
    /// Shared phase arena (GDN / FullAttn / MLP), carved into non-overlapping bf16 slices via `split_at_mut`.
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
    // Reusable suffix batch metadata buffers (eliminates ~71 allocations per call!)
    d_cu: CudaSlice<i32>,
    d_tok2br: CudaSlice<i32>,
    d_prefix_lens: CudaSlice<i32>,
    d_pos: CudaSlice<i32>,
    d_ends: CudaSlice<i32>,
    d_ptr_table: CudaSlice<u64>, // packed [(2*n_full + 2*n_gdn) * B] device addresses
    d_h_readout: CudaSlice<f32>,
    d_logits: CudaSlice<f32>,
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

impl ScratchBuffers {
    fn new(stream: &Stream) -> Result<Self> {
        Ok(Self {
            stream: stream.clone(),
            cap_tokens: 0,
            hidden: stream.null()?,
            normed: stream.null()?,
            act_q: stream.null()?,
            act_scales: stream.null()?,
            mixer_out: stream.null()?,
            work_arena: stream.null()?,
            gdn_qkvz: Region::default(),
            gdn_core: Region::default(),
            gdn_q: Region::default(),
            gdn_k: Region::default(),
            gdn_v: Region::default(),
            gdn_z: Region::default(),
            gdn_a: Region::default(),
            gdn_b: Region::default(),
            attn_qkv_raw: Region::default(),
            attn_out: Region::default(),
            attn_q: Region::default(),
            attn_gate: Region::default(),
            attn_k_suf: Region::default(),
            attn_v_suf: Region::default(),
            mlp_gate_up: Region::default(),
            mlp_mid: Region::default(),
            token_ids_gpu: stream.null()?,
            pinned_embeds: None,
            d_cu: stream.null()?,
            d_tok2br: stream.null()?,
            d_prefix_lens: stream.null()?,
            d_pos: stream.null()?,
            d_ends: stream.null()?,
            d_ptr_table: stream.null()?,
            d_h_readout: stream.null()?,
            d_logits: stream.null()?,
        })
    }

    fn ensure(&mut self, t: usize, cfg: &ModelConfig, quant: QuantMode) -> Result<()> {
        let t_pad = align16(t);
        if t_pad <= self.cap_tokens {
            return Ok(());
        }
        // Buffers are inconsistent until growth completes. If it fails (out of VRAM), release
        // the token-sized buffers instead of keeping a partial, oversized set: scratch never
        // shrinks otherwise, so one too-large request would starve every later one.
        self.cap_tokens = 0;
        if let Err(e) = self.grow(t_pad, cfg, quant) {
            self.release_token_buffers()?;
            return Err(e);
        }
        Ok(())
    }

    fn release_token_buffers(&mut self) -> Result<()> {
        let s = &self.stream;
        self.hidden = s.null()?;
        self.normed = s.null()?;
        self.act_q = s.null()?;
        self.act_scales = s.null()?;
        self.mixer_out = s.null()?;
        self.work_arena = s.null()?;
        self.token_ids_gpu = s.null()?;
        self.cap_tokens = 0;
        Ok(())
    }

    fn grow(&mut self, t_pad: usize, cfg: &ModelConfig, quant: QuantMode) -> Result<()> {
        let h = cfg.text.hidden_size;
        let inter = cfg.text.intermediate_size;
        let kd = cfg.text.gdn_key_dim();
        let vd = cfg.text.gdn_value_dim();
        let cd = cfg.text.gdn_conv_dim();
        let vh = cfg.text.linear_num_value_heads;
        let qh = cfg.text.num_attention_heads;
        let kvh = cfg.text.num_key_value_heads;
        let hd = cfg.text.head_dim;
        let s = self.stream.clone();

        // Always-live buffers (allocated to t_pad for zero-copy cuBLASLt alignment!)
        cuda::grow(&s, &mut self.hidden, t_pad * h)?;
        cuda::grow(&s, &mut self.normed, t_pad * h)?;
        if quant != QuantMode::Bf16 {
            cuda::grow(&s, &mut self.act_q, t_pad * h.max(inter))?;
            cuda::grow(&s, &mut self.act_scales, t_pad)?;
        }
        cuda::grow(&s, &mut self.mixer_out, t_pad * h)?;

        // Lays out consecutive bf16 regions, each 128-element (256-byte) aligned.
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
        self.gdn_qkvz = a.take(t_pad * (cd + vd));
        self.gdn_core = Region {
            off: 0,
            len: t_pad * vd,
        };
        self.gdn_q = a.take(t_pad * kd);
        self.gdn_k = a.take(t_pad * kd);
        self.gdn_v = a.take(t_pad * vd);
        self.gdn_z = a.take(t_pad * vd);
        self.gdn_a = a.take(t_pad * vh);
        self.gdn_b = a.take(t_pad * vh);

        // Phase B: FullAttn (attn_out reuses offset 0 after attn_qkv_raw is consumed)
        let qkv_raw_w = qh * 2 * hd + 2 * kvh * hd;
        let mut b = Layout(0);
        self.attn_qkv_raw = b.take(t_pad * qkv_raw_w);
        self.attn_out = Region {
            off: 0,
            len: t_pad * qh * hd,
        };
        self.attn_q = b.take(t_pad * qh * hd);
        self.attn_gate = b.take(t_pad * qh * hd);
        self.attn_k_suf = b.take(t_pad * kvh * hd);
        self.attn_v_suf = b.take(t_pad * kvh * hd);

        // Phase C: MLP
        let mut c = Layout(0);
        self.mlp_gate_up = c.take(t_pad * 2 * inter);
        // bf16 SwiGLU output for the down projection (BF16 and INT8 modes; FP8 quantizes it fused)
        self.mlp_mid = if quant != QuantMode::Fp8 {
            c.take(t_pad * inter)
        } else {
            Region { off: c.0, len: 0 }
        };

        cuda::grow(&s, &mut self.work_arena, a.0.max(b.0).max(c.0))?;
        cuda::grow(&s, &mut self.token_ids_gpu, t_pad)?;
        cuda::grow_pinned(&mut self.pinned_embeds, t_pad * h)?;

        self.cap_tokens = t_pad;
        Ok(())
    }

    fn ensure_suffix_meta(
        &mut self,
        num_branches: usize,
        total_t: usize,
        n_ptr_tables: usize,
        h: usize,
        n_slots: usize,
    ) -> Result<()> {
        let s = self.stream.clone();
        cuda::grow(&s, &mut self.d_cu, num_branches + 1)?;
        cuda::grow(&s, &mut self.d_tok2br, total_t)?;
        cuda::grow(&s, &mut self.d_prefix_lens, num_branches)?;
        cuda::grow(&s, &mut self.d_pos, total_t)?;
        cuda::grow(&s, &mut self.d_ends, num_branches)?;
        cuda::grow(&s, &mut self.d_ptr_table, n_ptr_tables * num_branches)?;
        cuda::grow(&s, &mut self.d_h_readout, num_branches * h)?;
        cuda::grow(&s, &mut self.d_logits, num_branches * n_slots)?;
        Ok(())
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
    pub prefix_cache: PrefixCache,
    scratch: ScratchBuffers,
    pub info: EngineInfo,
    pub max_branch_tokens: usize,
    pub max_request_tokens: usize,
    pub media: MediaPolicy,
}

impl ElephantEngine {
    pub fn load(ecfg: EngineConfig) -> Result<Self> {
        let t0 = Instant::now();
        let mut cfg = ModelConfig::load(&ecfg.model_spec)?;
        if let Some(path) = &ecfg.calibration_path {
            cfg.calibration = crate::config::CalibrationConfig::load(path)?;
        }
        let fork_mode = ecfg.fork_mode;
        let gpu = init_device(ecfg.device_id)?;
        let stream = cuda::new_stream()?;
        let scratch = ScratchBuffers::new(&stream)?;
        let cublas = CublasContext::new(ecfg.device_id)?;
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
            },
            &stream,
        )?;

        // Size prefix cache from remaining free VRAM after model load
        let (free_after, _) = crate::cuda::mem_info()?;
        let cache_bytes = match ecfg.prefix_cache_mb {
            Some(mb) => mb * 1024 * 1024,
            None => {
                // Keep comfortable activation headroom (~512 MiB on 12GB, up to 25% of free VRAM on 48GB/96GB)
                if free_after > 4 * 1024 * 1024 * 1024 {
                    (free_after / 4).min(8 * 1024 * 1024 * 1024)
                } else if free_after > 1024 * 1024 * 1024 {
                    256 * 1024 * 1024
                } else if free_after > 512 * 1024 * 1024 {
                    128 * 1024 * 1024
                } else {
                    0
                }
            }
        };

        let info = EngineInfo {
            model_path: cfg.model_dir.display().to_string(),
            model_type: cfg.model_type.clone(),
            sm_code: gpu.sm_code(),
            quant_mode: weights.quant_mode.name(),
            fp8_outer_vec: cublas.fp8_outer_vec_supported,
            cpu_embed: matches!(weights.embed_tokens, EmbedStorage::CpuMmap { .. }),
            multimodal: weights.vision.is_some(),
            attention: match cfg.full_attention_mode {
                FullAttentionMode::BlockBidirectional => "block_bidirectional",
                FullAttentionMode::Causal => "causal",
            },
            readout: "slot_lm",
            calibration: cfg.calibration.source.clone(),
            resident_vram_bytes: weights.resident_vram_bytes,
            num_quantized_layers: weights.num_quantized_layers,
            fork_mode: "batched",
            fork_max_abs_diff: None,
        };

        info!(
            "ElephantEngine ready in {:.2}s | sm_{} | quant={} | fp8_outer_vec={} | attn={} | \
             resident={:.3} GiB | free={:.3} GiB | prefix_cache={:.0} MiB",
            t0.elapsed().as_secs_f64(),
            info.sm_code,
            info.quant_mode,
            info.fp8_outer_vec,
            info.attention,
            info.resident_vram_bytes as f64 / (1024.0 * 1024.0 * 1024.0),
            free_after as f64 / (1024.0 * 1024.0 * 1024.0),
            cache_bytes as f64 / (1024.0 * 1024.0)
        );

        let mut engine = Self {
            cfg,
            gpu,
            tokenizer,
            weights,
            cublas,
            stream,
            prefix_cache: PrefixCache::new(cache_bytes),
            scratch,
            info,
            max_branch_tokens: ecfg.max_branch_tokens,
            max_request_tokens: ecfg.max_request_tokens,
            media: MediaPolicy {
                media_root: ecfg.media_root,
                allow_local_paths: ecfg.allow_local_paths,
                allow_remote: ecfg.allow_remote_media,
                max_image_bytes: ecfg.max_image_bytes,
                allow_private_addrs: false,
            },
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

        let cache_key = PrefixCache::compute_key(&tok.prefix_ids, &image_hashes);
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
        // Leave no trace of the probe in the cache or its statistics.
        self.prefix_cache.reset();
        Ok(max_diff)
    }

    /// Whether branches must run one at a time (`fork_mode=sequential`).
    pub fn fork_sequential(&self) -> bool {
        self.info.fork_mode == "sequential"
    }

    /// Runs branches honouring the fork mode: one ragged batch, or one forward per branch.
    pub fn run_branches(
        &mut self,
        branches: &[SuffixBranch],
        return_hidden: bool,
    ) -> Result<BranchOutputs> {
        if !self.fork_sequential() {
            return self.run_suffixes_batch(branches, return_hidden);
        }
        let mut logits = Vec::with_capacity(branches.len());
        let mut hidden = return_hidden.then(|| Vec::with_capacity(branches.len()));
        for b in branches {
            let (l, h) = self.run_suffixes_batch(std::slice::from_ref(b), return_hidden)?;
            logits.extend(l);
            if let (Some(dst), Some(src)) = (hidden.as_mut(), h) {
                dst.extend(src);
            }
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

    /// Rough VRAM needed to prefill a `prefix_len`-token prefix: its KV/GDN state plus scratch.
    fn prefill_mem_estimate(prefix_len: usize) -> usize {
        96 * 1024 * 1024 + prefix_len * 130 * 1024
    }

    /// Whether a `prefix_len`-token prefix can be prefilled now, next to the prefix states the
    /// caller already holds, and then followed by a suffix micro-batch of `suffix_tokens`.
    /// A cached prefix needs no new memory. Clears the prefix cache if that makes room.
    pub fn prefix_fits(&mut self, key: &[u8; 32], prefix_len: usize, suffix_tokens: usize) -> bool {
        if self.prefix_cache.contains(key) {
            return true;
        }
        // Scratch only grows; a suffix micro-batch longer than both the current capacity and
        // this prefill grows it further (~100 KiB per token).
        let scratch_tokens = self.scratch.cap_tokens.max(prefix_len);
        let need = Self::prefill_mem_estimate(prefix_len)
            + suffix_tokens.saturating_sub(scratch_tokens) * 100 * 1024;
        let free = || crate::cuda::mem_info().map(|(f, _)| f).unwrap_or(0);
        if free() >= need {
            return true;
        }
        if self.prefix_cache.stats().used_bytes > 0 {
            self.prefix_cache.clear();
            return free() >= need;
        }
        false
    }

    pub fn get_or_prefill_prefix(
        &mut self,
        prep: &PreparedRequest,
    ) -> Result<(Arc<PrefixState>, bool)> {
        if let Some(cached) = self.prefix_cache.get(&prep.cache_key) {
            return Ok((cached, true));
        }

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

        // If free VRAM is tight for this cold prefill, evict cached prefixes first so we never OOM.
        let est_need = Self::prefill_mem_estimate(prep.prefix_ids.len());
        if let Ok((free_now, _)) = crate::cuda::mem_info() {
            if free_now < est_need && self.prefix_cache.stats().used_bytes > 0 {
                self.prefix_cache.clear();
            }
        }

        let state =
            self.prefill_prefix(&prep.prefix_ids, &prep.mm_token_type_ids, vis_meta.as_ref())?;
        let arc = Arc::new(state);
        self.prefix_cache.insert(prep.cache_key, arc.clone());
        Ok((arc, false))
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
            EmbedStorage::CpuMmap {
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
                let rows = table.bf16();
                let vmax = *vocab_size;
                for (i, &tid) in token_ids.iter().enumerate() {
                    let tid = tid as usize;
                    if tid >= vmax {
                        bail!("token id {tid} out of vocab range {vmax}");
                    }
                    dst[i * row_elems..(i + 1) * row_elems]
                        .copy_from_slice(&rows[tid * row_elems..(tid + 1) * row_elems]);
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
    /// 32 layers and returns an immutable `PrefixState` (8 FullAttn KV pairs + 24 GDN states).
    pub fn prefill_prefix(
        &mut self,
        prefix_ids: &[u32],
        mm_token_type_ids: &[i32],
        vis_meta: Option<&VisionBatchMeta>,
    ) -> Result<PrefixState> {
        let p_len = prefix_ids.len();
        let p_pad = align16(p_len);
        debug_dump_json(
            "prefix_meta",
            &serde_json::json!({ "prefix_ids": prefix_ids }),
        )?;
        DUMP_LINEAR_SEQ.store(0, std::sync::atomic::Ordering::Relaxed);
        self.scratch
            .ensure(p_len, &self.cfg, self.weights.quant_mode)?;

        // 1. Token embeddings
        self.embed_tokens_into_hidden(prefix_ids)?;

        // 2. Vision encoder + scatter into prefix embeddings (if multimodal)
        let image_grids: &[[usize; 3]] = vis_meta.map(|m| m.grids.as_slice()).unwrap_or(&[]);
        if let Some(meta) = vis_meta {
            let vcfg = self.cfg.vision.as_ref().unwrap();
            let vw = self.weights.vision.as_ref().unwrap();
            let vis_embeds = encode_vision_batch(vcfg, vw, meta, &self.cublas, &self.stream)?;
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
            let d_vis_pos = RowIndicesBuf::upload(&self.stream, &vis_positions, p_len)?;
            cuda::mlp::scatter_vision_embeds(
                self.scratch.hidden.as_view_mut(),
                vis_embeds.as_view(),
                &d_vis_pos.as_view(),
                vis_positions.len(),
                self.cfg.text.hidden_size,
                &self.stream,
            )
            .context("scatter_vision_embeds")?;
        }

        // 3. 3D M-RoPE positions for the prefix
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
        let st = &self.stream;
        let d_pos_t = cuda::upload(st, &pos_t)?;
        let d_pos_h = cuda::upload(st, &pos_h)?;
        let d_pos_w = cuda::upload(st, &pos_w)?;
        let d_cu_prefix = SeqLensBuf::upload(st, &[0i32, p_len as i32])?;
        let cu_prefix_view = d_cu_prefix.as_view();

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
        let cd = self.cfg.text.gdn_conv_dim();
        let kh_gdn = self.cfg.text.linear_num_key_heads;
        let vh_gdn = self.cfg.text.linear_num_value_heads;
        let v_dim_head = self.cfg.text.linear_value_head_dim;

        let n_full = self.cfg.text.num_full_attention_layers();
        let n_gdn = self.cfg.text.num_linear_attention_layers();
        let mut full_k = Vec::with_capacity(n_full);
        let mut full_v = Vec::with_capacity(n_full);
        let mut gdn_recurrent = Vec::with_capacity(n_gdn);
        let mut gdn_conv = Vec::with_capacity(n_gdn);
        let mut cache_bytes = 0usize;

        let qmode = self.weights.quant_mode;
        // Fused kernels quantize activations for FP8; for BF16 and INT8 they write bf16 (INT8
        // quantizes with a Hadamard rotation in `run_linear`).
        let bf16_acts = qmode != QuantMode::Fp8;

        let cb = &self.cublas;
        let sc = &mut self.scratch;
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

                    // Allocate prefix conv state [conv_dim, 3] bf16 & recurrent state [vh, 128, 128] fp32
                    let mut conv_state = cuda::alloc::<bf16>(st, cd * 3)?;
                    let mut rec_state = cuda::alloc::<f32>(st, vh_gdn * 128 * 128)?;
                    cache_bytes += conv_state.num_bytes() + rec_state.num_bytes();

                    {
                        let (qkvz, mut rest) = sc.work_arena.split_at_mut(sc.gdn_q.off);
                        let (mut q, mut rest) = rest.split_at_mut(sc.gdn_k.off - sc.gdn_q.off);
                        let (mut k, mut rest) = rest.split_at_mut(sc.gdn_v.off - sc.gdn_k.off);
                        let (mut v, mut rest) = rest.split_at_mut(sc.gdn_z.off - sc.gdn_v.off);
                        cuda::gdn::gdn_conv1d_prefix(
                            qkvz.slice(..sc.gdn_qkvz.len),
                            gdn.conv1d_w.as_view(),
                            Some(conv_state.as_view_mut()),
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
                            &cu_prefix_view,
                            None,
                            Some(rec_state.as_view_mut()),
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
                        bf16_acts.then(|| sc.normed.as_view_mut()),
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

                    gdn_conv.push(conv_state);
                    gdn_recurrent.push(rec_state);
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

                    // Allocate head-major KV cache [kvh, P, 256] bf16
                    let mut k_cache = cuda::alloc::<bf16>(st, kvh * p_len * hd)?;
                    let mut v_cache = cuda::alloc::<bf16>(st, kvh * p_len * hd)?;
                    cache_bytes += k_cache.num_bytes() + v_cache.num_bytes();

                    {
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
                            (d_pos_t.as_view(), d_pos_h.as_view(), d_pos_w.as_view()),
                            q.slice_mut(..sc.attn_q.len),
                            rest.slice_mut(..sc.attn_gate.len),
                            k_cache.as_view_mut(),
                            v_cache.as_view_mut(),
                            st,
                        )
                        .context("prefix.attn_qkv_prep")?;
                    }
                    {
                        let (mut out_area, tail) = sc.work_arena.split_at_mut(sc.attn_q.off);
                        let tail = tail.into_view();
                        let base = sc.attn_q.off;
                        let r_tail = |r: Region| tail.slice(r.off - base..r.off - base + r.len);
                        cuda::attention::attn_prefill_d256(
                            r_tail(sc.attn_q),
                            r_tail(sc.attn_gate),
                            k_cache.as_view(),
                            v_cache.as_view(),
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

                    full_k.push(k_cache);
                    full_v.push(v_cache);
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
            full_k,
            full_v,
            gdn_recurrent,
            gdn_conv,
            vram_bytes: cache_bytes,
        })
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
        let h = self.cfg.text.hidden_size;
        let n_slots_all = self.tokenizer.slot_ids.len();
        let n_full = self.cfg.text.num_full_attention_layers();
        let n_gdn = self.cfg.text.num_linear_attention_layers();
        let n_ptr_tables = 2 * n_full + 2 * n_gdn;

        self.scratch
            .ensure(total_t, &self.cfg, self.weights.quant_mode)?;
        self.scratch
            .ensure_suffix_meta(num_branches, total_t, n_ptr_tables, h, n_slots_all)?;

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
                packer.push_scaled(
                    branches.iter().map(|br| br.prefix.full_k[fl].as_view()),
                    &d_prefix_lens,
                    kvh * hd,
                )
            })
            .collect::<Result<_>>()?;
        let v_slots: Vec<_> = (0..n_full)
            .map(|fl| {
                packer.push_scaled(
                    branches.iter().map(|br| br.prefix.full_v[fl].as_view()),
                    &d_prefix_lens,
                    kvh * hd,
                )
            })
            .collect::<Result<_>>()?;
        let rec_slots: Vec<_> = (0..n_gdn)
            .map(|gl| {
                packer.push_fixed(
                    branches
                        .iter()
                        .map(|br| br.prefix.gdn_recurrent[gl].as_view()),
                    vh_gdn * 128 * 128,
                )
            })
            .collect::<Result<_>>()?;
        let conv_slots: Vec<_> = (0..n_gdn)
            .map(|gl| {
                packer.push_fixed(
                    branches.iter().map(|br| br.prefix.gdn_conv[gl].as_view()),
                    cd * 3,
                )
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
                            None,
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
                        bf16_acts.then(|| sc.normed.as_view_mut()),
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
                        .compute_allowed_mass(&hs[bi], logits)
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
