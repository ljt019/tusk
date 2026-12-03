use crate::cache::{CacheStats, PrefixCache, PrefixState};
use crate::config::{FullAttentionMode, ModelConfig};
use crate::cuda::{
    CublasContext, CudaStream, DeviceBuffer, GpuInfo, PinnedBuffer, cuda_check, ffi, init_device,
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
    EmbedStorage, LinearWeight, LoadOptions, ModelWeights, QuantMode, TokenMixerWeights,
};
use anyhow::{Context, Result, bail};
use indexmap::IndexMap;
use serde_json::{Value, json};
use sha2::{Digest, Sha256};
use std::ffi::c_void;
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

#[inline]
fn align256(n: usize) -> usize {
    (n + 255) & !255
}

/// Reusable GPU scratchpad grown lazily to max active token batch `align16(T)`.
/// Pre-padding rows to multiples of 16 eliminates ALL D2D pad/unpad copies inside cuBLASLt.
/// Mutually-exclusive phases (GDN, FullAttn, MLP) share a single `work_arena` buffer,
/// reducing peak scratch VRAM by ~2.5x vs separate allocations.
struct ScratchBuffers {
    cap_tokens: usize,        // always multiple of 16
    hidden: DeviceBuffer,     // [T_pad, H] bf16
    normed: DeviceBuffer,     // [T_pad, H] bf16
    act_q: DeviceBuffer,      // [T_pad, max(H, inter)] int8/fp8
    act_scales: DeviceBuffer, // [T_pad] fp32
    mixer_out: DeviceBuffer,  // [T_pad, H] bf16
    /// Shared phase arena (GDN / FullAttn / MLP)
    work_arena: DeviceBuffer,
    // Offsets into work_arena for active batch size `cap_tokens`
    off_gdn_q: usize,
    off_gdn_k: usize,
    off_gdn_v: usize,
    off_gdn_z: usize,
    off_gdn_a: usize,
    off_gdn_b: usize,
    off_attn_q: usize,
    off_attn_gate: usize,
    off_attn_k_suf: usize,
    off_attn_v_suf: usize,
    off_mlp_mid: usize,
    // Embedding transfer staging
    token_ids_gpu: DeviceBuffer,
    pinned_embeds: PinnedBuffer,
    // Reusable suffix batch metadata buffers (eliminates ~71 cudaMalloc/cudaFree per call!)
    d_cu: DeviceBuffer,
    d_tok2br: DeviceBuffer,
    d_prefix_lens: DeviceBuffer,
    d_pos: DeviceBuffer,
    d_ends: DeviceBuffer,
    d_ptr_table: DeviceBuffer, // packed [(2*n_full + 2*n_gdn) * B] pointers
    d_h_readout: DeviceBuffer,
    d_logits: DeviceBuffer,
}

/// Debug aid: when `TUSK_DUMP_DIR` is set, writes the first `rows` rows of `buf` (bf16 `[rows, h]`)
/// to `<dir>/<tag>.bin`. Used to compare per-layer hidden states against a reference model.
fn debug_dump_bf16(
    stream: &CudaStream,
    buf: &DeviceBuffer,
    rows: usize,
    h: usize,
    tag: &str,
) -> Result<()> {
    let Some(dir) = std::env::var_os("TUSK_DUMP_DIR") else {
        return Ok(());
    };
    stream.synchronize()?;
    let mut host = vec![0u16; rows * h];
    buf.copy_to_host(&mut host)?;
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
    stream: &CudaStream,
    label: &str,
    x_q: *const c_void,
    x_scales: *const f32,
    y: *const c_void,
    (m, n, k): (usize, usize, usize),
) -> Result<()> {
    let Some(dir) = std::env::var_os("TUSK_DUMP_DIR") else {
        return Ok(());
    };
    if !label.starts_with("prefix.") {
        return Ok(());
    }
    stream.synchronize()?;
    let mut bytes = vec![0u8; m * k + m * 4 + m * n * 2];
    let parts = [
        (x_q, m * k, 0),
        (x_scales as *const c_void, m * 4, m * k),
        (y, m * n * 2, m * k + m * 4),
    ];
    for (src, len, off) in parts {
        unsafe {
            cuda_check(
                ffi::cudaMemcpy(
                    bytes[off..].as_mut_ptr() as *mut c_void,
                    src,
                    len,
                    ffi::CUDA_MEMCPY_DEVICE_TO_HOST,
                ),
                "cudaMemcpy(debug dump)",
            )?;
        }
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
    fn new() -> Result<Self> {
        Ok(Self {
            cap_tokens: 0,
            hidden: DeviceBuffer::alloc(0)?,
            normed: DeviceBuffer::alloc(0)?,
            act_q: DeviceBuffer::alloc(0)?,
            act_scales: DeviceBuffer::alloc(0)?,
            mixer_out: DeviceBuffer::alloc(0)?,
            work_arena: DeviceBuffer::alloc(0)?,
            off_gdn_q: 0,
            off_gdn_k: 0,
            off_gdn_v: 0,
            off_gdn_z: 0,
            off_gdn_a: 0,
            off_gdn_b: 0,
            off_attn_q: 0,
            off_attn_gate: 0,
            off_attn_k_suf: 0,
            off_attn_v_suf: 0,
            off_mlp_mid: 0,
            token_ids_gpu: DeviceBuffer::alloc(0)?,
            pinned_embeds: PinnedBuffer::alloc(0)?,
            d_cu: DeviceBuffer::alloc(0)?,
            d_tok2br: DeviceBuffer::alloc(0)?,
            d_prefix_lens: DeviceBuffer::alloc(0)?,
            d_pos: DeviceBuffer::alloc(0)?,
            d_ends: DeviceBuffer::alloc(0)?,
            d_ptr_table: DeviceBuffer::alloc(0)?,
            d_h_readout: DeviceBuffer::alloc(0)?,
            d_logits: DeviceBuffer::alloc(0)?,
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
            self.release_token_buffers();
            return Err(e);
        }
        Ok(())
    }

    fn release_token_buffers(&mut self) {
        self.hidden = DeviceBuffer::empty();
        self.normed = DeviceBuffer::empty();
        self.act_q = DeviceBuffer::empty();
        self.act_scales = DeviceBuffer::empty();
        self.mixer_out = DeviceBuffer::empty();
        self.work_arena = DeviceBuffer::empty();
        self.token_ids_gpu = DeviceBuffer::empty();
        self.cap_tokens = 0;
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

        // Always-live buffers (allocated to t_pad for zero-copy cuBLASLt alignment!)
        self.hidden.ensure_capacity(t_pad * h * 2)?;
        self.normed.ensure_capacity(t_pad * h * 2)?;
        if quant != QuantMode::Bf16 {
            self.act_q.ensure_capacity(t_pad * h.max(inter))?;
            self.act_scales
                .ensure_capacity(t_pad * std::mem::size_of::<f32>())?;
        }
        self.mixer_out.ensure_capacity(t_pad * h * 2)?;

        // Phase A: GDN layout inside work_arena (gdn_core aliases gdn_qkvz at offset 0)
        let mut gdn_off = align256(t_pad * (cd + vd) * 2);
        let off_gdn_q = gdn_off;
        gdn_off += align256(t_pad * kd * 2);
        let off_gdn_k = gdn_off;
        gdn_off += align256(t_pad * kd * 2);
        let off_gdn_v = gdn_off;
        gdn_off += align256(t_pad * vd * 2);
        let off_gdn_z = gdn_off;
        gdn_off += align256(t_pad * vd * 2);
        let off_gdn_a = gdn_off;
        gdn_off += align256(t_pad * vh * 2);
        let off_gdn_b = gdn_off;
        gdn_off += align256(t_pad * vh * 2);

        // Phase B: FullAttn layout inside work_arena (attn_out aliases attn_qkv_raw at offset 0)
        let qkv_raw_w = qh * 2 * hd + 2 * kvh * hd;
        let mut attn_off = align256(t_pad * qkv_raw_w * 2);
        let off_attn_q = attn_off;
        attn_off += align256(t_pad * qh * hd * 2);
        let off_attn_gate = attn_off;
        attn_off += align256(t_pad * qh * hd * 2);
        let off_attn_k_suf = attn_off;
        attn_off += align256(t_pad * kvh * hd * 2);
        let off_attn_v_suf = attn_off;
        attn_off += align256(t_pad * kvh * hd * 2);

        // Phase C: MLP layout inside work_arena
        let mut mlp_off = align256(t_pad * 2 * inter * 2);
        let off_mlp_mid = mlp_off;
        // bf16 SwiGLU output for the down projection (BF16 and INT8 modes; FP8 quantizes it fused)
        if quant != QuantMode::Fp8 {
            mlp_off += align256(t_pad * inter * 2);
        }

        let arena_bytes = gdn_off.max(attn_off).max(mlp_off);
        self.work_arena.ensure_capacity(arena_bytes)?;
        self.off_gdn_q = off_gdn_q;
        self.off_gdn_k = off_gdn_k;
        self.off_gdn_v = off_gdn_v;
        self.off_gdn_z = off_gdn_z;
        self.off_gdn_a = off_gdn_a;
        self.off_gdn_b = off_gdn_b;
        self.off_attn_q = off_attn_q;
        self.off_attn_gate = off_attn_gate;
        self.off_attn_k_suf = off_attn_k_suf;
        self.off_attn_v_suf = off_attn_v_suf;
        self.off_mlp_mid = off_mlp_mid;

        self.token_ids_gpu
            .ensure_capacity(t_pad * std::mem::size_of::<u32>())?;
        self.pinned_embeds.ensure_capacity(t_pad * h * 2)?;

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
        self.d_cu
            .ensure_capacity((num_branches + 1) * std::mem::size_of::<i32>())?;
        self.d_tok2br
            .ensure_capacity(total_t * std::mem::size_of::<i32>())?;
        self.d_prefix_lens
            .ensure_capacity(num_branches * std::mem::size_of::<i32>())?;
        self.d_pos
            .ensure_capacity(total_t * std::mem::size_of::<i32>())?;
        self.d_ends
            .ensure_capacity(num_branches * std::mem::size_of::<i32>())?;
        self.d_ptr_table
            .ensure_capacity(n_ptr_tables * num_branches * std::mem::size_of::<*const c_void>())?;
        self.d_h_readout
            .ensure_capacity(num_branches * h * std::mem::size_of::<f32>())?;
        self.d_logits
            .ensure_capacity(num_branches * n_slots * std::mem::size_of::<f32>())?;
        Ok(())
    }

    #[inline]
    fn arena_ptr(&self, off: usize) -> *const c_void {
        unsafe { (self.work_arena.as_ptr() as *const u8).add(off) as *const c_void }
    }

    #[inline]
    fn arena_mut(&self, off: usize) -> *mut c_void {
        unsafe { (self.work_arena.as_mut_ptr() as *mut u8).add(off) as *mut c_void }
    }

    #[inline]
    fn gdn_qkvz_ptr(&self) -> *const c_void {
        self.arena_ptr(0)
    }
    #[inline]
    fn gdn_qkvz_mut(&self) -> *mut c_void {
        self.arena_mut(0)
    }
    #[inline]
    fn gdn_core_ptr(&self) -> *const c_void {
        self.arena_ptr(0)
    }
    #[inline]
    fn gdn_core_mut(&self) -> *mut c_void {
        self.arena_mut(0)
    }
    #[inline]
    fn gdn_q_ptr(&self) -> *const c_void {
        self.arena_ptr(self.off_gdn_q)
    }
    #[inline]
    fn gdn_q_mut(&self) -> *mut c_void {
        self.arena_mut(self.off_gdn_q)
    }
    #[inline]
    fn gdn_k_ptr(&self) -> *const c_void {
        self.arena_ptr(self.off_gdn_k)
    }
    #[inline]
    fn gdn_k_mut(&self) -> *mut c_void {
        self.arena_mut(self.off_gdn_k)
    }
    #[inline]
    fn gdn_v_ptr(&self) -> *const c_void {
        self.arena_ptr(self.off_gdn_v)
    }
    #[inline]
    fn gdn_v_mut(&self) -> *mut c_void {
        self.arena_mut(self.off_gdn_v)
    }
    #[inline]
    fn gdn_z_ptr(&self) -> *const c_void {
        self.arena_ptr(self.off_gdn_z)
    }
    #[inline]
    fn gdn_z_mut(&self) -> *mut c_void {
        self.arena_mut(self.off_gdn_z)
    }
    #[inline]
    fn gdn_a_ptr(&self) -> *const c_void {
        self.arena_ptr(self.off_gdn_a)
    }
    #[inline]
    fn gdn_a_mut(&self) -> *mut c_void {
        self.arena_mut(self.off_gdn_a)
    }
    #[inline]
    fn gdn_b_ptr(&self) -> *const c_void {
        self.arena_ptr(self.off_gdn_b)
    }
    #[inline]
    fn gdn_b_mut(&self) -> *mut c_void {
        self.arena_mut(self.off_gdn_b)
    }

    #[inline]
    fn attn_qkv_raw_ptr(&self) -> *const c_void {
        self.arena_ptr(0)
    }
    #[inline]
    fn attn_qkv_raw_mut(&self) -> *mut c_void {
        self.arena_mut(0)
    }
    #[inline]
    fn attn_out_ptr(&self) -> *const c_void {
        self.arena_ptr(0)
    }
    #[inline]
    fn attn_out_mut(&self) -> *mut c_void {
        self.arena_mut(0)
    }
    #[inline]
    fn attn_q_ptr(&self) -> *const c_void {
        self.arena_ptr(self.off_attn_q)
    }
    #[inline]
    fn attn_q_mut(&self) -> *mut c_void {
        self.arena_mut(self.off_attn_q)
    }
    #[inline]
    fn attn_gate_ptr(&self) -> *const c_void {
        self.arena_ptr(self.off_attn_gate)
    }
    #[inline]
    fn attn_gate_mut(&self) -> *mut c_void {
        self.arena_mut(self.off_attn_gate)
    }
    #[inline]
    fn attn_k_suf_ptr(&self) -> *const c_void {
        self.arena_ptr(self.off_attn_k_suf)
    }
    #[inline]
    fn attn_k_suf_mut(&self) -> *mut c_void {
        self.arena_mut(self.off_attn_k_suf)
    }
    #[inline]
    fn attn_v_suf_ptr(&self) -> *const c_void {
        self.arena_ptr(self.off_attn_v_suf)
    }
    #[inline]
    fn attn_v_suf_mut(&self) -> *mut c_void {
        self.arena_mut(self.off_attn_v_suf)
    }

    #[inline]
    fn mlp_gate_up_ptr(&self) -> *const c_void {
        self.arena_ptr(0)
    }
    #[inline]
    fn mlp_gate_up_mut(&self) -> *mut c_void {
        self.arena_mut(0)
    }
    #[inline]
    fn mlp_mid_ptr(&self) -> *const c_void {
        self.arena_ptr(self.off_mlp_mid)
    }
    #[inline]
    fn mlp_mid_mut(&self) -> *mut c_void {
        self.arena_mut(self.off_mlp_mid)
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
    pub stream: CudaStream,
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
        let stream = CudaStream::new()?;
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
            scratch: ScratchBuffers::new()?,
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
        match &self.weights.embed_tokens {
            EmbedStorage::Gpu(table) => {
                self.scratch
                    .token_ids_gpu
                    .copy_from_host_async(token_ids, &self.stream)?;
                unsafe {
                    cuda_check(
                        ffi::tusk_embed_gather_bf16(
                            table.as_ptr(),
                            self.scratch.token_ids_gpu.as_ptr() as *const u32,
                            self.scratch.hidden.as_mut_ptr(),
                            t as i32,
                            h as i32,
                            self.cfg.text.vocab_size as i32,
                            self.stream.raw(),
                        ),
                        "embed_gather_bf16",
                    )?;
                }
            }
            EmbedStorage::CpuMmap {
                ptr,
                vocab_size,
                hidden_size,
                ..
            } => {
                let row_bytes = hidden_size * 2;
                let total_bytes = t * row_bytes;
                let dst = self.scratch.pinned_embeds.as_mut_slice(total_bytes);
                let base = *ptr;
                let vmax = *vocab_size;
                for (i, &tid) in token_ids.iter().enumerate() {
                    let tid = tid as usize;
                    if tid >= vmax {
                        bail!("token id {tid} out of vocab range {vmax}");
                    }
                    unsafe {
                        std::ptr::copy_nonoverlapping(
                            base.add(tid * row_bytes),
                            dst.as_mut_ptr().add(i * row_bytes),
                            row_bytes,
                        );
                    }
                }
                self.scratch.hidden.copy_from_host_async(
                    self.scratch.pinned_embeds.as_slice(total_bytes),
                    &self.stream,
                )?;
            }
        }
        Ok(())
    }

    /// Runs a linear layer (`BF16`, `FP8 W8A8`, or `INT8 W8A8`) reading from `x_bf16` (for BF16)
    /// or `(x_q, x_scales)` (for FP8/INT8) into `y_bf16`. `m_cap` is the pre-padded row capacity
    /// (`align16(m)`) so cuBLASLt runs directly in-place with zero D2D pad/unpad copies.
    fn run_linear(
        cublas: &CublasContext,
        stream: &CudaStream,
        w: &LinearWeight,
        x_bf16: *const c_void,
        x_q: *const c_void,
        x_scales: *const f32,
        y_bf16: *mut c_void,
        m: usize,
        m_cap: usize,
        label: &str,
    ) -> Result<()> {
        if w.quant == QuantMode::Int8 {
            // INT8 activations are Hadamard-rotated to match the weights (see quant.cu). Every
            // producer writes the activation as bf16 in INT8 mode; quantize it here.
            unsafe {
                cuda_check(
                    ffi::tusk_hadamard_quantize_rows_int8(
                        x_bf16,
                        x_q as *mut c_void,
                        x_scales as *mut f32,
                        m as i32,
                        m_cap as i32,
                        w.in_features as i32,
                        stream.raw(),
                    ),
                    "hadamard_quantize_activations",
                )?;
            }
        }
        let rc = unsafe {
            match w.quant {
                QuantMode::Bf16 => ffi::tusk_gemm_bf16(
                    cublas.raw(),
                    x_bf16,
                    w.data.as_ptr(),
                    y_bf16,
                    m as i32,
                    w.out_features as i32,
                    w.in_features as i32,
                    stream.raw(),
                ),
                QuantMode::Fp8 => ffi::tusk_gemm_fp8_w8a8(
                    cublas.raw(),
                    x_q,
                    x_scales,
                    w.data.as_ptr(),
                    w.scales.as_ref().unwrap().as_ptr() as *const f32,
                    y_bf16,
                    m as i32,
                    m_cap as i32,
                    w.out_features as i32,
                    w.in_features as i32,
                    stream.raw(),
                ),
                QuantMode::Int8 => ffi::tusk_gemm_int8_w8a8(
                    cublas.raw(),
                    x_q,
                    x_scales,
                    w.data.as_ptr(),
                    w.scales.as_ref().unwrap().as_ptr() as *const f32,
                    y_bf16,
                    m as i32,
                    m_cap as i32,
                    w.out_features as i32,
                    w.in_features as i32,
                    stream.raw(),
                ),
            }
        };
        if rc != 0 {
            bail!(
                "GEMM failed in {label} (quant={}, rc={rc}, M={m}, N={}, K={})",
                w.quant.name(),
                w.out_features,
                w.in_features
            );
        }
        if w.quant != QuantMode::Bf16 {
            debug_dump_linear(
                stream,
                label,
                x_q,
                x_scales,
                y_bf16 as *const c_void,
                (m, w.out_features, w.in_features),
            )?;
        }
        Ok(())
    }

    fn quantize_activations(
        quant: QuantMode,
        x_bf16: *const c_void,
        xq: *mut c_void,
        sx: *mut f32,
        m: usize,
        m_pad: usize,
        k: usize,
        stream: &CudaStream,
    ) -> Result<()> {
        match quant {
            QuantMode::Bf16 => Ok(()),
            QuantMode::Fp8 => unsafe {
                cuda_check(
                    ffi::tusk_quantize_tokens_fp8(
                        x_bf16,
                        xq,
                        sx,
                        m as i32,
                        m_pad as i32,
                        k as i32,
                        stream.raw(),
                    ),
                    "quantize_tokens_fp8",
                )
            },
            // INT8 quantizes (with the Hadamard rotation) inside `run_linear`.
            QuantMode::Int8 => Ok(()),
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
            let d_vis_pos = DeviceBuffer::from_slice(&vis_positions)?;
            unsafe {
                cuda_check(
                    ffi::tusk_scatter_vision_embeds(
                        self.scratch.hidden.as_mut_ptr(),
                        vis_embeds.as_ptr(),
                        d_vis_pos.as_ptr() as *const i32,
                        vis_positions.len() as i32,
                        self.cfg.text.hidden_size as i32,
                        self.stream.raw(),
                    ),
                    "scatter_vision_embeds",
                )?;
            }
            // Wait for scatter before dropping temporary vis_embeds/d_vis_pos
            self.stream.synchronize()?;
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
        let d_pos_t = DeviceBuffer::from_slice(&pos_t)?;
        let d_pos_h = DeviceBuffer::from_slice(&pos_h)?;
        let d_pos_w = DeviceBuffer::from_slice(&pos_w)?;
        let d_cu_prefix = DeviceBuffer::from_slice(&[0i32, p_len as i32])?;

        let h = self.cfg.text.hidden_size;
        let inter = self.cfg.text.intermediate_size;
        let eps = self.cfg.text.rms_norm_eps;
        let qh = self.cfg.text.num_attention_heads;
        let kvh = self.cfg.text.num_key_value_heads;
        let hd = self.cfg.text.head_dim;
        let rot_dim = self.cfg.text.rotary_dim();
        let [_, sec1, sec2] = self.cfg.text.rope_parameters.mrope_section;
        let rope_theta = self.cfg.text.rope_parameters.rope_theta;
        let is_causal = match self.cfg.full_attention_mode {
            FullAttentionMode::BlockBidirectional => 0i32,
            FullAttentionMode::Causal => 1i32,
        };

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
        let qcode = if bf16_acts {
            ffi::TUSK_QUANT_BF16
        } else {
            qmode.ffi_code()
        };

        // 4. Decoder layers (32 for elephant-1)
        for (li, layer) in self.weights.layers.iter().enumerate() {
            // Fused residual add of previous layer's MLP down_proj (li > 0) + input RMSNorm + quant!
            let need_bf16_norm = matches!(layer.mixer, TokenMixerWeights::Gdn(_)) || bf16_acts;
            let prev_mlp_delta = if li > 0 {
                self.scratch.mixer_out.as_ptr()
            } else {
                std::ptr::null()
            };
            unsafe {
                cuda_check(
                    ffi::tusk_rmsnorm_zc_fused(
                        self.scratch.hidden.as_mut_ptr(),
                        prev_mlp_delta,
                        layer.input_layernorm_w.as_ptr(),
                        if need_bf16_norm {
                            self.scratch.normed.as_mut_ptr()
                        } else {
                            std::ptr::null_mut()
                        },
                        self.scratch.act_q.as_mut_ptr(),
                        self.scratch.act_scales.as_mut_ptr() as *mut f32,
                        p_len as i32,
                        p_pad as i32,
                        h as i32,
                        eps,
                        qcode,
                        self.stream.raw(),
                    ),
                    "prefix.input_layernorm",
                )?;
            }
            debug_dump_bf16(
                &self.stream,
                &self.scratch.hidden,
                p_len,
                h,
                &format!("prefix_L{li:02}"),
            )?;

            match &layer.mixer {
                TokenMixerWeights::Gdn(gdn) => {
                    // Fused qkvz_proj [P, 12288]
                    Self::run_linear(
                        &self.cublas,
                        &self.stream,
                        &gdn.qkvz_proj,
                        self.scratch.normed.as_ptr(),
                        self.scratch.act_q.as_ptr(),
                        self.scratch.act_scales.as_ptr() as *const f32,
                        self.scratch.gdn_qkvz_mut(),
                        p_len,
                        p_pad,
                        "prefix.gdn.qkvz_proj",
                    )?;
                    // Fused batch-invariant BF16 gate projections: in_proj_a [P, 32] & in_proj_b [P, 32]
                    unsafe {
                        cuda_check(
                            ffi::tusk_gdn_ab_proj_bf16(
                                self.scratch.normed.as_ptr(),
                                gdn.in_proj_a.as_ptr(),
                                gdn.in_proj_b.as_ptr(),
                                self.scratch.gdn_a_mut(),
                                self.scratch.gdn_b_mut(),
                                p_len as i32,
                                vh_gdn as i32,
                                h as i32,
                                self.stream.raw(),
                            ),
                            "prefix.gdn.ab_proj",
                        )?;
                    }

                    // Allocate prefix conv state [conv_dim, 3] bf16 & recurrent state [vh, 128, 128] fp32
                    let conv_state = DeviceBuffer::alloc(cd * 3 * 2)?;
                    let rec_state =
                        DeviceBuffer::alloc(vh_gdn * 128 * 128 * std::mem::size_of::<f32>())?;
                    cache_bytes += conv_state.len_bytes() + rec_state.len_bytes();

                    unsafe {
                        cuda_check(
                            ffi::tusk_gdn_conv1d_prefix(
                                self.scratch.gdn_qkvz_ptr(),
                                gdn.conv1d_w.as_ptr(),
                                conv_state.as_mut_ptr(),
                                self.scratch.gdn_q_mut(),
                                self.scratch.gdn_k_mut(),
                                self.scratch.gdn_v_mut(),
                                self.scratch.gdn_z_mut(),
                                p_len as i32,
                                kd as i32,
                                vd as i32,
                                self.stream.raw(),
                            ),
                            "prefix.gdn_conv1d",
                        )?;
                        cuda_check(
                            ffi::tusk_gdn_recurrence(
                                self.scratch.gdn_q_ptr(),
                                self.scratch.gdn_k_ptr(),
                                self.scratch.gdn_v_ptr(),
                                self.scratch.gdn_a_ptr(),
                                self.scratch.gdn_b_ptr(),
                                gdn.a_log.as_ptr(),
                                gdn.dt_bias.as_ptr(),
                                d_cu_prefix.as_ptr() as *const i32,
                                std::ptr::null(),
                                rec_state.as_mut_ptr() as *mut f32,
                                self.scratch.gdn_core_mut(),
                                1,
                                kh_gdn as i32,
                                vh_gdn as i32,
                                self.stream.raw(),
                            ),
                            "prefix.gdn_recurrence",
                        )?;
                        cuda_check(
                            ffi::tusk_rmsnorm_gated_quant(
                                self.scratch.gdn_core_ptr(),
                                self.scratch.gdn_z_ptr(),
                                gdn.norm_w.as_ptr(),
                                if bf16_acts {
                                    self.scratch.normed.as_mut_ptr()
                                } else {
                                    std::ptr::null_mut()
                                },
                                self.scratch.act_q.as_mut_ptr(),
                                self.scratch.act_scales.as_mut_ptr() as *mut f32,
                                p_len as i32,
                                p_pad as i32,
                                vh_gdn as i32,
                                v_dim_head as i32,
                                eps,
                                qcode,
                                self.stream.raw(),
                            ),
                            "prefix.gdn_rmsnorm_gated",
                        )?;
                    }

                    Self::run_linear(
                        &self.cublas,
                        &self.stream,
                        &gdn.out_proj,
                        self.scratch.normed.as_ptr(),
                        self.scratch.act_q.as_ptr(),
                        self.scratch.act_scales.as_ptr() as *const f32,
                        self.scratch.mixer_out.as_mut_ptr(),
                        p_len,
                        p_pad,
                        "prefix.gdn.out_proj",
                    )?;

                    gdn_conv.push(conv_state);
                    gdn_recurrent.push(rec_state);
                }
                TokenMixerWeights::FullAttn(attn) => {
                    Self::run_linear(
                        &self.cublas,
                        &self.stream,
                        &attn.qkv_proj,
                        self.scratch.normed.as_ptr(),
                        self.scratch.act_q.as_ptr(),
                        self.scratch.act_scales.as_ptr() as *const f32,
                        self.scratch.attn_qkv_raw_mut(),
                        p_len,
                        p_pad,
                        "prefix.attn.qkv_proj",
                    )?;

                    // Allocate head-major KV cache [kvh, P, 256] bf16
                    let k_cache = DeviceBuffer::alloc(kvh * p_len * hd * 2)?;
                    let v_cache = DeviceBuffer::alloc(kvh * p_len * hd * 2)?;
                    cache_bytes += k_cache.len_bytes() + v_cache.len_bytes();

                    unsafe {
                        cuda_check(
                            ffi::tusk_attn_qkv_prep(
                                self.scratch.attn_qkv_raw_ptr(),
                                attn.q_norm_w.as_ptr(),
                                attn.k_norm_w.as_ptr(),
                                d_pos_t.as_ptr() as *const i32,
                                d_pos_h.as_ptr() as *const i32,
                                d_pos_w.as_ptr() as *const i32,
                                self.scratch.attn_q_mut(),
                                self.scratch.attn_gate_mut(),
                                k_cache.as_mut_ptr(),
                                v_cache.as_mut_ptr(),
                                p_len as i32,
                                qh as i32,
                                kvh as i32,
                                hd as i32,
                                rot_dim as i32,
                                sec1 as i32,
                                sec2 as i32,
                                rope_theta,
                                eps,
                                1, // head-major prefix cache!
                                self.stream.raw(),
                            ),
                            "prefix.attn_qkv_prep",
                        )?;
                        cuda_check(
                            ffi::tusk_attn_prefill_d256(
                                self.scratch.attn_q_ptr(),
                                self.scratch.attn_gate_ptr(),
                                k_cache.as_ptr(),
                                v_cache.as_ptr(),
                                self.scratch.attn_out_mut(),
                                p_len as i32,
                                qh as i32,
                                kvh as i32,
                                is_causal,
                                self.stream.raw(),
                            ),
                            "prefix.attn_prefill",
                        )?;
                    }

                    Self::quantize_activations(
                        qmode,
                        self.scratch.attn_out_ptr(),
                        self.scratch.act_q.as_mut_ptr(),
                        self.scratch.act_scales.as_mut_ptr() as *mut f32,
                        p_len,
                        p_pad,
                        qh * hd,
                        &self.stream,
                    )?;
                    Self::run_linear(
                        &self.cublas,
                        &self.stream,
                        &attn.o_proj,
                        self.scratch.attn_out_ptr(),
                        self.scratch.act_q.as_ptr(),
                        self.scratch.act_scales.as_ptr() as *const f32,
                        self.scratch.mixer_out.as_mut_ptr(),
                        p_len,
                        p_pad,
                        "prefix.attn.o_proj",
                    )?;

                    full_k.push(k_cache);
                    full_v.push(v_cache);
                }
            }

            // Fused residual += mixer_out + post_attention_layernorm + dynamic quant -> gate_up_proj
            unsafe {
                cuda_check(
                    ffi::tusk_rmsnorm_zc_fused(
                        self.scratch.hidden.as_mut_ptr(),
                        self.scratch.mixer_out.as_ptr(),
                        layer.post_attention_layernorm_w.as_ptr(),
                        if bf16_acts {
                            self.scratch.normed.as_mut_ptr()
                        } else {
                            std::ptr::null_mut()
                        },
                        self.scratch.act_q.as_mut_ptr(),
                        self.scratch.act_scales.as_mut_ptr() as *mut f32,
                        p_len as i32,
                        p_pad as i32,
                        h as i32,
                        eps,
                        qcode,
                        self.stream.raw(),
                    ),
                    "prefix.post_attention_layernorm",
                )?;
            }

            Self::run_linear(
                &self.cublas,
                &self.stream,
                &layer.gate_up_proj,
                self.scratch.normed.as_ptr(),
                self.scratch.act_q.as_ptr(),
                self.scratch.act_scales.as_ptr() as *const f32,
                self.scratch.mlp_gate_up_mut(),
                p_len,
                p_pad,
                "prefix.mlp.gate_up",
            )?;

            unsafe {
                cuda_check(
                    ffi::tusk_swiglu_quant(
                        self.scratch.mlp_gate_up_ptr(),
                        if bf16_acts {
                            self.scratch.mlp_mid_mut()
                        } else {
                            std::ptr::null_mut()
                        },
                        self.scratch.act_q.as_mut_ptr(),
                        self.scratch.act_scales.as_mut_ptr() as *mut f32,
                        p_len as i32,
                        p_pad as i32,
                        inter as i32,
                        qcode,
                        self.stream.raw(),
                    ),
                    "prefix.mlp.swiglu",
                )?;
            }

            // down_proj writes into mixer_out, which is fused as `delta` into next layer's input_layernorm!
            Self::run_linear(
                &self.cublas,
                &self.stream,
                &layer.down_proj,
                self.scratch.mlp_mid_ptr(),
                self.scratch.act_q.as_ptr(),
                self.scratch.act_scales.as_ptr() as *const f32,
                self.scratch.mixer_out.as_mut_ptr(),
                p_len,
                p_pad,
                "prefix.mlp.down",
            )?;
        }

        // Ensure prefix cache buffers are completely populated before releasing temporary pos buffers
        self.stream.synchronize()?;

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
        let max_branch_len: usize = branches
            .iter()
            .map(|b| b.suffix_ids.len())
            .max()
            .unwrap_or(0);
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

        // Pack all per-layer pointer tables into ONE contiguous H2D transfer (ZERO cudaMalloc/cudaFree!)
        let mut host_ptrs: Vec<*const c_void> = Vec::with_capacity(n_ptr_tables * num_branches);
        for fl in 0..n_full {
            for br in branches {
                host_ptrs.push(br.prefix.full_k[fl].as_ptr());
            }
        }
        for fl in 0..n_full {
            for br in branches {
                host_ptrs.push(br.prefix.full_v[fl].as_ptr());
            }
        }
        for gl in 0..n_gdn {
            for br in branches {
                host_ptrs.push(br.prefix.gdn_recurrent[gl].as_ptr());
            }
        }
        for gl in 0..n_gdn {
            for br in branches {
                host_ptrs.push(br.prefix.gdn_conv[gl].as_ptr());
            }
        }

        self.scratch
            .d_cu
            .copy_from_host_async(&cu_seqlens, &self.stream)?;
        self.scratch
            .d_tok2br
            .copy_from_host_async(&token_to_branch, &self.stream)?;
        self.scratch
            .d_prefix_lens
            .copy_from_host_async(&prefix_lens, &self.stream)?;
        self.scratch
            .d_pos
            .copy_from_host_async(&pos_1d, &self.stream)?;
        self.scratch
            .d_ends
            .copy_from_host_async(&end_indices, &self.stream)?;
        self.scratch
            .d_ptr_table
            .copy_from_host_async(&host_ptrs, &self.stream)?;

        let ptr_base = self.scratch.d_ptr_table.as_ptr() as *const *const c_void;
        let ptr_table =
            |slot: usize| -> *const *const c_void { unsafe { ptr_base.add(slot * num_branches) } };

        let inter = self.cfg.text.intermediate_size;
        let eps = self.cfg.text.rms_norm_eps;
        let qh = self.cfg.text.num_attention_heads;
        let kvh = self.cfg.text.num_key_value_heads;
        let hd = self.cfg.text.head_dim;
        let rot_dim = self.cfg.text.rotary_dim();
        let [_, sec1, sec2] = self.cfg.text.rope_parameters.mrope_section;
        let rope_theta = self.cfg.text.rope_parameters.rope_theta;
        let is_causal = match self.cfg.full_attention_mode {
            FullAttentionMode::BlockBidirectional => 0i32,
            FullAttentionMode::Causal => 1i32,
        };

        let kd = self.cfg.text.gdn_key_dim();
        let vd = self.cfg.text.gdn_value_dim();
        let kh_gdn = self.cfg.text.linear_num_key_heads;
        let vh_gdn = self.cfg.text.linear_num_value_heads;
        let v_dim_head = self.cfg.text.linear_value_head_dim;

        let qmode = self.weights.quant_mode;
        // Fused kernels quantize activations for FP8; for BF16 and INT8 they write bf16 (INT8
        // quantizes with a Hadamard rotation in `run_linear`).
        let bf16_acts = qmode != QuantMode::Fp8;
        let qcode = if bf16_acts {
            ffi::TUSK_QUANT_BF16
        } else {
            qmode.ffi_code()
        };

        let mut gdn_idx = 0usize;
        let mut full_idx = 0usize;

        for (li, layer) in self.weights.layers.iter().enumerate() {
            // Fused residual add of previous layer's MLP down_proj (li > 0) + input RMSNorm + quant!
            let need_bf16_norm = matches!(layer.mixer, TokenMixerWeights::Gdn(_)) || bf16_acts;
            let prev_mlp_delta = if li > 0 {
                self.scratch.mixer_out.as_ptr()
            } else {
                std::ptr::null()
            };
            unsafe {
                cuda_check(
                    ffi::tusk_rmsnorm_zc_fused(
                        self.scratch.hidden.as_mut_ptr(),
                        prev_mlp_delta,
                        layer.input_layernorm_w.as_ptr(),
                        if need_bf16_norm {
                            self.scratch.normed.as_mut_ptr()
                        } else {
                            std::ptr::null_mut()
                        },
                        self.scratch.act_q.as_mut_ptr(),
                        self.scratch.act_scales.as_mut_ptr() as *mut f32,
                        total_t as i32,
                        t_pad as i32,
                        h as i32,
                        eps,
                        qcode,
                        self.stream.raw(),
                    ),
                    "suffix.input_layernorm",
                )?;
            }
            debug_dump_bf16(
                &self.stream,
                &self.scratch.hidden,
                total_t,
                h,
                &format!("suffix_L{li:02}"),
            )?;

            match &layer.mixer {
                TokenMixerWeights::Gdn(gdn) => {
                    Self::run_linear(
                        &self.cublas,
                        &self.stream,
                        &gdn.qkvz_proj,
                        self.scratch.normed.as_ptr(),
                        self.scratch.act_q.as_ptr(),
                        self.scratch.act_scales.as_ptr() as *const f32,
                        self.scratch.gdn_qkvz_mut(),
                        total_t,
                        t_pad,
                        "suffix.gdn.qkvz_proj",
                    )?;
                    // Fused batch-invariant BF16 gate projections: in_proj_a [T, 32] & in_proj_b [T, 32]
                    unsafe {
                        cuda_check(
                            ffi::tusk_gdn_ab_proj_bf16(
                                self.scratch.normed.as_ptr(),
                                gdn.in_proj_a.as_ptr(),
                                gdn.in_proj_b.as_ptr(),
                                self.scratch.gdn_a_mut(),
                                self.scratch.gdn_b_mut(),
                                total_t as i32,
                                vh_gdn as i32,
                                h as i32,
                                self.stream.raw(),
                            ),
                            "suffix.gdn.ab_proj",
                        )?;
                    }

                    let rec_ptrs = ptr_table(2 * n_full + gdn_idx) as *const *const f32;
                    let conv_ptrs = ptr_table(2 * n_full + n_gdn + gdn_idx);

                    unsafe {
                        cuda_check(
                            ffi::tusk_gdn_conv1d_suffix_ragged(
                                self.scratch.gdn_qkvz_ptr(),
                                gdn.conv1d_w.as_ptr(),
                                self.scratch.d_cu.as_ptr() as *const i32,
                                self.scratch.d_tok2br.as_ptr() as *const i32,
                                conv_ptrs,
                                self.scratch.gdn_q_mut(),
                                self.scratch.gdn_k_mut(),
                                self.scratch.gdn_v_mut(),
                                self.scratch.gdn_z_mut(),
                                total_t as i32,
                                kd as i32,
                                vd as i32,
                                self.stream.raw(),
                            ),
                            "suffix.gdn_conv1d",
                        )?;
                        // Zero-copy read-only initial_state, output_final_state = NULL!
                        cuda_check(
                            ffi::tusk_gdn_recurrence(
                                self.scratch.gdn_q_ptr(),
                                self.scratch.gdn_k_ptr(),
                                self.scratch.gdn_v_ptr(),
                                self.scratch.gdn_a_ptr(),
                                self.scratch.gdn_b_ptr(),
                                gdn.a_log.as_ptr(),
                                gdn.dt_bias.as_ptr(),
                                self.scratch.d_cu.as_ptr() as *const i32,
                                rec_ptrs,
                                std::ptr::null_mut(),
                                self.scratch.gdn_core_mut(),
                                num_branches as i32,
                                kh_gdn as i32,
                                vh_gdn as i32,
                                self.stream.raw(),
                            ),
                            "suffix.gdn_recurrence",
                        )?;
                        cuda_check(
                            ffi::tusk_rmsnorm_gated_quant(
                                self.scratch.gdn_core_ptr(),
                                self.scratch.gdn_z_ptr(),
                                gdn.norm_w.as_ptr(),
                                if bf16_acts {
                                    self.scratch.normed.as_mut_ptr()
                                } else {
                                    std::ptr::null_mut()
                                },
                                self.scratch.act_q.as_mut_ptr(),
                                self.scratch.act_scales.as_mut_ptr() as *mut f32,
                                total_t as i32,
                                t_pad as i32,
                                vh_gdn as i32,
                                v_dim_head as i32,
                                eps,
                                qcode,
                                self.stream.raw(),
                            ),
                            "suffix.gdn_rmsnorm_gated",
                        )?;
                    }

                    Self::run_linear(
                        &self.cublas,
                        &self.stream,
                        &gdn.out_proj,
                        self.scratch.normed.as_ptr(),
                        self.scratch.act_q.as_ptr(),
                        self.scratch.act_scales.as_ptr() as *const f32,
                        self.scratch.mixer_out.as_mut_ptr(),
                        total_t,
                        t_pad,
                        "suffix.gdn.out_proj",
                    )?;
                    gdn_idx += 1;
                }
                TokenMixerWeights::FullAttn(attn) => {
                    Self::run_linear(
                        &self.cublas,
                        &self.stream,
                        &attn.qkv_proj,
                        self.scratch.normed.as_ptr(),
                        self.scratch.act_q.as_ptr(),
                        self.scratch.act_scales.as_ptr() as *const f32,
                        self.scratch.attn_qkv_raw_mut(),
                        total_t,
                        t_pad,
                        "suffix.attn.qkv_proj",
                    )?;
                    let fk_ptrs = ptr_table(full_idx);
                    let fv_ptrs = ptr_table(n_full + full_idx);
                    unsafe {
                        // Suffix positions are 1D (T == H == W == pos_1d)
                        cuda_check(
                            ffi::tusk_attn_qkv_prep(
                                self.scratch.attn_qkv_raw_ptr(),
                                attn.q_norm_w.as_ptr(),
                                attn.k_norm_w.as_ptr(),
                                self.scratch.d_pos.as_ptr() as *const i32,
                                self.scratch.d_pos.as_ptr() as *const i32,
                                self.scratch.d_pos.as_ptr() as *const i32,
                                self.scratch.attn_q_mut(),
                                self.scratch.attn_gate_mut(),
                                self.scratch.attn_k_suf_mut(),
                                self.scratch.attn_v_suf_mut(),
                                total_t as i32,
                                qh as i32,
                                kvh as i32,
                                hd as i32,
                                rot_dim as i32,
                                sec1 as i32,
                                sec2 as i32,
                                rope_theta,
                                eps,
                                0, // token-major for ragged suffixes
                                self.stream.raw(),
                            ),
                            "suffix.attn_qkv_prep",
                        )?;
                        cuda_check(
                            ffi::tusk_attn_suffix_splitkv_d256(
                                self.scratch.attn_q_ptr(),
                                self.scratch.attn_gate_ptr(),
                                self.scratch.attn_k_suf_ptr(),
                                self.scratch.attn_v_suf_ptr(),
                                self.scratch.d_cu.as_ptr() as *const i32,
                                self.scratch.d_prefix_lens.as_ptr() as *const i32,
                                fk_ptrs,
                                fv_ptrs,
                                self.scratch.attn_out_mut(),
                                num_branches as i32,
                                max_branch_len as i32,
                                qh as i32,
                                kvh as i32,
                                is_causal,
                                self.stream.raw(),
                            ),
                            "suffix.attn_splitkv",
                        )?;
                    }
                    Self::quantize_activations(
                        qmode,
                        self.scratch.attn_out_ptr(),
                        self.scratch.act_q.as_mut_ptr(),
                        self.scratch.act_scales.as_mut_ptr() as *mut f32,
                        total_t,
                        t_pad,
                        qh * hd,
                        &self.stream,
                    )?;
                    Self::run_linear(
                        &self.cublas,
                        &self.stream,
                        &attn.o_proj,
                        self.scratch.attn_out_ptr(),
                        self.scratch.act_q.as_ptr(),
                        self.scratch.act_scales.as_ptr() as *const f32,
                        self.scratch.mixer_out.as_mut_ptr(),
                        total_t,
                        t_pad,
                        "suffix.attn.o_proj",
                    )?;
                    full_idx += 1;
                }
            }

            // Fused residual += mixer_out + post_attention_layernorm + quant
            unsafe {
                cuda_check(
                    ffi::tusk_rmsnorm_zc_fused(
                        self.scratch.hidden.as_mut_ptr(),
                        self.scratch.mixer_out.as_ptr(),
                        layer.post_attention_layernorm_w.as_ptr(),
                        if bf16_acts {
                            self.scratch.normed.as_mut_ptr()
                        } else {
                            std::ptr::null_mut()
                        },
                        self.scratch.act_q.as_mut_ptr(),
                        self.scratch.act_scales.as_mut_ptr() as *mut f32,
                        total_t as i32,
                        t_pad as i32,
                        h as i32,
                        eps,
                        qcode,
                        self.stream.raw(),
                    ),
                    "suffix.post_attention_layernorm",
                )?;
            }

            Self::run_linear(
                &self.cublas,
                &self.stream,
                &layer.gate_up_proj,
                self.scratch.normed.as_ptr(),
                self.scratch.act_q.as_ptr(),
                self.scratch.act_scales.as_ptr() as *const f32,
                self.scratch.mlp_gate_up_mut(),
                total_t,
                t_pad,
                "suffix.mlp.gate_up",
            )?;

            unsafe {
                cuda_check(
                    ffi::tusk_swiglu_quant(
                        self.scratch.mlp_gate_up_ptr(),
                        if bf16_acts {
                            self.scratch.mlp_mid_mut()
                        } else {
                            std::ptr::null_mut()
                        },
                        self.scratch.act_q.as_mut_ptr(),
                        self.scratch.act_scales.as_mut_ptr() as *mut f32,
                        total_t as i32,
                        t_pad as i32,
                        inter as i32,
                        qcode,
                        self.stream.raw(),
                    ),
                    "suffix.mlp.swiglu",
                )?;
            }

            // down_proj writes into mixer_out, fused as `delta` into next layer's input_layernorm
            // (and into gather_final_norm_f32 after the last layer)!
            Self::run_linear(
                &self.cublas,
                &self.stream,
                &layer.down_proj,
                self.scratch.mlp_mid_ptr(),
                self.scratch.act_q.as_ptr(),
                self.scratch.act_scales.as_ptr() as *const f32,
                self.scratch.mixer_out.as_mut_ptr(),
                total_t,
                t_pad,
                "suffix.mlp.down",
            )?;
        }

        // Gather ONLY the `num_branches` final readout tokens (fusing last layer's residual add + final RMSNorm) in fp32!
        unsafe {
            cuda_check(
                ffi::tusk_gather_final_norm_f32(
                    self.scratch.hidden.as_ptr(),
                    self.scratch.mixer_out.as_ptr(),
                    self.weights.final_norm_w.as_ptr(),
                    self.scratch.d_ends.as_ptr() as *const i32,
                    self.scratch.d_h_readout.as_mut_ptr() as *mut f32,
                    num_branches as i32,
                    h as i32,
                    eps,
                    self.stream.raw(),
                ),
                "suffix.gather_final_norm",
            )?;
        }

        // Batch-invariant fp32 readout against 4 MiB slot_w [256, 4096]
        unsafe {
            cuda_check(
                ffi::tusk_slot_readout_f32(
                    self.scratch.d_h_readout.as_ptr() as *const f32,
                    self.weights.slot_w_f32.as_ptr() as *const f32,
                    self.scratch.d_logits.as_mut_ptr() as *mut f32,
                    num_branches as i32,
                    n_slots_all as i32,
                    h as i32,
                    self.stream.raw(),
                ),
                "suffix.slot_readout_f32",
            )?;
        }

        let mut host_logits = vec![0.0f32; num_branches * n_slots_all];
        self.scratch
            .d_logits
            .copy_to_host_async(&mut host_logits, &self.stream)?;

        let mut host_hidden_opt = if return_hidden_f32 {
            let mut buf = vec![0.0f32; num_branches * h];
            self.scratch
                .d_h_readout
                .copy_to_host_async(&mut buf, &self.stream)?;
            Some(buf)
        } else {
            None
        };

        // Synchronize BEFORE dropping stack-allocated H2D source Vecs (cu_seqlens, host_ptrs, etc.)
        self.stream.synchronize()?;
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
        drop((
            cu_seqlens,
            token_to_branch,
            prefix_lens,
            pos_1d,
            end_indices,
            host_ptrs,
        ));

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
