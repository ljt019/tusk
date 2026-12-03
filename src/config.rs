#![allow(dead_code)]
use anyhow::{Context, Result, bail};
use serde::Deserialize;
use std::collections::HashMap;
use std::path::{Path, PathBuf};

#[derive(Debug, Clone, Copy, PartialEq, Eq, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum LayerType {
    LinearAttention,
    FullAttention,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum FullAttentionMode {
    BlockBidirectional,
    Causal,
}

#[derive(Debug, Clone, Deserialize)]
pub struct RopeParameters {
    #[serde(default = "default_true")]
    pub mrope_interleaved: bool,
    #[serde(default = "default_mrope_section")]
    pub mrope_section: [usize; 3],
    #[serde(default = "default_partial_rotary")]
    pub partial_rotary_factor: f32,
    #[serde(default = "default_rope_theta")]
    pub rope_theta: f64,
    #[serde(default = "default_rope_type")]
    pub rope_type: String,
}

fn default_true() -> bool {
    true
}
fn default_mrope_section() -> [usize; 3] {
    [11, 11, 10]
}
fn default_partial_rotary() -> f32 {
    0.25
}
fn default_rope_theta() -> f64 {
    10_000_000.0
}
fn default_rope_type() -> String {
    "default".to_string()
}

#[derive(Debug, Clone, Deserialize)]
pub struct TextConfig {
    pub hidden_size: usize,
    pub intermediate_size: usize,
    pub num_hidden_layers: usize,
    pub num_attention_heads: usize,
    pub num_key_value_heads: usize,
    pub head_dim: usize,
    pub vocab_size: usize,
    pub rms_norm_eps: f32,
    pub layer_types: Vec<LayerType>,
    pub linear_conv_kernel_dim: usize,
    pub linear_key_head_dim: usize,
    pub linear_num_key_heads: usize,
    pub linear_value_head_dim: usize,
    pub linear_num_value_heads: usize,
    #[serde(default = "default_true")]
    pub attn_output_gate: bool,
    #[serde(default)]
    pub attention_bias: bool,
    #[serde(default = "default_partial_rotary")]
    pub partial_rotary_factor: f32,
    pub rope_parameters: RopeParameters,
    #[serde(default = "default_eos")]
    pub eos_token_id: u32,
    #[serde(default = "default_max_pos")]
    pub max_position_embeddings: usize,
}

fn default_eos() -> u32 {
    248044
}
fn default_max_pos() -> usize {
    262144
}

impl TextConfig {
    pub fn rotary_dim(&self) -> usize {
        let factor = self.rope_parameters.partial_rotary_factor;
        ((self.head_dim as f32) * factor).round() as usize
    }

    pub fn num_full_attention_layers(&self) -> usize {
        self.layer_types
            .iter()
            .filter(|&&t| t == LayerType::FullAttention)
            .count()
    }

    pub fn num_linear_attention_layers(&self) -> usize {
        self.layer_types
            .iter()
            .filter(|&&t| t == LayerType::LinearAttention)
            .count()
    }

    pub fn gdn_key_dim(&self) -> usize {
        self.linear_num_key_heads * self.linear_key_head_dim
    }

    pub fn gdn_value_dim(&self) -> usize {
        self.linear_num_value_heads * self.linear_value_head_dim
    }

    pub fn gdn_conv_dim(&self) -> usize {
        self.gdn_key_dim() * 2 + self.gdn_value_dim()
    }
}

#[derive(Debug, Clone, Deserialize)]
pub struct VisionRopeParameters {
    #[serde(default = "default_vis_theta")]
    pub rope_theta: f64,
    #[serde(default = "default_axial")]
    pub rope_type: String,
}

fn default_vis_theta() -> f64 {
    10000.0
}
fn default_axial() -> String {
    "axial".to_string()
}

#[derive(Debug, Clone, Deserialize)]
pub struct VisionConfig {
    pub depth: usize,
    pub hidden_size: usize,
    pub intermediate_size: usize,
    pub num_heads: usize,
    pub in_channels: usize,
    pub patch_size: usize,
    pub temporal_patch_size: usize,
    pub spatial_merge_size: usize,
    pub num_position_embeddings: usize,
    pub out_hidden_size: usize,
    #[serde(default = "default_vis_rope")]
    pub rope_parameters: VisionRopeParameters,
}

fn default_vis_rope() -> VisionRopeParameters {
    VisionRopeParameters {
        rope_theta: 10000.0,
        rope_type: "axial".to_string(),
    }
}

impl VisionConfig {
    pub fn head_dim(&self) -> usize {
        self.hidden_size / self.num_heads
    }

    pub fn num_grid_per_side(&self) -> usize {
        (self.num_position_embeddings as f64).sqrt().round() as usize
    }

    pub fn patch_input_dim(&self) -> usize {
        self.in_channels * self.temporal_patch_size * self.patch_size * self.patch_size
    }

    pub fn merger_in_dim(&self) -> usize {
        self.hidden_size * self.spatial_merge_size * self.spatial_merge_size
    }
}

#[derive(Debug, Clone, Deserialize)]
pub struct AttentionOverrides {
    pub full_attention: String,
    #[serde(default = "default_causal_str")]
    pub linear_attention: String,
}

fn default_causal_str() -> String {
    "causal".to_string()
}

#[derive(Debug, Clone, Deserialize)]
pub struct ModelingOverrides {
    pub attention: AttentionOverrides,
    #[serde(default = "default_slot_lm")]
    pub readout: String,
    #[serde(default = "default_256")]
    pub n_slots: usize,
}

fn default_slot_lm() -> String {
    "slot_lm".to_string()
}
fn default_256() -> usize {
    256
}

#[derive(Debug, Clone, Deserialize)]
pub struct RawModelConfig {
    pub model_type: String,
    pub text_config: TextConfig,
    pub vision_config: Option<VisionConfig>,
    #[serde(default = "default_image_tok")]
    pub image_token_id: u32,
    #[serde(default = "default_video_tok")]
    pub video_token_id: u32,
    #[serde(default = "default_vis_start")]
    pub vision_start_token_id: u32,
    #[serde(default = "default_vis_end")]
    pub vision_end_token_id: u32,
    pub modeling_overrides: Option<ModelingOverrides>,
}

fn default_image_tok() -> u32 {
    248056
}
fn default_video_tok() -> u32 {
    248057
}
fn default_vis_start() -> u32 {
    248053
}
fn default_vis_end() -> u32 {
    248054
}

#[derive(Debug, Clone, Deserialize)]
pub struct ReadoutJson {
    #[serde(default = "default_slot_lm")]
    pub readout: String,
    #[serde(default = "default_256")]
    pub n_slots: usize,
    pub attention: Option<String>,
}

#[derive(Debug, Clone, Deserialize)]
pub struct ImageProcessorSize {
    #[serde(default = "default_shortest")]
    pub shortest_edge: usize,
    #[serde(default = "default_longest")]
    pub longest_edge: usize,
}

fn default_shortest() -> usize {
    65536
}
fn default_longest() -> usize {
    16777216
}

#[derive(Debug, Clone, Deserialize)]
pub struct ImageProcessorConfig {
    #[serde(default = "default_mean")]
    pub image_mean: [f32; 3],
    #[serde(default = "default_std")]
    pub image_std: [f32; 3],
    #[serde(default = "default_patch_size")]
    pub patch_size: usize,
    #[serde(default = "default_merge_size")]
    pub merge_size: usize,
    #[serde(default = "default_temporal_patch")]
    pub temporal_patch_size: usize,
    #[serde(default = "default_size")]
    pub size: ImageProcessorSize,
}

fn default_mean() -> [f32; 3] {
    [0.5, 0.5, 0.5]
}
fn default_std() -> [f32; 3] {
    [0.5, 0.5, 0.5]
}
fn default_patch_size() -> usize {
    16
}
fn default_merge_size() -> usize {
    2
}
fn default_temporal_patch() -> usize {
    2
}
fn default_size() -> ImageProcessorSize {
    ImageProcessorSize {
        shortest_edge: 65536,
        longest_edge: 16777216,
    }
}

/// `video_processor` section of `processor_config.json` (transformers' Qwen3VLVideoProcessor).
#[derive(Debug, Clone, Deserialize)]
pub struct VideoProcessorConfig {
    #[serde(default = "default_mean")]
    pub image_mean: [f32; 3],
    #[serde(default = "default_std")]
    pub image_std: [f32; 3],
    #[serde(default = "default_patch_size")]
    pub patch_size: usize,
    #[serde(default = "default_merge_size")]
    pub merge_size: usize,
    #[serde(default = "default_temporal_patch")]
    pub temporal_patch_size: usize,
    #[serde(default = "default_video_size")]
    pub size: ImageProcessorSize,
    /// Per-frame cap in merged vision tokens, applied with `cap_pixels_per_frame` (qev sets it).
    #[serde(default = "default_max_video_tokens")]
    pub max_video_tokens: usize,
}

fn default_video_size() -> ImageProcessorSize {
    ImageProcessorSize {
        shortest_edge: 4096,
        longest_edge: 25165824,
    }
}

fn default_max_video_tokens() -> usize {
    768
}

impl Default for VideoProcessorConfig {
    fn default() -> Self {
        Self {
            image_mean: default_mean(),
            image_std: default_std(),
            patch_size: default_patch_size(),
            merge_size: default_merge_size(),
            temporal_patch_size: default_temporal_patch(),
            size: default_video_size(),
            max_video_tokens: default_max_video_tokens(),
        }
    }
}

#[derive(Debug, Clone, Deserialize)]
struct RawProcessorConfig {
    image_processor: ImageProcessorConfig,
    #[serde(default)]
    video_processor: Option<VideoProcessorConfig>,
}

#[derive(Debug, Clone, Default, Deserialize)]
pub struct CalibrationConfig {
    #[serde(default)]
    pub temperatures: HashMap<String, f64>,
    #[serde(default)]
    pub source: String,
    /// Prompt version the temperatures were fitted against (written by qev's `Calibration.save`).
    #[serde(default)]
    pub prompt_version: Option<String>,
}

impl CalibrationConfig {
    /// Loads a qev `calibration.json` (`{"temperatures": {"kind" | "kind:K": T}, ...}`). Like qev,
    /// `source` is the file it was loaded from.
    pub fn load(path: &Path) -> Result<Self> {
        let text = std::fs::read_to_string(path)
            .with_context(|| format!("failed to read calibration file {}", path.display()))?;
        let mut cal: CalibrationConfig = serde_json::from_str(&text)
            .with_context(|| format!("failed to parse calibration file {}", path.display()))?;
        for (key, t) in &cal.temperatures {
            if !(t.is_finite() && *t > 0.0) {
                bail!(
                    "calibration {}: temperature {key:?} must be a positive number, got {t}",
                    path.display()
                );
            }
        }
        if let Some(v) = &cal.prompt_version
            && v != crate::prompt::PROMPT_VERSION
        {
            tracing::warn!(
                "calibration {} was fitted for prompt version {v:?}, but tusk renders {:?}",
                path.display(),
                crate::prompt::PROMPT_VERSION
            );
        }
        cal.source = path.display().to_string();
        Ok(cal)
    }

    pub fn none() -> Self {
        Self {
            source: "none".to_string(),
            ..Self::default()
        }
    }

    pub fn temperature(&self, kind: &str, k: usize) -> f64 {
        if let Some(&t) = self.temperatures.get(&format!("{kind}:{k}")) {
            return t;
        }
        if let Some(&t) = self.temperatures.get(kind) {
            return t;
        }
        1.0
    }
}

#[derive(Debug, Clone)]
pub struct ModelConfig {
    pub model_dir: PathBuf,
    pub model_type: String,
    pub text: TextConfig,
    pub vision: Option<VisionConfig>,
    pub image_processor: ImageProcessorConfig,
    pub video_processor: VideoProcessorConfig,
    pub image_token_id: u32,
    pub video_token_id: u32,
    pub vision_start_token_id: u32,
    pub vision_end_token_id: u32,
    pub full_attention_mode: FullAttentionMode,
    pub n_slots: usize,
    pub calibration: CalibrationConfig,
}

impl ModelConfig {
    pub fn load(model_spec: &str) -> Result<Self> {
        let model_dir = resolve_model_dir(model_spec)?;
        let cfg_path = model_dir.join("config.json");
        let raw_text = std::fs::read_to_string(&cfg_path)
            .with_context(|| format!("failed to read {}", cfg_path.display()))?;
        let raw: RawModelConfig = serde_json::from_str(&raw_text)
            .with_context(|| format!("failed to parse {}", cfg_path.display()))?;

        if raw.model_type != "qwen3_5" {
            bail!(
                "tusk is built for qwen3_5 (baselabs/elephant-1), got model_type={:?}",
                raw.model_type
            );
        }
        if raw.text_config.layer_types.len() != raw.text_config.num_hidden_layers {
            bail!(
                "layer_types len {} != num_hidden_layers {}",
                raw.text_config.layer_types.len(),
                raw.text_config.num_hidden_layers
            );
        }

        // Readout + attention mode (ALWAYS loaded from resolved local model_dir — fixes qev's Hub-ID fallback bug!)
        let readout_path = model_dir.join("readout.json");
        let readout_json: Option<ReadoutJson> = if readout_path.exists() {
            let s = std::fs::read_to_string(&readout_path)?;
            Some(serde_json::from_str(&s)?)
        } else {
            None
        };

        let (full_attention_mode, readout_kind, n_slots) =
            match (&raw.modeling_overrides, &readout_json) {
                (Some(ov), rj) => {
                    let mode = match ov.attention.full_attention.as_str() {
                        "block_bidirectional" => FullAttentionMode::BlockBidirectional,
                        "causal" => FullAttentionMode::Causal,
                        other => bail!(
                            "unsupported modeling_overrides.attention.full_attention={other:?}"
                        ),
                    };
                    if ov.attention.linear_attention != "causal" {
                        bail!(
                            "unsupported linear_attention mask {:?} (expected 'causal')",
                            ov.attention.linear_attention
                        );
                    }
                    let rk = rj
                        .as_ref()
                        .map(|r| r.readout.clone())
                        .unwrap_or_else(|| ov.readout.clone());
                    let ns = rj.as_ref().map(|r| r.n_slots).unwrap_or(ov.n_slots);
                    (mode, rk, ns)
                }
                (None, Some(rj)) => {
                    let mode = match rj.attention.as_deref() {
                        Some("noncausal") | Some("block_bidirectional") => {
                            FullAttentionMode::BlockBidirectional
                        }
                        _ => FullAttentionMode::Causal,
                    };
                    (mode, rj.readout.clone(), rj.n_slots)
                }
                (None, None) => (FullAttentionMode::Causal, "slot_lm".to_string(), 256),
            };

        if readout_kind != "slot_lm" {
            bail!("tusk supports slot_lm readout (elephant-1), got {readout_kind:?}");
        }

        let proc_path = model_dir.join("processor_config.json");
        let raw_proc = if proc_path.exists() {
            let s = std::fs::read_to_string(&proc_path)?;
            Some(serde_json::from_str::<RawProcessorConfig>(&s)?)
        } else {
            None
        };
        let video_processor = raw_proc
            .as_ref()
            .and_then(|p| p.video_processor.clone())
            .unwrap_or_default();
        if video_processor.temporal_patch_size != crate::media::VIDEO_TEMPORAL_PATCH {
            bail!(
                "unsupported video temporal_patch_size {} (tusk requires {})",
                video_processor.temporal_patch_size,
                crate::media::VIDEO_TEMPORAL_PATCH
            );
        }
        let image_processor = if let Some(p) = raw_proc {
            p.image_processor
        } else {
            ImageProcessorConfig {
                image_mean: default_mean(),
                image_std: default_std(),
                patch_size: raw
                    .vision_config
                    .as_ref()
                    .map(|v| v.patch_size)
                    .unwrap_or(16),
                merge_size: raw
                    .vision_config
                    .as_ref()
                    .map(|v| v.spatial_merge_size)
                    .unwrap_or(2),
                temporal_patch_size: raw
                    .vision_config
                    .as_ref()
                    .map(|v| v.temporal_patch_size)
                    .unwrap_or(2),
                size: default_size(),
            }
        };

        let cal_path = model_dir.join("calibration.json");
        let calibration = if cal_path.exists() {
            CalibrationConfig::load(&cal_path)?
        } else {
            CalibrationConfig::none()
        };

        if !raw.text_config.rope_parameters.mrope_interleaved {
            bail!(
                "mrope_interleaved=false is not supported; tusk kernels require Qwen3.5 interleaved M-RoPE"
            );
        }
        if raw.text_config.head_dim != 256 {
            bail!(
                "unsupported full-attention head_dim={} (tusk attention kernels require 256)",
                raw.text_config.head_dim
            );
        }
        if raw.text_config.linear_key_head_dim != 128
            || raw.text_config.linear_value_head_dim != 128
            || raw.text_config.linear_conv_kernel_dim != 4
        {
            bail!(
                "unsupported GDN geometry (k_dim={}, v_dim={}, conv_k={}); tusk requires (128, 128, 4)",
                raw.text_config.linear_key_head_dim,
                raw.text_config.linear_value_head_dim,
                raw.text_config.linear_conv_kernel_dim
            );
        }

        Ok(Self {
            model_dir,
            model_type: raw.model_type,
            text: raw.text_config,
            vision: raw.vision_config,
            image_processor,
            video_processor,
            image_token_id: raw.image_token_id,
            video_token_id: raw.video_token_id,
            vision_start_token_id: raw.vision_start_token_id,
            vision_end_token_id: raw.vision_end_token_id,
            full_attention_mode,
            n_slots,
            calibration,
        })
    }
}

/// Resolves either a local directory path or a HuggingFace repo ID (`org/repo`) cached in
/// `$HF_HUB_CACHE` / `$HF_HOME/hub` / `~/.cache/huggingface/hub`.
pub fn resolve_model_dir(spec: &str) -> Result<PathBuf> {
    let p = Path::new(spec);
    if p.exists() && p.is_dir() {
        return Ok(p.to_path_buf());
    }

    let hub_dir = if let Ok(v) = std::env::var("HF_HUB_CACHE") {
        PathBuf::from(v)
    } else if let Ok(v) = std::env::var("HF_HOME") {
        PathBuf::from(v).join("hub")
    } else if let Ok(home) = std::env::var("HOME") {
        PathBuf::from(home).join(".cache/huggingface/hub")
    } else {
        bail!("cannot resolve HF cache directory for {spec:?}");
    };

    let repo_dir = hub_dir.join(format!("models--{}", spec.replace('/', "--")));
    let refs_main = repo_dir.join("refs/main");
    if refs_main.exists() {
        let rev = std::fs::read_to_string(&refs_main)?.trim().to_string();
        let snap = repo_dir.join("snapshots").join(rev);
        if snap.exists() {
            return Ok(snap);
        }
    }

    let snapshots = repo_dir.join("snapshots");
    if snapshots.exists() {
        let mut entries: Vec<PathBuf> = std::fs::read_dir(&snapshots)?
            .filter_map(|e| e.ok().map(|e| e.path()))
            .filter(|p| p.is_dir())
            .collect();
        entries.sort();
        if let Some(last) = entries.pop() {
            return Ok(last);
        }
    }

    bail!(
        "model {spec:?} not found locally and not cached under {}. Run `hf download {spec}` first.",
        repo_dir.display()
    );
}
