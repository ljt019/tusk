use crate::config::{LayerType, ModelConfig};
use crate::cuda::{self, CudaSlice, CudaViewMut, GpuInfo, Stream};
use anyhow::{Context, Result, bail};
use half::bf16;
use rayon::prelude::*;
use serde::Deserialize;
use std::cell::RefCell;
use std::collections::HashMap;
use std::fs::File;
use std::os::unix::fs::FileExt;
use std::path::Path;
use std::sync::Arc;
use tracing::info;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum QuantMode {
    Bf16,
    Fp8,
    Int8,
}

impl QuantMode {
    /// The mode code the kernels take (`QUANT_*` in crates/tusk-kernels/src/common.rs).
    pub fn kernel_code(self) -> i32 {
        match self {
            QuantMode::Bf16 => 0,
            QuantMode::Fp8 => 1,
            QuantMode::Int8 => 2,
        }
    }

    pub fn name(self) -> &'static str {
        match self {
            QuantMode::Bf16 => "bf16",
            QuantMode::Fp8 => "fp8_w8a8",
            QuantMode::Int8 => "int8_w8a8",
        }
    }
}

/// Linear weight stored in either BF16, FP8 W8A8 (with fp32 per-row scales), or INT8 W8A8.
pub struct LinearWeight {
    pub data: LinearData,
    pub out_features: usize,
    pub in_features: usize,
    pub quant: QuantMode,
}

/// `[out_features, in_features]` weights: bf16, or FP8/INT8 bytes with fp32 per-row scales.
pub enum LinearData {
    Bf16(CudaSlice<bf16>),
    Quant {
        q: CudaSlice<u8>,
        scales: CudaSlice<f32>,
    },
}

impl LinearWeight {
    pub fn vram_bytes(&self) -> usize {
        match &self.data {
            LinearData::Bf16(w) => w.num_bytes(),
            LinearData::Quant { q, scales } => q.num_bytes() + scales.num_bytes(),
        }
    }
}

pub struct GdnLayerWeights {
    /// Concatenated `[in_proj_qkv (8192), in_proj_z (4096)]` -> `[12288, H]`
    pub qkvz_proj: LinearWeight,
    /// Small gate projections kept in BF16 (`32 < 128`)
    pub in_proj_a: CudaSlice<bf16>, // [num_v_heads, H] bf16
    pub in_proj_b: CudaSlice<bf16>, // [num_v_heads, H] bf16
    pub conv1d_w: CudaSlice<bf16>,  // [conv_dim, 4] bf16
    pub a_log: CudaSlice<bf16>,     // [num_v_heads] bf16
    pub dt_bias: CudaSlice<bf16>,   // [num_v_heads] bf16
    pub norm_w: CudaSlice<bf16>,    // [head_v_dim] bf16 (plain weight for Qwen3_5RMSNormGated)
    pub out_proj: LinearWeight,     // [H, value_dim]
}

pub struct FullAttnLayerWeights {
    /// Concatenated `[q_proj (q_heads*2*D), k_proj (kv_heads*D), v_proj (kv_heads*D)]` -> `[10240, H]`
    pub qkv_proj: LinearWeight,
    pub q_norm_w: CudaSlice<bf16>, // [head_dim] bf16 (zero-centered)
    pub k_norm_w: CudaSlice<bf16>, // [head_dim] bf16 (zero-centered)
    pub o_proj: LinearWeight,      // [H, q_heads * head_dim]
}

// One per decoder layer, built once: the size difference between the variants is irrelevant.
#[allow(clippy::large_enum_variant)]
pub enum TokenMixerWeights {
    Gdn(GdnLayerWeights),
    FullAttn(FullAttnLayerWeights),
}

pub struct DecoderLayerWeights {
    pub input_layernorm_w: CudaSlice<bf16>,
    pub mixer: TokenMixerWeights,
    pub post_attention_layernorm_w: CudaSlice<bf16>,
    /// Concatenated `[mlp.gate_proj, mlp.up_proj]` -> `[2 * inter, H]`
    pub gate_up_proj: LinearWeight,
    pub down_proj: LinearWeight, // [H, inter]
}

pub struct VisionBlockWeights {
    pub norm1_w: CudaSlice<bf16>,
    pub norm1_b: CudaSlice<bf16>,
    pub qkv_w: CudaSlice<bf16>,  // [3*1152, 1152] bf16
    pub qkv_b: CudaSlice<bf16>,  // [3*1152] bf16
    pub proj_w: CudaSlice<bf16>, // [1152, 1152] bf16
    pub proj_b: CudaSlice<bf16>, // [1152] bf16
    pub norm2_w: CudaSlice<bf16>,
    pub norm2_b: CudaSlice<bf16>,
    pub fc1_w: CudaSlice<bf16>, // [4304, 1152] bf16
    pub fc1_b: CudaSlice<bf16>, // [4304] bf16
    pub fc2_w: CudaSlice<bf16>, // [1152, 4304] bf16
    pub fc2_b: CudaSlice<bf16>, // [1152] bf16
}

pub struct VisionWeights {
    pub patch_embed_w: CudaSlice<bf16>, // [1152, 1536] bf16
    pub patch_embed_b: CudaSlice<bf16>, // [1152] bf16
    pub pos_embed: CudaSlice<bf16>,     // [2304, 1152] bf16
    pub blocks: Vec<VisionBlockWeights>,
    pub merger_norm_w: CudaSlice<bf16>, // [1152] bf16
    pub merger_norm_b: CudaSlice<bf16>, // [1152] bf16
    pub merger_fc1_w: CudaSlice<bf16>,  // [4608, 4608] bf16
    pub merger_fc1_b: CudaSlice<bf16>,  // [4608] bf16
    pub merger_fc2_w: CudaSlice<bf16>,  // [4096, 4608] bf16
    pub merger_fc2_b: CudaSlice<bf16>,  // [4096] bf16
}

/// A bf16 tensor left on disk and read on demand via positional `pread` (`read_exact_at`).
pub struct FileTensor {
    files: Arc<Vec<File>>,
    shard: usize,
    offset: u64,
    elems: usize,
}

impl FileTensor {
    /// Reads `dst.len()` bf16 elements starting at `elem_off`.
    pub fn read_bf16_at(&self, elem_off: usize, dst: &mut [bf16]) -> Result<()> {
        let Some(end) = elem_off.checked_add(dst.len()) else {
            bail!("tensor read offset overflow: {elem_off} + {}", dst.len());
        };
        if end > self.elems {
            bail!(
                "tensor read out of range: {elem_off}..{end} exceeds {} elements",
                self.elems
            );
        }
        if dst.is_empty() {
            return Ok(());
        }
        let byte_off = self.offset + (elem_off * size_of::<bf16>()) as u64;
        self.files[self.shard]
            .read_exact_at(bytemuck::cast_slice_mut(dst), byte_off)
            .context("reading bf16 tensor bytes from checkpoint")
    }
}

/// CPU-resident (file-backed) embedding table or GPU-resident embedding table.
pub enum EmbedStorage {
    Gpu(CudaSlice<bf16>),
    /// `embed_tokens.weight` (`[vocab_size, hidden_size]` bf16) read on demand via `pread`.
    Cpu {
        table: FileTensor,
        vocab_size: usize,
        hidden_size: usize,
    },
}

/// File-backed view of full `lm_head.weight` (`[vocab_size, hidden_size]` bf16), used ONLY when `?debug=1`.
pub struct CpuLmHead {
    table: FileTensor,
    pub vocab_size: usize,
    pub hidden_size: usize,
}

impl CpuLmHead {
    /// Computes exact `allowed_token_mass = exp(logsumexp(slot_logits) - logsumexp(all_vocab_logits))`
    /// on CPU in parallel using Rayon — zero GPU VRAM cost!
    pub fn compute_allowed_mass(&self, h_f32: &[f32], slot_logits: &[f64]) -> Result<f64> {
        const CHUNK_ROWS: usize = 256;
        let h = self.hidden_size;
        let v = self.vocab_size;
        let num_chunks = v.div_ceil(CHUNK_ROWS);

        // Compute logsumexp over all V vocab rows in parallel chunks via thread-safe `pread`.
        let (max_v, sum_exp_v, _) = (0..num_chunks)
            .into_par_iter()
            .try_fold(
                || (f64::NEG_INFINITY, 0.0f64, vec![bf16::ZERO; CHUNK_ROWS * h]),
                |(mut mx, mut se, mut buf), ci| -> Result<_> {
                    let row0 = ci * CHUNK_ROWS;
                    let rows = (v - row0).min(CHUNK_ROWS);
                    let chunk = &mut buf[..rows * h];
                    self.table.read_bf16_at(row0 * h, chunk)?;
                    for r in 0..rows {
                        let w_row = &chunk[r * h..(r + 1) * h];
                        let mut dot = 0.0f32;
                        for i in 0..h {
                            dot += h_f32[i] * w_row[i].to_f32();
                        }
                        let d = dot as f64;
                        if d > mx {
                            se = se * (mx - d).exp() + 1.0;
                            mx = d;
                        } else {
                            se += (d - mx).exp();
                        }
                    }
                    Ok((mx, se, buf))
                },
            )
            .try_reduce(
                || (f64::NEG_INFINITY, 0.0f64, Vec::new()),
                |(m1, s1, _), (m2, s2, _)| {
                    Ok(if m1 == f64::NEG_INFINITY {
                        (m2, s2, Vec::new())
                    } else if m2 == f64::NEG_INFINITY {
                        (m1, s1, Vec::new())
                    } else if m1 >= m2 {
                        (m1, s1 + s2 * (m2 - m1).exp(), Vec::new())
                    } else {
                        (m2, s2 + s1 * (m1 - m2).exp(), Vec::new())
                    })
                },
            )?;
        let lse_all = max_v + sum_exp_v.ln();

        let slot_max = slot_logits
            .iter()
            .copied()
            .fold(f64::NEG_INFINITY, f64::max);
        let lse_slot = slot_max
            + slot_logits
                .iter()
                .map(|&z| (z - slot_max).exp())
                .sum::<f64>()
                .ln();
        Ok((lse_slot - lse_all).exp().clamp(0.0, 1.0))
    }
}

pub struct ModelWeights {
    pub quant_mode: QuantMode,
    pub embed_tokens: EmbedStorage,
    pub layers: Vec<DecoderLayerWeights>,
    pub final_norm_w: CudaSlice<bf16>,
    /// `[n_slots (256), hidden_size (4096)]` in fp32 (4 MiB!)
    pub slot_w_f32: CudaSlice<f32>,
    pub cpu_lm_head: CpuLmHead,
    pub vision: Option<VisionWeights>,
    pub resident_vram_bytes: usize,
    pub num_quantized_layers: usize,
}

const MAX_HEADER_BYTES: u64 = 100 * 1024 * 1024;
const UPLOAD_CHUNK_ELEMS: usize = 16 * 1024 * 1024; // 32 MiB of bf16

#[derive(Deserialize)]
struct TensorHeader {
    dtype: String,
    shape: Vec<usize>,
    data_offsets: (u64, u64),
}

fn dtype_byte_size(dtype: &str) -> Result<usize> {
    match dtype {
        "BOOL" | "U8" | "I8" | "F8_E5M2" | "F8_E4M3" => Ok(1),
        "I16" | "U16" | "F16" | "BF16" => Ok(2),
        "I32" | "U32" | "F32" => Ok(4),
        "I64" | "U64" | "F64" => Ok(8),
        other => bail!("unsupported safetensors dtype {other:?}"),
    }
}

struct TensorLoc {
    shard: usize,
    offset: u64,
    len: usize,
    shape: Vec<usize>,
}

struct SafetensorsStore {
    files: Arc<Vec<File>>,
    index: HashMap<String, TensorLoc>,
    host_buf: RefCell<Vec<bf16>>,
}

impl SafetensorsStore {
    fn open(model_dir: &Path) -> Result<Self> {
        let single = model_dir.join("model.safetensors");
        let idx_file = model_dir.join("model.safetensors.index.json");

        let shard_paths: Vec<std::path::PathBuf> = if single.exists() {
            vec![single]
        } else if idx_file.exists() {
            let txt = std::fs::read_to_string(&idx_file)?;
            let parsed: serde_json::Value = serde_json::from_str(&txt)?;
            let wmap = parsed["weight_map"]
                .as_object()
                .context("missing weight_map in model.safetensors.index.json")?;
            let mut names: Vec<String> = wmap
                .values()
                .filter_map(|v| v.as_str().map(String::from))
                .collect();
            names.sort();
            names.dedup();
            names.into_iter().map(|n| model_dir.join(n)).collect()
        } else {
            bail!(
                "neither model.safetensors nor model.safetensors.index.json found in {}",
                model_dir.display()
            );
        };

        let mut files = Vec::with_capacity(shard_paths.len());
        let mut index = HashMap::new();

        for (shard_idx, path) in shard_paths.iter().enumerate() {
            let f =
                File::open(path).with_context(|| format!("failed to open {}", path.display()))?;
            let file_len = f.metadata()?.len();
            if file_len < 8 {
                bail!(
                    "safetensors shard {} is truncated (<8 bytes)",
                    path.display()
                );
            }
            let mut len_bytes = [0u8; 8];
            f.read_exact_at(&mut len_bytes, 0)?;
            let header_len = u64::from_le_bytes(len_bytes);
            if header_len > MAX_HEADER_BYTES || 8u64.saturating_add(header_len) > file_len {
                bail!(
                    "safetensors shard {} has invalid header length {header_len}",
                    path.display()
                );
            }
            let data_base = 8 + header_len;
            let mut header_buf = vec![0u8; header_len as usize];
            f.read_exact_at(&mut header_buf, 8)?;
            let entries: HashMap<String, serde_json::Value> =
                serde_json::from_slice(&header_buf)
                    .with_context(|| format!("invalid safetensors header in {}", path.display()))?;
            for (name, val) in entries {
                if name == "__metadata__" {
                    continue;
                }
                let h: TensorHeader = serde_json::from_value(val).with_context(|| {
                    format!("invalid tensor entry {name:?} in {}", path.display())
                })?;
                let (start, end) = h.data_offsets;
                if start > end || data_base.saturating_add(end) > file_len {
                    bail!(
                        "tensor {name:?} offsets {start}..{end} out of bounds in {}",
                        path.display()
                    );
                }
                let byte_len = usize::try_from(end - start)
                    .with_context(|| format!("tensor {name:?} byte length overflow"))?;
                let expected = h
                    .shape
                    .iter()
                    .try_fold(1usize, |acc, &d| acc.checked_mul(d))
                    .and_then(|n| n.checked_mul(dtype_byte_size(&h.dtype).ok()?))
                    .with_context(|| format!("tensor {name:?} shape/dtype overflow"))?;
                if byte_len != expected {
                    bail!(
                        "tensor {name:?} byte length {byte_len} != expected {expected} ({:?} {})",
                        h.shape,
                        h.dtype
                    );
                }
                index.insert(
                    name,
                    TensorLoc {
                        shard: shard_idx,
                        offset: data_base + start,
                        len: byte_len,
                        shape: h.shape,
                    },
                );
            }
            files.push(f);
        }

        Ok(Self {
            files: Arc::new(files),
            index,
            host_buf: RefCell::new(Vec::new()),
        })
    }

    fn tensor_loc(&self, name: &str) -> Result<&TensorLoc> {
        self.index
            .get(name)
            .with_context(|| format!("missing tensor {name:?} in checkpoint"))
    }

    /// A bf16 tensor left on disk, with its shape.
    fn file_tensor(&self, name: &str) -> Result<(FileTensor, Vec<usize>)> {
        let loc = self.tensor_loc(name)?;
        if !loc.len.is_multiple_of(size_of::<bf16>()) {
            bail!(
                "tensor {name:?} byte length {} is not bf16-aligned",
                loc.len
            );
        }
        let t = FileTensor {
            files: self.files.clone(),
            shard: loc.shard,
            offset: loc.offset,
            elems: loc.len / size_of::<bf16>(),
        };
        Ok((t, loc.shape.clone()))
    }

    fn has(&self, name: &str) -> bool {
        self.index.contains_key(name)
    }

    /// Streams a bf16 tensor from disk into `dst[elem_off..]` in aligned chunks, completing before
    /// returning so the reusable host staging buffer is safe to overwrite.
    fn stream_bf16_into(
        &self,
        loc: &TensorLoc,
        stream: &Stream,
        mut dst: CudaViewMut<'_, bf16>,
        elem_off: usize,
    ) -> Result<()> {
        if !loc.len.is_multiple_of(size_of::<bf16>()) {
            bail!("bf16 tensor byte length {} is not a multiple of 2", loc.len);
        }
        let total_elems = loc.len / size_of::<bf16>();
        let mut buf = self.host_buf.borrow_mut();
        let file = &self.files[loc.shard];
        let mut done = 0usize;
        while done < total_elems {
            let chunk = (total_elems - done).min(UPLOAD_CHUNK_ELEMS);
            if buf.len() < chunk {
                buf.resize(chunk, bf16::ZERO);
            }
            let slice = &mut buf[..chunk];
            let byte_off = loc.offset + (done * size_of::<bf16>()) as u64;
            file.read_exact_at(bytemuck::cast_slice_mut(slice), byte_off)
                .context("reading bf16 tensor chunk from checkpoint")?;
            cuda::write(
                stream,
                slice,
                dst.slice_mut(elem_off + done..elem_off + done + chunk),
            )?;
            stream.synchronize()?;
            done += chunk;
        }
        Ok(())
    }

    fn upload_bf16(&self, name: &str, stream: &Stream) -> Result<CudaSlice<bf16>> {
        let loc = self.tensor_loc(name)?;
        if !loc.len.is_multiple_of(size_of::<bf16>()) {
            bail!(
                "tensor {name:?} byte length {} is not bf16-aligned",
                loc.len
            );
        }
        let mut buf = cuda::alloc::<bf16>(stream, loc.len / size_of::<bf16>())?;
        self.stream_bf16_into(loc, stream, buf.as_view_mut(), 0)?;
        Ok(buf)
    }

    fn upload_linear(
        &self,
        names: &[&str],
        quant: QuantMode,
        stream: &Stream,
        staging: &mut CudaSlice<bf16>,
    ) -> Result<LinearWeight> {
        let mut total_out = 0usize;
        let mut in_dim = 0usize;
        let mut locs: Vec<&TensorLoc> = Vec::with_capacity(names.len());

        for &name in names {
            let loc = self.tensor_loc(name)?;
            if loc.shape.len() != 2 {
                bail!(
                    "expected 2D linear tensor for {name:?}, got {:?}",
                    loc.shape
                );
            }
            if in_dim == 0 {
                in_dim = loc.shape[1];
            } else if in_dim != loc.shape[1] {
                bail!(
                    "mismatched in_features concatenating {names:?}: {} vs {}",
                    in_dim,
                    loc.shape[1]
                );
            }
            total_out += loc.shape[0];
            locs.push(loc);
        }

        let elems = total_out * in_dim;
        let upload = |dst: &mut CudaSlice<bf16>| -> Result<()> {
            let mut elem_off = 0usize;
            for loc in &locs {
                self.stream_bf16_into(loc, stream, dst.as_view_mut(), elem_off)
                    .context("upload bf16 linear")?;
                elem_off += loc.len / size_of::<bf16>();
            }
            Ok(())
        };

        if quant == QuantMode::Bf16 {
            let mut dst = cuda::alloc::<bf16>(stream, elems)?;
            upload(&mut dst)?;
            return Ok(LinearWeight {
                data: LinearData::Bf16(dst),
                out_features: total_out,
                in_features: in_dim,
                quant,
            });
        }

        // Upload BF16 into reusable staging buffer, then quantize on GPU -> 1 byte/weight + fp32 row scale
        cuda::grow(stream, staging, elems)?;
        upload(staging)?;

        let mut q = cuda::alloc::<u8>(stream, elems)?;
        let mut scales = cuda::alloc::<f32>(stream, total_out)?;
        let w = staging.slice(..elems);
        match quant {
            QuantMode::Fp8 => cuda::quant::quantize_rows_fp8(
                w,
                q.as_view_mut(),
                scales.as_view_mut(),
                total_out,
                in_dim,
                stream,
            ),
            // INT8 weights are Hadamard-rotated along K; `run_linear` rotates activations to match.
            QuantMode::Int8 => cuda::quant::hadamard_quantize_rows_int8(
                w,
                q.as_view_mut(),
                scales.as_view_mut(),
                total_out,
                total_out,
                in_dim,
                stream,
            ),
            QuantMode::Bf16 => unreachable!(),
        }
        .context("quantize_rows")?;
        stream.synchronize()?;

        Ok(LinearWeight {
            data: LinearData::Quant { q, scales },
            out_features: total_out,
            in_features: in_dim,
            quant,
        })
    }
}

pub struct LoadOptions {
    pub quant: QuantMode,
    pub cpu_embed_override: Option<bool>,
    pub load_vision: bool,
    pub vram_budget_bytes: usize,
}

impl ModelWeights {
    pub fn load(
        cfg: &ModelConfig,
        gpu: &GpuInfo,
        slot_ids: &[u32],
        opts: &LoadOptions,
        stream: &Stream,
    ) -> Result<Self> {
        let store = SafetensorsStore::open(&cfg.model_dir)?;
        let quant_mode = opts.quant;
        if quant_mode == QuantMode::Fp8 && !gpu.supports_native_fp8() {
            bail!(
                "FP8 W8A8 requires sm_89+ (Ada/Blackwell), but device {} is sm_{}",
                gpu.device_id,
                gpu.sm_code()
            );
        }

        // Determine prefix: Qwen3_5ForConditionalGeneration uses `model.language_model.*`
        let lm_prefix = if store.has("model.language_model.embed_tokens.weight") {
            "model.language_model"
        } else {
            "model"
        };
        let embed_key = format!("{lm_prefix}.embed_tokens.weight");
        let layer_prefix = format!("{lm_prefix}.layers.");
        let layer_bytes: usize = store
            .index
            .iter()
            .filter(|(name, _)| name.starts_with(&layer_prefix))
            .map(|(_, loc)| loc.len)
            .sum();
        let vis_bytes: usize = if opts.load_vision && cfg.vision.is_some() {
            store
                .index
                .iter()
                .filter(|(name, _)| name.starts_with("model.visual."))
                .map(|(_, loc)| loc.len)
                .sum()
        } else {
            0
        };
        let embed_bytes = store.index.get(&embed_key).map_or(0, |loc| loc.len);

        // Auto-select CPU-resident embed_tokens when GPU weights + embeddings + 2 GiB headroom
        // would exceed this instance's effective VRAM budget.
        let eff_budget = opts.vram_budget_bytes.min(gpu.free_bytes);
        let est_non_embed_weights = if quant_mode == QuantMode::Bf16 {
            layer_bytes + vis_bytes
        } else {
            layer_bytes / 2 + vis_bytes
        };
        let cpu_embed = opts
            .cpu_embed_override
            .unwrap_or(est_non_embed_weights + embed_bytes + (2usize << 30) > eff_budget);

        info!(
            "loading weights from {} | arch=sm_{} | quant={} | cpu_embed={} | vision={}",
            cfg.model_dir.display(),
            gpu.sm_code(),
            quant_mode.name(),
            cpu_embed,
            opts.load_vision && cfg.vision.is_some()
        );

        if quant_mode == QuantMode::Bf16 {
            // Check up front rather than failing with an OOM halfway through the upload.
            let headroom = 1usize << 30; // activations, caches and workspaces
            if layer_bytes + headroom > eff_budget {
                bail!(
                    "--quant bf16 needs about {:.1} GiB of VRAM for the decoder layers alone, but \
                     the VRAM budget is {:.1} GiB; use --quant int8 (or fp8 on sm_89+)",
                    (layer_bytes + headroom) as f64 / (1u64 << 30) as f64,
                    eff_budget as f64 / (1u64 << 30) as f64
                );
            }
        }

        let mut resident = 0usize;
        let mut staging = cuda::alloc::<bf16>(stream, 0)?;

        // 1. embed_tokens
        let embed_tokens = if cpu_embed {
            let (table, shape) = store.file_tensor(&embed_key)?;
            EmbedStorage::Cpu {
                table,
                vocab_size: shape[0],
                hidden_size: shape[1],
            }
        } else {
            let buf = store.upload_bf16(&embed_key, stream)?;
            resident += buf.num_bytes();
            EmbedStorage::Gpu(buf)
        };

        // 2. lm_head -> extract ONLY the 256 slot rows in fp32 (4 MiB!), keep full lm_head on disk
        let lm_head_key = if store.has("lm_head.weight") {
            "lm_head.weight".to_string()
        } else {
            embed_key.clone()
        };
        let (lm_table, lm_shape) = store.file_tensor(&lm_head_key)?;
        let (vocab_size, hidden_size) = (lm_shape[0], lm_shape[1]);
        let mut row_buf = vec![bf16::ZERO; hidden_size];
        let mut slot_host_f32 = vec![0.0f32; slot_ids.len() * hidden_size];
        for (si, &tid) in slot_ids.iter().enumerate() {
            let tid = tid as usize;
            lm_table.read_bf16_at(tid * hidden_size, &mut row_buf)?;
            let dst = &mut slot_host_f32[si * hidden_size..(si + 1) * hidden_size];
            for j in 0..hidden_size {
                dst[j] = row_buf[j].to_f32();
            }
        }
        let slot_w_f32 = cuda::upload(stream, &slot_host_f32)?;
        resident += slot_w_f32.num_bytes();

        let cpu_lm_head = CpuLmHead {
            table: lm_table,
            vocab_size,
            hidden_size,
        };

        // 3. Final norm
        let final_norm_w = store.upload_bf16(&format!("{lm_prefix}.norm.weight"), stream)?;
        resident += final_norm_w.num_bytes();

        // 4. All decoder layers (32 for elephant-1)
        let mut layers = Vec::with_capacity(cfg.text.num_hidden_layers);
        let mut num_quantized_layers = 0usize;

        for (i, &ltype) in cfg.text.layer_types.iter().enumerate() {
            let p = format!("{lm_prefix}.layers.{i}");
            let input_layernorm_w =
                store.upload_bf16(&format!("{p}.input_layernorm.weight"), stream)?;
            let post_attention_layernorm_w =
                store.upload_bf16(&format!("{p}.post_attention_layernorm.weight"), stream)?;
            resident += input_layernorm_w.num_bytes() + post_attention_layernorm_w.num_bytes();

            let mixer = match ltype {
                LayerType::LinearAttention => {
                    let k_qkv = format!("{p}.linear_attn.in_proj_qkv.weight");
                    let k_z = format!("{p}.linear_attn.in_proj_z.weight");
                    let qkvz_proj = store.upload_linear(
                        &[k_qkv.as_str(), k_z.as_str()],
                        quant_mode,
                        stream,
                        &mut staging,
                    )?;
                    let k_out = format!("{p}.linear_attn.out_proj.weight");
                    let out_proj =
                        store.upload_linear(&[k_out.as_str()], quant_mode, stream, &mut staging)?;

                    let in_proj_a =
                        store.upload_bf16(&format!("{p}.linear_attn.in_proj_a.weight"), stream)?;
                    let in_proj_b =
                        store.upload_bf16(&format!("{p}.linear_attn.in_proj_b.weight"), stream)?;
                    let conv1d_w =
                        store.upload_bf16(&format!("{p}.linear_attn.conv1d.weight"), stream)?;
                    let a_log = store.upload_bf16(&format!("{p}.linear_attn.A_log"), stream)?;
                    let dt_bias = store.upload_bf16(&format!("{p}.linear_attn.dt_bias"), stream)?;
                    let norm_w =
                        store.upload_bf16(&format!("{p}.linear_attn.norm.weight"), stream)?;

                    resident += qkvz_proj.vram_bytes()
                        + out_proj.vram_bytes()
                        + in_proj_a.num_bytes()
                        + in_proj_b.num_bytes()
                        + conv1d_w.num_bytes()
                        + a_log.num_bytes()
                        + dt_bias.num_bytes()
                        + norm_w.num_bytes();
                    if quant_mode != QuantMode::Bf16 {
                        num_quantized_layers += 3; // in_proj_qkv + in_proj_z + out_proj
                    }

                    TokenMixerWeights::Gdn(GdnLayerWeights {
                        qkvz_proj,
                        in_proj_a,
                        in_proj_b,
                        conv1d_w,
                        a_log,
                        dt_bias,
                        norm_w,
                        out_proj,
                    })
                }
                LayerType::FullAttention => {
                    let k_q = format!("{p}.self_attn.q_proj.weight");
                    let k_k = format!("{p}.self_attn.k_proj.weight");
                    let k_v = format!("{p}.self_attn.v_proj.weight");
                    let qkv_proj = store.upload_linear(
                        &[k_q.as_str(), k_k.as_str(), k_v.as_str()],
                        quant_mode,
                        stream,
                        &mut staging,
                    )?;
                    let k_o = format!("{p}.self_attn.o_proj.weight");
                    let o_proj =
                        store.upload_linear(&[k_o.as_str()], quant_mode, stream, &mut staging)?;
                    let q_norm_w =
                        store.upload_bf16(&format!("{p}.self_attn.q_norm.weight"), stream)?;
                    let k_norm_w =
                        store.upload_bf16(&format!("{p}.self_attn.k_norm.weight"), stream)?;

                    resident += qkv_proj.vram_bytes()
                        + o_proj.vram_bytes()
                        + q_norm_w.num_bytes()
                        + k_norm_w.num_bytes();
                    if quant_mode != QuantMode::Bf16 {
                        num_quantized_layers += 4; // q + k + v + o
                    }

                    TokenMixerWeights::FullAttn(FullAttnLayerWeights {
                        qkv_proj,
                        q_norm_w,
                        k_norm_w,
                        o_proj,
                    })
                }
            };

            let k_gate = format!("{p}.mlp.gate_proj.weight");
            let k_up = format!("{p}.mlp.up_proj.weight");
            let gate_up_proj = store.upload_linear(
                &[k_gate.as_str(), k_up.as_str()],
                quant_mode,
                stream,
                &mut staging,
            )?;
            let k_down = format!("{p}.mlp.down_proj.weight");
            let down_proj =
                store.upload_linear(&[k_down.as_str()], quant_mode, stream, &mut staging)?;
            resident += gate_up_proj.vram_bytes() + down_proj.vram_bytes();
            if quant_mode != QuantMode::Bf16 {
                num_quantized_layers += 3; // gate + up + down
            }

            layers.push(DecoderLayerWeights {
                input_layernorm_w,
                mixer,
                post_attention_layernorm_w,
                gate_up_proj,
                down_proj,
            });
        }

        // Drop quantization staging buffer before loading vision tower to minimize peak VRAM
        drop(staging);

        // 5. Frozen Vision Tower (BF16)
        let vision = if opts.load_vision
            && cfg.vision.is_some()
            && store.has("model.visual.patch_embed.proj.weight")
        {
            let vcfg = cfg.vision.as_ref().unwrap();
            let patch_embed_w =
                store.upload_bf16("model.visual.patch_embed.proj.weight", stream)?;
            let patch_embed_b = store.upload_bf16("model.visual.patch_embed.proj.bias", stream)?;
            let pos_embed = store.upload_bf16("model.visual.pos_embed.weight", stream)?;
            resident +=
                patch_embed_w.num_bytes() + patch_embed_b.num_bytes() + pos_embed.num_bytes();

            let mut blocks = Vec::with_capacity(vcfg.depth);
            for b in 0..vcfg.depth {
                let vp = format!("model.visual.blocks.{b}");
                let norm1_w = store.upload_bf16(&format!("{vp}.norm1.weight"), stream)?;
                let norm1_b = store.upload_bf16(&format!("{vp}.norm1.bias"), stream)?;
                let qkv_w = store.upload_bf16(&format!("{vp}.attn.qkv.weight"), stream)?;
                let qkv_b = store.upload_bf16(&format!("{vp}.attn.qkv.bias"), stream)?;
                let proj_w = store.upload_bf16(&format!("{vp}.attn.proj.weight"), stream)?;
                let proj_b = store.upload_bf16(&format!("{vp}.attn.proj.bias"), stream)?;
                let norm2_w = store.upload_bf16(&format!("{vp}.norm2.weight"), stream)?;
                let norm2_b = store.upload_bf16(&format!("{vp}.norm2.bias"), stream)?;
                let fc1_w = store.upload_bf16(&format!("{vp}.mlp.linear_fc1.weight"), stream)?;
                let fc1_b = store.upload_bf16(&format!("{vp}.mlp.linear_fc1.bias"), stream)?;
                let fc2_w = store.upload_bf16(&format!("{vp}.mlp.linear_fc2.weight"), stream)?;
                let fc2_b = store.upload_bf16(&format!("{vp}.mlp.linear_fc2.bias"), stream)?;
                resident += norm1_w.num_bytes()
                    + norm1_b.num_bytes()
                    + qkv_w.num_bytes()
                    + qkv_b.num_bytes()
                    + proj_w.num_bytes()
                    + proj_b.num_bytes()
                    + norm2_w.num_bytes()
                    + norm2_b.num_bytes()
                    + fc1_w.num_bytes()
                    + fc1_b.num_bytes()
                    + fc2_w.num_bytes()
                    + fc2_b.num_bytes();

                blocks.push(VisionBlockWeights {
                    norm1_w,
                    norm1_b,
                    qkv_w,
                    qkv_b,
                    proj_w,
                    proj_b,
                    norm2_w,
                    norm2_b,
                    fc1_w,
                    fc1_b,
                    fc2_w,
                    fc2_b,
                });
            }

            let merger_norm_w = store.upload_bf16("model.visual.merger.norm.weight", stream)?;
            let merger_norm_b = store.upload_bf16("model.visual.merger.norm.bias", stream)?;
            let merger_fc1_w =
                store.upload_bf16("model.visual.merger.linear_fc1.weight", stream)?;
            let merger_fc1_b = store.upload_bf16("model.visual.merger.linear_fc1.bias", stream)?;
            let merger_fc2_w =
                store.upload_bf16("model.visual.merger.linear_fc2.weight", stream)?;
            let merger_fc2_b = store.upload_bf16("model.visual.merger.linear_fc2.bias", stream)?;
            resident += merger_norm_w.num_bytes()
                + merger_norm_b.num_bytes()
                + merger_fc1_w.num_bytes()
                + merger_fc1_b.num_bytes()
                + merger_fc2_w.num_bytes()
                + merger_fc2_b.num_bytes();

            Some(VisionWeights {
                patch_embed_w,
                patch_embed_b,
                pos_embed,
                blocks,
                merger_norm_w,
                merger_norm_b,
                merger_fc1_w,
                merger_fc1_b,
                merger_fc2_w,
                merger_fc2_b,
            })
        } else {
            None
        };

        info!(
            "weights loaded: {:.3} GiB resident GPU VRAM ({} logical decoder linears quantized)",
            resident as f64 / (1024.0 * 1024.0 * 1024.0),
            num_quantized_layers
        );

        Ok(Self {
            quant_mode,
            embed_tokens,
            layers,
            final_norm_w,
            slot_w_f32,
            cpu_lm_head,
            vision,
            resident_vram_bytes: resident,
            num_quantized_layers,
        })
    }
}
