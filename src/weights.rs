use crate::config::{LayerType, ModelConfig};
use crate::cuda::{CudaStream, DeviceBuffer, GpuInfo, cuda_check, ffi};
use anyhow::{Context, Result, bail};
use half::bf16;
use memmap2::Mmap;
use rayon::prelude::*;
use safetensors::SafeTensors;
use std::collections::HashMap;
use std::fs::File;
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
    pub fn ffi_code(self) -> i32 {
        match self {
            QuantMode::Bf16 => ffi::TUSK_QUANT_BF16,
            QuantMode::Fp8 => ffi::TUSK_QUANT_FP8,
            QuantMode::Int8 => ffi::TUSK_QUANT_INT8,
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
    pub data: DeviceBuffer,
    pub scales: Option<DeviceBuffer>, // [out_features] fp32 for FP8/INT8
    pub out_features: usize,
    pub in_features: usize,
    pub quant: QuantMode,
}

impl LinearWeight {
    pub fn vram_bytes(&self) -> usize {
        self.data.len_bytes() + self.scales.as_ref().map_or(0, |s| s.len_bytes())
    }
}

pub struct GdnLayerWeights {
    /// Concatenated `[in_proj_qkv (8192), in_proj_z (4096)]` -> `[12288, H]`
    pub qkvz_proj: LinearWeight,
    /// Small gate projections kept in BF16 (`32 < 128`)
    pub in_proj_a: DeviceBuffer, // [num_v_heads, H] bf16
    pub in_proj_b: DeviceBuffer, // [num_v_heads, H] bf16
    pub conv1d_w: DeviceBuffer,  // [conv_dim, 4] bf16
    pub a_log: DeviceBuffer,     // [num_v_heads] bf16
    pub dt_bias: DeviceBuffer,   // [num_v_heads] bf16
    pub norm_w: DeviceBuffer,    // [head_v_dim] bf16 (plain weight for Qwen3_5RMSNormGated)
    pub out_proj: LinearWeight,  // [H, value_dim]
}

pub struct FullAttnLayerWeights {
    /// Concatenated `[q_proj (q_heads*2*D), k_proj (kv_heads*D), v_proj (kv_heads*D)]` -> `[10240, H]`
    pub qkv_proj: LinearWeight,
    pub q_norm_w: DeviceBuffer, // [head_dim] bf16 (zero-centered)
    pub k_norm_w: DeviceBuffer, // [head_dim] bf16 (zero-centered)
    pub o_proj: LinearWeight,   // [H, q_heads * head_dim]
}

pub enum TokenMixerWeights {
    Gdn(GdnLayerWeights),
    FullAttn(FullAttnLayerWeights),
}

pub struct DecoderLayerWeights {
    pub input_layernorm_w: DeviceBuffer,
    pub mixer: TokenMixerWeights,
    pub post_attention_layernorm_w: DeviceBuffer,
    /// Concatenated `[mlp.gate_proj, mlp.up_proj]` -> `[2 * inter, H]`
    pub gate_up_proj: LinearWeight,
    pub down_proj: LinearWeight, // [H, inter]
}

pub struct VisionBlockWeights {
    pub norm1_w: DeviceBuffer,
    pub norm1_b: DeviceBuffer,
    pub qkv_w: DeviceBuffer,  // [3*1152, 1152] bf16
    pub qkv_b: DeviceBuffer,  // [3*1152] bf16
    pub proj_w: DeviceBuffer, // [1152, 1152] bf16
    pub proj_b: DeviceBuffer, // [1152] bf16
    pub norm2_w: DeviceBuffer,
    pub norm2_b: DeviceBuffer,
    pub fc1_w: DeviceBuffer, // [4304, 1152] bf16
    pub fc1_b: DeviceBuffer, // [4304] bf16
    pub fc2_w: DeviceBuffer, // [1152, 4304] bf16
    pub fc2_b: DeviceBuffer, // [1152] bf16
}

pub struct VisionWeights {
    pub patch_embed_w: DeviceBuffer, // [1152, 1536] bf16
    pub patch_embed_b: DeviceBuffer, // [1152] bf16
    pub pos_embed: DeviceBuffer,     // [2304, 1152] bf16
    pub blocks: Vec<VisionBlockWeights>,
    pub merger_norm_w: DeviceBuffer, // [1152] bf16
    pub merger_norm_b: DeviceBuffer, // [1152] bf16
    pub merger_fc1_w: DeviceBuffer,  // [4608, 4608] bf16
    pub merger_fc1_b: DeviceBuffer,  // [4608] bf16
    pub merger_fc2_w: DeviceBuffer,  // [4096, 4608] bf16
    pub merger_fc2_b: DeviceBuffer,  // [4096] bf16
}

/// CPU-mmap'd embedding table or GPU-resident embedding table.
pub enum EmbedStorage {
    Gpu(DeviceBuffer),
    CpuMmap {
        _mmaps: Arc<Vec<Mmap>>,
        /// Raw pointer into mmap'd `embed_tokens.weight` (`[vocab_size, hidden_size]` bf16).
        ptr: *const u8,
        vocab_size: usize,
        hidden_size: usize,
    },
}

unsafe impl Send for EmbedStorage {}
unsafe impl Sync for EmbedStorage {}

/// Host mmap slice of full `lm_head.weight` (`[vocab_size, hidden_size]` bf16), used ONLY when `?debug=1`.
pub struct CpuLmHeadMmap {
    _mmaps: Arc<Vec<Mmap>>,
    ptr: *const u8,
    pub vocab_size: usize,
    pub hidden_size: usize,
}

unsafe impl Send for CpuLmHeadMmap {}
unsafe impl Sync for CpuLmHeadMmap {}

impl CpuLmHeadMmap {
    /// Computes exact `allowed_token_mass = exp(logsumexp(slot_logits) - logsumexp(all_vocab_logits))`
    /// on CPU in parallel using Rayon — zero GPU VRAM cost!
    pub fn compute_allowed_mass(&self, h_f32: &[f32], slot_logits: &[f64]) -> f64 {
        let h = self.hidden_size;
        let v = self.vocab_size;
        let table = unsafe { std::slice::from_raw_parts(self.ptr as *const bf16, v * h) };

        // Compute logsumexp over all V vocab rows in parallel chunks
        let (max_v, sum_exp_v) = (0..v)
            .into_par_iter()
            .fold(
                || (f64::NEG_INFINITY, 0.0f64),
                |(mut mx, mut se), row| {
                    let w_row = &table[row * h..(row + 1) * h];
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
                    (mx, se)
                },
            )
            .reduce(
                || (f64::NEG_INFINITY, 0.0f64),
                |(m1, s1), (m2, s2)| {
                    if m1 == f64::NEG_INFINITY {
                        (m2, s2)
                    } else if m2 == f64::NEG_INFINITY {
                        (m1, s1)
                    } else if m1 >= m2 {
                        (m1, s1 + s2 * (m2 - m1).exp())
                    } else {
                        (m2, s2 + s1 * (m1 - m2).exp())
                    }
                },
            );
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
        (lse_slot - lse_all).exp().clamp(0.0, 1.0)
    }
}

pub struct ModelWeights {
    pub quant_mode: QuantMode,
    pub embed_tokens: EmbedStorage,
    pub layers: Vec<DecoderLayerWeights>,
    pub final_norm_w: DeviceBuffer,
    /// `[n_slots (256), hidden_size (4096)]` in fp32 (4 MiB!)
    pub slot_w_f32: DeviceBuffer,
    pub cpu_lm_head: CpuLmHeadMmap,
    pub vision: Option<VisionWeights>,
    pub resident_vram_bytes: usize,
    pub num_quantized_layers: usize,
}

struct SafetensorsStore {
    mmaps: Arc<Vec<Mmap>>,
    /// tensor_name -> (shard_idx, byte_start, byte_len, shape)
    index: HashMap<String, (usize, usize, usize, Vec<usize>)>,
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

        let mut mmaps = Vec::with_capacity(shard_paths.len());
        let mut index = HashMap::new();

        for (shard_idx, path) in shard_paths.iter().enumerate() {
            let f =
                File::open(path).with_context(|| format!("failed to open {}", path.display()))?;
            let mmap = unsafe { Mmap::map(&f)? };
            // Parse safetensors header to record exact raw byte slices into the mmap
            let header_len = u64::from_le_bytes(mmap[0..8].try_into().unwrap()) as usize;
            let data_base = 8 + header_len;
            let st = SafeTensors::deserialize(&mmap)?;
            for (name, view) in st.tensors() {
                let raw_ptr = view.data().as_ptr() as usize;
                let base_ptr = mmap.as_ptr() as usize;
                let offset = raw_ptr - base_ptr;
                debug_assert!(offset >= data_base);
                index.insert(
                    name,
                    (shard_idx, offset, view.data().len(), view.shape().to_vec()),
                );
            }
            mmaps.push(mmap);
        }

        Ok(Self {
            mmaps: Arc::new(mmaps),
            index,
        })
    }

    fn tensor_bytes(&self, name: &str) -> Result<(&[u8], &[usize])> {
        let (shard, off, len, shape) = self
            .index
            .get(name)
            .with_context(|| format!("missing tensor {name:?} in checkpoint"))?;
        Ok((&self.mmaps[*shard][*off..*off + *len], shape.as_slice()))
    }

    fn has(&self, name: &str) -> bool {
        self.index.contains_key(name)
    }

    fn upload_bf16(&self, name: &str) -> Result<DeviceBuffer> {
        let (bytes, _) = self.tensor_bytes(name)?;
        DeviceBuffer::from_bytes(bytes)
    }

    fn upload_linear(
        &self,
        names: &[&str],
        quant: QuantMode,
        stream: &CudaStream,
        staging: &mut DeviceBuffer,
    ) -> Result<LinearWeight> {
        let mut total_out = 0usize;
        let mut in_dim = 0usize;
        let mut slices: Vec<&[u8]> = Vec::with_capacity(names.len());

        for &name in names {
            let (bytes, shape) = self.tensor_bytes(name)?;
            if shape.len() != 2 {
                bail!("expected 2D linear tensor for {name:?}, got {shape:?}");
            }
            if in_dim == 0 {
                in_dim = shape[1];
            } else if in_dim != shape[1] {
                bail!(
                    "mismatched in_features concatenating {names:?}: {} vs {}",
                    in_dim,
                    shape[1]
                );
            }
            total_out += shape[0];
            slices.push(bytes);
        }

        let bf16_bytes = total_out * in_dim * 2;

        if quant == QuantMode::Bf16 {
            let dst = DeviceBuffer::alloc(bf16_bytes)?;
            let mut off = 0usize;
            for s in slices {
                unsafe {
                    cuda_check(
                        ffi::cudaMemcpy(
                            (dst.as_mut_ptr() as *mut u8).add(off) as *mut _,
                            s.as_ptr() as *const _,
                            s.len(),
                            ffi::CUDA_MEMCPY_HOST_TO_DEVICE,
                        ),
                        "upload bf16 linear",
                    )?;
                }
                off += s.len();
            }
            return Ok(LinearWeight {
                data: dst,
                scales: None,
                out_features: total_out,
                in_features: in_dim,
                quant,
            });
        }

        // Upload BF16 into reusable staging buffer, then quantize on GPU -> 1 byte/weight + fp32 row scale
        staging.ensure_capacity(bf16_bytes)?;
        let mut off = 0usize;
        for s in slices {
            unsafe {
                cuda_check(
                    ffi::cudaMemcpyAsync(
                        (staging.as_mut_ptr() as *mut u8).add(off) as *mut _,
                        s.as_ptr() as *const _,
                        s.len(),
                        ffi::CUDA_MEMCPY_HOST_TO_DEVICE,
                        stream.raw(),
                    ),
                    "stage bf16 linear",
                )?;
            }
            off += s.len();
        }

        let q_buf = DeviceBuffer::alloc(total_out * in_dim)?;
        let s_buf = DeviceBuffer::alloc(total_out * std::mem::size_of::<f32>())?;

        let err = unsafe {
            match quant {
                QuantMode::Fp8 => ffi::tusk_quantize_rows_fp8(
                    staging.as_ptr(),
                    q_buf.as_mut_ptr(),
                    s_buf.as_mut_ptr() as *mut f32,
                    total_out as i32,
                    in_dim as i32,
                    stream.raw(),
                ),
                // INT8 weights are Hadamard-rotated along K; `run_linear` rotates activations to match.
                QuantMode::Int8 => ffi::tusk_hadamard_quantize_rows_int8(
                    staging.as_ptr(),
                    q_buf.as_mut_ptr(),
                    s_buf.as_mut_ptr() as *mut f32,
                    total_out as i32,
                    total_out as i32,
                    in_dim as i32,
                    stream.raw(),
                ),
                QuantMode::Bf16 => unreachable!(),
            }
        };
        cuda_check(err, "quantize_rows")?;
        stream.synchronize()?;

        Ok(LinearWeight {
            data: q_buf,
            scales: Some(s_buf),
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
}

impl ModelWeights {
    pub fn load(
        cfg: &ModelConfig,
        gpu: &GpuInfo,
        slot_ids: &[u32],
        opts: &LoadOptions,
        stream: &CudaStream,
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

        // Auto-select CPU-pinned embed_tokens on <= 16 GiB GPUs (e.g. RTX 3060 12 GB w/ 8.4 GiB free)
        let cpu_embed = opts
            .cpu_embed_override
            .unwrap_or_else(|| gpu.free_bytes < 14 * 1024 * 1024 * 1024);

        info!(
            "loading weights from {} | arch=sm_{} | quant={} | cpu_embed={} | vision={}",
            cfg.model_dir.display(),
            gpu.sm_code(),
            quant_mode.name(),
            cpu_embed,
            opts.load_vision && cfg.vision.is_some()
        );

        // Determine prefix: Qwen3_5ForConditionalGeneration uses `model.language_model.*`
        let lm_prefix = if store.has("model.language_model.embed_tokens.weight") {
            "model.language_model"
        } else {
            "model"
        };

        if quant_mode == QuantMode::Bf16 {
            // Check up front rather than failing with an OOM halfway through the upload.
            let layer_prefix = format!("{lm_prefix}.layers.");
            let layer_bytes: usize = store
                .index
                .iter()
                .filter(|(name, _)| name.starts_with(&layer_prefix))
                .map(|(_, (_, _, len, _))| len)
                .sum();
            let headroom = 1usize << 30; // activations, caches and workspaces
            if layer_bytes + headroom > gpu.free_bytes {
                bail!(
                    "--quant bf16 needs about {:.1} GiB of VRAM for the decoder layers alone, but \
                     device {} has {:.1} GiB free; use --quant int8 (or fp8 on sm_89+)",
                    (layer_bytes + headroom) as f64 / (1u64 << 30) as f64,
                    gpu.device_id,
                    gpu.free_bytes as f64 / (1u64 << 30) as f64
                );
            }
        }

        let mut resident = 0usize;
        let mut staging = DeviceBuffer::alloc(0)?;

        // 1. embed_tokens
        let embed_key = format!("{lm_prefix}.embed_tokens.weight");
        let embed_tokens = if cpu_embed {
            let (bytes, shape) = store.tensor_bytes(&embed_key)?;
            EmbedStorage::CpuMmap {
                _mmaps: store.mmaps.clone(),
                ptr: bytes.as_ptr(),
                vocab_size: shape[0],
                hidden_size: shape[1],
            }
        } else {
            let buf = store.upload_bf16(&embed_key)?;
            resident += buf.len_bytes();
            EmbedStorage::Gpu(buf)
        };

        // 2. lm_head -> extract ONLY the 256 slot rows in fp32 (4 MiB!), keep full lm_head mmap'd on CPU
        let lm_head_key = if store.has("lm_head.weight") {
            "lm_head.weight".to_string()
        } else {
            embed_key.clone()
        };
        let (lm_bytes, lm_shape) = store.tensor_bytes(&lm_head_key)?;
        let (vocab_size, hidden_size) = (lm_shape[0], lm_shape[1]);
        let lm_bf16 = unsafe {
            std::slice::from_raw_parts(lm_bytes.as_ptr() as *const bf16, vocab_size * hidden_size)
        };
        let mut slot_host_f32 = vec![0.0f32; slot_ids.len() * hidden_size];
        for (si, &tid) in slot_ids.iter().enumerate() {
            let tid = tid as usize;
            let src = &lm_bf16[tid * hidden_size..(tid + 1) * hidden_size];
            let dst = &mut slot_host_f32[si * hidden_size..(si + 1) * hidden_size];
            for j in 0..hidden_size {
                dst[j] = src[j].to_f32();
            }
        }
        let slot_w_f32 = DeviceBuffer::from_slice(&slot_host_f32)?;
        resident += slot_w_f32.len_bytes();

        let cpu_lm_head = CpuLmHeadMmap {
            _mmaps: store.mmaps.clone(),
            ptr: lm_bytes.as_ptr(),
            vocab_size,
            hidden_size,
        };

        // 3. Final norm
        let final_norm_w = store.upload_bf16(&format!("{lm_prefix}.norm.weight"))?;
        resident += final_norm_w.len_bytes();

        // 4. All decoder layers (32 for elephant-1)
        let mut layers = Vec::with_capacity(cfg.text.num_hidden_layers);
        let mut num_quantized_layers = 0usize;

        for (i, &ltype) in cfg.text.layer_types.iter().enumerate() {
            let p = format!("{lm_prefix}.layers.{i}");
            let input_layernorm_w = store.upload_bf16(&format!("{p}.input_layernorm.weight"))?;
            let post_attention_layernorm_w =
                store.upload_bf16(&format!("{p}.post_attention_layernorm.weight"))?;
            resident += input_layernorm_w.len_bytes() + post_attention_layernorm_w.len_bytes();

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
                        store.upload_bf16(&format!("{p}.linear_attn.in_proj_a.weight"))?;
                    let in_proj_b =
                        store.upload_bf16(&format!("{p}.linear_attn.in_proj_b.weight"))?;
                    let conv1d_w = store.upload_bf16(&format!("{p}.linear_attn.conv1d.weight"))?;
                    let a_log = store.upload_bf16(&format!("{p}.linear_attn.A_log"))?;
                    let dt_bias = store.upload_bf16(&format!("{p}.linear_attn.dt_bias"))?;
                    let norm_w = store.upload_bf16(&format!("{p}.linear_attn.norm.weight"))?;

                    resident += qkvz_proj.vram_bytes()
                        + out_proj.vram_bytes()
                        + in_proj_a.len_bytes()
                        + in_proj_b.len_bytes()
                        + conv1d_w.len_bytes()
                        + a_log.len_bytes()
                        + dt_bias.len_bytes()
                        + norm_w.len_bytes();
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
                    let q_norm_w = store.upload_bf16(&format!("{p}.self_attn.q_norm.weight"))?;
                    let k_norm_w = store.upload_bf16(&format!("{p}.self_attn.k_norm.weight"))?;

                    resident += qkv_proj.vram_bytes()
                        + o_proj.vram_bytes()
                        + q_norm_w.len_bytes()
                        + k_norm_w.len_bytes();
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
            let patch_embed_w = store.upload_bf16("model.visual.patch_embed.proj.weight")?;
            let patch_embed_b = store.upload_bf16("model.visual.patch_embed.proj.bias")?;
            let pos_embed = store.upload_bf16("model.visual.pos_embed.weight")?;
            resident +=
                patch_embed_w.len_bytes() + patch_embed_b.len_bytes() + pos_embed.len_bytes();

            let mut blocks = Vec::with_capacity(vcfg.depth);
            for b in 0..vcfg.depth {
                let vp = format!("model.visual.blocks.{b}");
                let norm1_w = store.upload_bf16(&format!("{vp}.norm1.weight"))?;
                let norm1_b = store.upload_bf16(&format!("{vp}.norm1.bias"))?;
                let qkv_w = store.upload_bf16(&format!("{vp}.attn.qkv.weight"))?;
                let qkv_b = store.upload_bf16(&format!("{vp}.attn.qkv.bias"))?;
                let proj_w = store.upload_bf16(&format!("{vp}.attn.proj.weight"))?;
                let proj_b = store.upload_bf16(&format!("{vp}.attn.proj.bias"))?;
                let norm2_w = store.upload_bf16(&format!("{vp}.norm2.weight"))?;
                let norm2_b = store.upload_bf16(&format!("{vp}.norm2.bias"))?;
                let fc1_w = store.upload_bf16(&format!("{vp}.mlp.linear_fc1.weight"))?;
                let fc1_b = store.upload_bf16(&format!("{vp}.mlp.linear_fc1.bias"))?;
                let fc2_w = store.upload_bf16(&format!("{vp}.mlp.linear_fc2.weight"))?;
                let fc2_b = store.upload_bf16(&format!("{vp}.mlp.linear_fc2.bias"))?;
                resident += norm1_w.len_bytes()
                    + norm1_b.len_bytes()
                    + qkv_w.len_bytes()
                    + qkv_b.len_bytes()
                    + proj_w.len_bytes()
                    + proj_b.len_bytes()
                    + norm2_w.len_bytes()
                    + norm2_b.len_bytes()
                    + fc1_w.len_bytes()
                    + fc1_b.len_bytes()
                    + fc2_w.len_bytes()
                    + fc2_b.len_bytes();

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

            let merger_norm_w = store.upload_bf16("model.visual.merger.norm.weight")?;
            let merger_norm_b = store.upload_bf16("model.visual.merger.norm.bias")?;
            let merger_fc1_w = store.upload_bf16("model.visual.merger.linear_fc1.weight")?;
            let merger_fc1_b = store.upload_bf16("model.visual.merger.linear_fc1.bias")?;
            let merger_fc2_w = store.upload_bf16("model.visual.merger.linear_fc2.weight")?;
            let merger_fc2_b = store.upload_bf16("model.visual.merger.linear_fc2.bias")?;
            resident += merger_norm_w.len_bytes()
                + merger_norm_b.len_bytes()
                + merger_fc1_w.len_bytes()
                + merger_fc1_b.len_bytes()
                + merger_fc2_w.len_bytes()
                + merger_fc2_b.len_bytes();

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
