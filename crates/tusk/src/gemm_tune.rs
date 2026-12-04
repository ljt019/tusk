//! Per-device tuning of the W8A8 GEMM selection table (`tusk tune-gemm`).
//!
//! The fused W8A8 GEMM (gemm_w8a8.cu) has several tile configurations, all bit-identical, and for
//! INT8 cuBLASLt + rescale is bit-identical too. Which is fastest depends on the GPU, so the
//! built-in table (measured on an RTX 3060 and an L40S) is only a starting point. Tuning times
//! every option on this GPU, with weights streamed from DRAM as in a forward pass, and saves the
//! winners per (mode, shape, M bucket). Because every option computes the same bits, a tuned
//! table can only change speed, never outputs. Tuning re-checks that equality before trusting any
//! timing and refuses to write a table if it ever fails.
//!
//! Tables are cached under `$XDG_CACHE_HOME/tusk` (default `~/.cache/tusk`), keyed by GPU name,
//! compute capability and driver version, and stamped with the tusk version; the engine applies
//! a matching table at startup and otherwise uses the built-in one.

use crate::cuda::gemm_w8a8 as w8a8;
use crate::cuda::{self, CublasContext, CudaView, CudaViewMut, GpuInfo, Stream, bf16};
use crate::weights::QuantMode;
use anyhow::{Context, Result, bail};
use serde::{Deserialize, Serialize};
use std::cell::Cell;
use std::path::{Path, PathBuf};
use std::time::Instant;
use tracing::warn;

/// Bump when the table layout or its meaning changes; older files are ignored.
const FORMAT: u32 = 2;
/// INT8 uses the fused kernel only when it beats cuBLASLt by more than this (noise margin).
const FUSED_MARGIN: f64 = 0.97;

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct TuneFile {
    pub format: u32,
    pub gpu: String,
    pub sm: i32,
    pub driver: i32,
    pub tusk_version: String,
    /// `[shape][bucket]` fused configuration index, or -1 for cuBLASLt.
    pub int8: Vec<Vec<i32>>,
    /// `[shape][bucket]` fused configuration index (sm_89+ only).
    pub fp8: Option<Vec<Vec<i32>>>,
    /// Measured ragged multi-prefix prefill token cap for INT8 (smallest bucket reaching 90% of
    /// peak GEMM token throughput, snapped to `[512, 1024, 2048, 4096]`).
    #[serde(default)]
    pub prefill_cap_int8: Option<usize>,
    /// Measured ragged multi-prefix prefill token cap for FP8 (sm_89+ only).
    #[serde(default)]
    pub prefill_cap_fp8: Option<usize>,
}

#[derive(Debug, Clone)]
pub struct DeviceId {
    pub name: String,
    pub sm: i32,
    pub driver: i32,
}

pub fn device_id(gpu: &GpuInfo) -> Result<DeviceId> {
    let (name, driver) = cuda::device_identity().context("device identity")?;
    Ok(DeviceId {
        name,
        sm: gpu.sm_code(),
        driver,
    })
}

/// Where the tuning table for this device lives.
pub fn cache_path(id: &DeviceId) -> PathBuf {
    let base = std::env::var_os("XDG_CACHE_HOME")
        .map(PathBuf::from)
        .or_else(|| std::env::var_os("HOME").map(|h| PathBuf::from(h).join(".cache")))
        .unwrap_or_else(|| PathBuf::from("."));
    let slug: String = id
        .name
        .chars()
        .map(|c| {
            if c.is_ascii_alphanumeric() {
                c.to_ascii_lowercase()
            } else {
                '-'
            }
        })
        .collect();
    base.join("tusk")
        .join(format!("gemm-{slug}-sm{}-driver{}.json", id.sm, id.driver))
}

fn shapes() -> Vec<(usize, usize)> {
    w8a8::shapes()
        .iter()
        .map(|&(n, k)| (n as usize, k as usize))
        .collect()
}

fn bucket_ms() -> Vec<usize> {
    w8a8::bucket_ms().iter().map(|&m| m as usize).collect()
}

/// Applies the cached table for this GPU if there is a valid one; returns its path.
pub fn load_and_apply(gpu: &GpuInfo) -> Result<Option<PathBuf>> {
    let id = device_id(gpu)?;
    let path = cache_path(&id);
    if !path.exists() {
        return Ok(None);
    }
    let file: TuneFile = serde_json::from_str(&std::fs::read_to_string(&path)?)
        .with_context(|| format!("failed to parse GEMM tuning file {}", path.display()))?;
    let stale = file.format != FORMAT
        || file.gpu != id.name
        || file.sm != id.sm
        || file.driver != id.driver
        || file.tusk_version != env!("CARGO_PKG_VERSION");
    if stale {
        warn!(
            "ignoring GEMM tuning file {} (made for {} sm_{} driver {} by tusk {}); \
             re-run `tusk tune-gemm`",
            path.display(),
            file.gpu,
            file.sm,
            file.driver,
            file.tusk_version
        );
        return Ok(None);
    }
    apply(&file)?;
    Ok(Some(path))
}

/// Installs a tuning table into the GEMM selection.
pub fn apply(file: &TuneFile) -> Result<()> {
    let (n_shapes, n_buckets) = (shapes().len(), bucket_ms().len());
    for (fp8, table) in [(false, Some(&file.int8)), (true, file.fp8.as_ref())] {
        let Some(table) = table else { continue };
        if table.len() != n_shapes || table.iter().any(|r| r.len() != n_buckets) {
            bail!("GEMM tuning table has the wrong dimensions");
        }
        for (s, row) in table.iter().enumerate() {
            for (b, &cfg) in row.iter().enumerate() {
                let cfg = (cfg >= 0).then_some(cfg as usize);
                w8a8::set_tuned(fp8, s, b, cfg).context("set GEMM tuning")?;
            }
        }
    }
    if let Some(cap) = file.prefill_cap_int8 {
        w8a8::set_tuned_prefill_cap(false, cap).context("set INT8 prefill cap")?;
    }
    if let Some(cap) = file.prefill_cap_fp8 {
        w8a8::set_tuned_prefill_cap(true, cap).context("set FP8 prefill cap")?;
    }
    Ok(())
}

/// Derives the ragged prefill batch token cap from measured winning GEMM timings `[shape][bucket]`.
/// Picks the smallest `M` bucket whose mean normalized token throughput across model families
/// reaches at least `90%` of peak, snapped to `[512, 1024, 2048, 4096]`.
pub(crate) fn choose_prefill_cap(ms: &[usize], timings: &[Vec<f64>]) -> usize {
    if ms.is_empty() || timings.is_empty() {
        return 2048;
    }
    let nb = ms.len();
    // SHAPES groups 5 shapes per model family (elephant-1, joey-1, mammoth-1); fall back to one
    // combined group if a different shape count is supplied.
    let group_size = if timings.len().is_multiple_of(5) {
        5
    } else {
        timings.len()
    };
    let mut eff_sum = vec![0.0_f64; nb];
    let mut groups = 0usize;
    for group in timings.chunks(group_size) {
        let mut tps = vec![0.0_f64; nb];
        let mut peak = 0.0_f64;
        for b in 0..nb {
            let total_us: f64 = group.iter().map(|r| r[b]).sum();
            if total_us > 0.0 {
                tps[b] = ms[b] as f64 / total_us;
                peak = peak.max(tps[b]);
            }
        }
        if peak > 0.0 {
            for b in 0..nb {
                eff_sum[b] += tps[b] / peak;
            }
            groups += 1;
        }
    }
    if groups == 0 {
        return 2048;
    }
    const KNEE_EFFICIENCY: f64 = 0.90;
    let chosen_m = (0..nb)
        .find(|&b| eff_sum[b] / groups as f64 >= KNEE_EFFICIENCY)
        .map_or(*ms.last().unwrap(), |b| ms[b]);
    if chosen_m <= 512 {
        512
    } else if chosen_m <= 1024 {
        1024
    } else if chosen_m <= 2200 {
        2048
    } else {
        4096
    }
}

/// Deterministic pseudo-random bf16 values in [-scale, scale).
fn rand_bf16(len: usize, seed: u64, scale: f32) -> Vec<bf16> {
    let mut s = seed.wrapping_add(0x9e37_79b9_7f4a_7c15);
    (0..len)
        .map(|_| {
            s ^= s << 13;
            s ^= s >> 7;
            s ^= s << 17;
            let u = ((s >> 40) as f32) / ((1u32 << 24) as f32);
            bf16::from_f32((u * 2.0 - 1.0) * scale)
        })
        .collect()
}

/// Times every option for every (mode, shape, M bucket) on `gpu` and returns the winners.
/// `progress` receives one line per measured case.
pub fn tune(gpu: &GpuInfo, progress: &mut dyn FnMut(&str)) -> Result<TuneFile> {
    let id = device_id(gpu)?;
    let stream = cuda::new_stream()?;
    let cublas = CublasContext::new(gpu.device_id)?;
    cublas.set_force_cublaslt(true);
    let n_cfg = w8a8::num_configs();
    let modes: &[bool] = if gpu.supports_native_fp8() {
        &[false, true]
    } else {
        &[false]
    };
    let (shapes, ms) = (shapes(), bucket_ms());

    let time = |f: &mut dyn FnMut() -> Result<()>| -> Result<f64> {
        for _ in 0..2 {
            f()?;
        }
        stream.synchronize()?;
        let iters = 10;
        let t0 = Instant::now();
        for _ in 0..iters {
            f()?;
        }
        stream.synchronize()?;
        Ok(t0.elapsed().as_secs_f64() / iters as f64 * 1e6)
    };

    let mut int8 = Vec::new();
    let mut fp8_table = Vec::new();
    let mut int8_timings = Vec::new();
    let mut fp8_timings = Vec::new();
    for &fp8 in modes {
        let mode = if fp8 { QuantMode::Fp8 } else { QuantMode::Int8 };
        for &(n, k) in &shapes {
            let w = cuda::upload(&stream, &rand_bf16(n * k, 1, 0.05))?;
            let mut wq = cuda::alloc::<u8>(&stream, n * k)?;
            let mut sw = cuda::alloc::<f32>(&stream, n)?;
            quantize(
                fp8,
                false,
                &stream,
                w.as_view(),
                wq.as_view_mut(),
                sw.as_view_mut(),
                n,
                k,
            )
            .context("quantize tuning weights")?;
            drop(w);
            // Rotate through enough weight copies to exceed L2, so every timed GEMM streams its
            // weights from DRAM as in a forward pass (each layer has different weights).
            let copies: Vec<cuda::CudaSlice<u8>> = (0..((256usize << 20) / (n * k)).max(2))
                .map(|_| {
                    let mut c = cuda::alloc::<u8>(&stream, n * k)?;
                    cuda::copy(&stream, wq.as_view(), c.as_view_mut())
                        .context("copy tuning weights")?;
                    Ok(c)
                })
                .collect::<Result<_>>()?;
            let next = Cell::new(0usize);
            let w_next = || {
                let i = next.get();
                next.set(i + 1);
                copies[i % copies.len()].as_view()
            };

            let mut row = Vec::with_capacity(ms.len());
            let mut row_us = Vec::with_capacity(ms.len());
            for &m in &ms {
                let x = cuda::upload(&stream, &rand_bf16(m * k, 2, 1.0))?;
                let mut xq = cuda::alloc::<u8>(&stream, m * k)?;
                let mut sx = cuda::alloc::<f32>(&stream, m)?;
                let mut y = cuda::alloc::<bf16>(&stream, m * n)?;
                quantize(
                    fp8,
                    true,
                    &stream,
                    x.as_view(),
                    xq.as_view_mut(),
                    sx.as_view_mut(),
                    m,
                    k,
                )
                .context("quantize tuning activations")?;

                let mut reference: Option<Vec<bf16>> = None;
                let mut best = (f64::INFINITY, -1i32);
                for cfg in 0..n_cfg {
                    let run = |wp: CudaView<u8>, y: CudaViewMut<bf16>| {
                        w8a8::gemm_w8a8_config(
                            fp8,
                            cfg,
                            xq.as_view(),
                            sx.as_view(),
                            wp,
                            sw.as_view(),
                            y,
                            m,
                            n,
                            k,
                            &stream,
                        )
                    };
                    if !run(wq.as_view(), y.as_view_mut())? {
                        continue; // shape does not fit this configuration
                    }
                    let out = cuda::download(&stream, y.as_view(), m * n)?;
                    match &reference {
                        None => reference = Some(out),
                        Some(r) if *r != out => bail!(
                            "configuration {cfg} is not bit-identical to the others \
                             (fp8={fp8} M={m} N={n} K={k}); refusing to tune"
                        ),
                        Some(_) => {}
                    }
                    let t = time(&mut || run(w_next(), y.as_view_mut()).map(|_| ()))?;
                    if t < best.0 {
                        best = (t, cfg as i32);
                    }
                }
                let (choice, win_us) = if fp8 {
                    (best.1, best.0)
                } else {
                    let run_lt = |wp: CudaView<u8>, y: CudaViewMut<bf16>| {
                        cublas.gemm_w8a8(
                            mode,
                            (xq.as_view(), sx.as_view()),
                            (wp, sw.as_view()),
                            y,
                            m,
                            m,
                            n,
                            k,
                            &stream,
                        )
                    };
                    run_lt(wq.as_view(), y.as_view_mut())
                        .with_context(|| format!("cuBLASLt INT8 GEMM (M={m} N={n} K={k})"))?;
                    if reference.as_ref() != Some(&cuda::download(&stream, y.as_view(), m * n)?) {
                        bail!(
                            "cuBLASLt INT8 is not bit-identical to the fused kernel (M={m} N={n} K={k}); refusing to tune"
                        );
                    }
                    let t_lt = time(&mut || run_lt(w_next(), y.as_view_mut()))?;
                    progress(&format!(
                        "int8 N={n:>5} K={k:>5} M={m:>4}: fused cfg {:>2} {:>8.1} us, cuBLASLt {t_lt:>8.1} us",
                        best.1, best.0
                    ));
                    if best.0 < t_lt * FUSED_MARGIN {
                        (best.1, best.0)
                    } else {
                        (-1, t_lt)
                    }
                };
                if fp8 {
                    progress(&format!(
                        "fp8  N={n:>5} K={k:>5} M={m:>4}: fused cfg {:>2} {:>8.1} us",
                        best.1, best.0
                    ));
                }
                row.push(choice);
                row_us.push(win_us);
            }
            if fp8 {
                fp8_table.push(row);
                fp8_timings.push(row_us);
            } else {
                int8.push(row);
                int8_timings.push(row_us);
            }
        }
    }
    let prefill_cap_int8 = Some(choose_prefill_cap(&ms, &int8_timings));
    let prefill_cap_fp8 = modes
        .contains(&true)
        .then(|| choose_prefill_cap(&ms, &fp8_timings));
    progress(&format!(
        "prefill_batch_token_cap: int8={:?}, fp8={:?}",
        prefill_cap_int8, prefill_cap_fp8
    ));
    Ok(TuneFile {
        format: FORMAT,
        gpu: id.name,
        sm: id.sm,
        driver: id.driver,
        tusk_version: env!("CARGO_PKG_VERSION").to_string(),
        int8,
        fp8: modes.contains(&true).then_some(fp8_table),
        prefill_cap_int8,
        prefill_cap_fp8,
    })
}

pub fn save(file: &TuneFile, path: &Path) -> Result<()> {
    if let Some(dir) = path.parent() {
        std::fs::create_dir_all(dir)
            .with_context(|| format!("failed to create {}", dir.display()))?;
    }
    std::fs::write(path, serde_json::to_vec_pretty(file)?)
        .with_context(|| format!("failed to write {}", path.display()))
}

/// Quantizes `[rows, k]` bf16 into FP8 (`fp8`; weight or activation rows) or Hadamard-rotated
/// INT8, as the engine does.
#[allow(clippy::too_many_arguments)]
fn quantize(
    fp8: bool,
    activations: bool,
    stream: &Stream,
    x: CudaView<bf16>,
    q: CudaViewMut<u8>,
    scales: CudaViewMut<f32>,
    rows: usize,
    k: usize,
) -> Result<()> {
    if fp8 && activations {
        cuda::quant::quantize_tokens_fp8(x, q, scales, rows, rows, k, stream)
    } else if fp8 {
        cuda::quant::quantize_rows_fp8(x, q, scales, rows, k, stream)
    } else {
        cuda::quant::hadamard_quantize_rows_int8(x, q, scales, rows, rows, k, stream)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn choose_prefill_cap_tracks_gpu_knee() {
        let ms = [16, 63, 128, 256, 629, 1024, 2105, 4096];
        // Roofline model: t(M) = t_bw + M / peak_tps; 90% of peak is at M = 9 * (t_bw * peak_tps).
        let roofline = |ridge_m: f64| -> Vec<Vec<f64>> {
            vec![ms.iter().map(|&m| ridge_m + m as f64).collect(); 15]
        };

        // Very low ridge (~30 tokens) -> already >= 90% of M=4096 peak by M=256 -> snaps to 512
        assert_eq!(choose_prefill_cap(&ms, &roofline(30.0)), 512);
        // Low ridge (~100 tokens, e.g. RTX 3060) -> hits >= 90% of peak by M=1024
        assert_eq!(choose_prefill_cap(&ms, &roofline(100.0)), 1024);
        // Mid ridge (~220 tokens, e.g. L40S) -> hits >= 90% of peak by M=2105 -> snaps to 2048
        assert_eq!(choose_prefill_cap(&ms, &roofline(220.0)), 2048);
        // High ridge (~600 tokens, e.g. Blackwell) -> >11% headroom past 2105 -> 4096
        assert_eq!(choose_prefill_cap(&ms, &roofline(600.0)), 4096);
    }

    #[test]
    fn tune_file_defaults_missing_prefill_caps() {
        let raw = r#"{
            "format": 2,
            "gpu": "Test GPU",
            "sm": 89,
            "driver": 12090,
            "tusk_version": "0.2.0",
            "int8": [],
            "fp8": null
        }"#;
        let f: TuneFile = serde_json::from_str(raw).unwrap();
        assert_eq!(f.prefill_cap_int8, None);
        assert_eq!(f.prefill_cap_fp8, None);
    }
}
