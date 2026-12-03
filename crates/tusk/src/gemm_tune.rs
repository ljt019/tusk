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

use crate::cuda::{CublasContext, CudaStream, DeviceBuffer, GpuInfo, cuda_check, ffi};
use anyhow::{Context, Result, bail};
use half::bf16;
use serde::{Deserialize, Serialize};
use std::cell::Cell;
use std::ffi::c_char;
use std::path::{Path, PathBuf};
use std::time::Instant;
use tracing::warn;

/// Bump when the table layout or its meaning changes; older files are ignored.
const FORMAT: u32 = 1;
const CUDA_ERROR_NOT_SUPPORTED: i32 = 801;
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
}

#[derive(Debug, Clone)]
pub struct DeviceId {
    pub name: String,
    pub sm: i32,
    pub driver: i32,
}

pub fn device_id(gpu: &GpuInfo) -> Result<DeviceId> {
    let mut name = [0 as c_char; 256];
    let mut driver = 0i32;
    unsafe {
        cuda_check(
            ffi::tusk_device_identity(
                gpu.device_id,
                name.as_mut_ptr(),
                name.len() as i32,
                &mut driver,
            ),
            "device identity",
        )?;
    }
    let name = unsafe { std::ffi::CStr::from_ptr(name.as_ptr()) }
        .to_string_lossy()
        .into_owned();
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
    let n_shapes = unsafe { ffi::tusk_gemm_w8a8_num_shapes() };
    (0..n_shapes)
        .map(|i| {
            let (mut n, mut k) = (0, 0);
            unsafe { ffi::tusk_gemm_w8a8_shape(i, &mut n, &mut k) };
            (n as usize, k as usize)
        })
        .collect()
}

fn bucket_ms() -> Vec<usize> {
    let n = unsafe { ffi::tusk_gemm_w8a8_num_buckets() };
    (0..n)
        .map(|b| unsafe { ffi::tusk_gemm_w8a8_bucket_m(b) } as usize)
        .collect()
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
                unsafe {
                    cuda_check(
                        ffi::tusk_gemm_w8a8_set_tuned(i32::from(fp8), s as i32, b as i32, cfg),
                        "set GEMM tuning",
                    )?;
                }
            }
        }
    }
    Ok(())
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
    let stream = CudaStream::new()?;
    let cublas = CublasContext::new(gpu.device_id)?;
    unsafe { ffi::tusk_cublas_set_force_cublaslt(cublas.raw(), 1) };
    let n_cfg = unsafe { ffi::tusk_gemm_w8a8_num_configs() };
    let modes: &[bool] = if gpu.supports_native_fp8() {
        &[false, true]
    } else {
        &[false]
    };
    let (shapes, ms) = (shapes(), bucket_ms());

    let time = |f: &dyn Fn() -> i32| -> Result<f64> {
        for _ in 0..2 {
            f();
        }
        stream.synchronize()?;
        let iters = 10;
        let t0 = Instant::now();
        for _ in 0..iters {
            f();
        }
        stream.synchronize()?;
        Ok(t0.elapsed().as_secs_f64() / iters as f64 * 1e6)
    };

    let mut int8 = Vec::new();
    let mut fp8_table = Vec::new();
    for &fp8 in modes {
        for &(n, k) in &shapes {
            let w = DeviceBuffer::from_slice(&rand_bf16(n * k, 1, 0.05))?;
            let wq = DeviceBuffer::alloc(n * k)?;
            let sw = DeviceBuffer::alloc(n * 4)?;
            unsafe {
                let rc = if fp8 {
                    ffi::tusk_quantize_rows_fp8(
                        w.as_ptr(),
                        wq.as_mut_ptr(),
                        sw.as_mut_ptr() as *mut f32,
                        n as i32,
                        k as i32,
                        stream.raw(),
                    )
                } else {
                    ffi::tusk_hadamard_quantize_rows_int8(
                        w.as_ptr(),
                        wq.as_mut_ptr(),
                        sw.as_mut_ptr() as *mut f32,
                        n as i32,
                        n as i32,
                        k as i32,
                        stream.raw(),
                    )
                };
                cuda_check(rc, "quantize tuning weights")?;
            }
            drop(w);
            // Rotate through enough weight copies to exceed L2, so every timed GEMM streams its
            // weights from DRAM as in a forward pass (each layer has different weights).
            let copies: Vec<DeviceBuffer> = (0..((256usize << 20) / (n * k)).max(2))
                .map(|_| {
                    let c = DeviceBuffer::alloc(n * k)?;
                    unsafe {
                        cuda_check(
                            ffi::cudaMemcpy(
                                c.as_mut_ptr(),
                                wq.as_ptr(),
                                n * k,
                                ffi::CUDA_MEMCPY_DEVICE_TO_DEVICE,
                            ),
                            "copy tuning weights",
                        )?;
                    }
                    Ok(c)
                })
                .collect::<Result<_>>()?;
            let next = Cell::new(0usize);
            let w_next = || {
                let i = next.get();
                next.set(i + 1);
                copies[i % copies.len()].as_ptr()
            };

            let mut row = Vec::with_capacity(ms.len());
            for &m in &ms {
                let x = DeviceBuffer::from_slice(&rand_bf16(m * k, 2, 1.0))?;
                let xq = DeviceBuffer::alloc(m * k)?;
                let sx = DeviceBuffer::alloc(m * 4)?;
                let y = DeviceBuffer::alloc(m * n * 2)?;
                unsafe {
                    let rc = if fp8 {
                        ffi::tusk_quantize_tokens_fp8(
                            x.as_ptr(),
                            xq.as_mut_ptr(),
                            sx.as_mut_ptr() as *mut f32,
                            m as i32,
                            m as i32,
                            k as i32,
                            stream.raw(),
                        )
                    } else {
                        ffi::tusk_hadamard_quantize_rows_int8(
                            x.as_ptr(),
                            xq.as_mut_ptr(),
                            sx.as_mut_ptr() as *mut f32,
                            m as i32,
                            m as i32,
                            k as i32,
                            stream.raw(),
                        )
                    };
                    cuda_check(rc, "quantize tuning activations")?;
                }
                let read_y = || -> Result<Vec<u16>> {
                    stream.synchronize()?;
                    let mut out = vec![0u16; m * n];
                    y.copy_to_host(&mut out)?;
                    Ok(out)
                };

                let mut reference: Option<Vec<u16>> = None;
                let mut best = (f64::INFINITY, -1i32);
                for cfg in 0..n_cfg {
                    let run = |wp| unsafe {
                        ffi::tusk_gemm_w8a8_fused_config(
                            i32::from(fp8),
                            cfg,
                            xq.as_ptr(),
                            sx.as_ptr() as *const f32,
                            wp,
                            sw.as_ptr() as *const f32,
                            y.as_mut_ptr(),
                            m as i32,
                            n as i32,
                            k as i32,
                            stream.raw(),
                        )
                    };
                    let rc = run(wq.as_ptr());
                    if rc == CUDA_ERROR_NOT_SUPPORTED {
                        unsafe { ffi::cudaGetLastError() };
                        continue;
                    }
                    cuda_check(rc, "fused W8A8 GEMM")?;
                    let out = read_y()?;
                    match &reference {
                        None => reference = Some(out),
                        Some(r) if *r != out => bail!(
                            "configuration {cfg} is not bit-identical to the others \
                             (fp8={fp8} M={m} N={n} K={k}); refusing to tune"
                        ),
                        Some(_) => {}
                    }
                    let t = time(&|| run(w_next()))?;
                    if t < best.0 {
                        best = (t, cfg);
                    }
                }
                let choice = if fp8 {
                    best.1
                } else {
                    let run_lt = |wp| unsafe {
                        ffi::tusk_gemm_int8_w8a8(
                            cublas.raw(),
                            xq.as_ptr(),
                            sx.as_ptr() as *const f32,
                            wp,
                            sw.as_ptr() as *const f32,
                            y.as_mut_ptr(),
                            m as i32,
                            m as i32,
                            n as i32,
                            k as i32,
                            stream.raw(),
                        )
                    };
                    if run_lt(wq.as_ptr()) != 0 {
                        bail!("cuBLASLt INT8 GEMM failed (M={m} N={n} K={k})");
                    }
                    if reference.as_ref() != Some(&read_y()?) {
                        bail!(
                            "cuBLASLt INT8 is not bit-identical to the fused kernel (M={m} N={n} K={k}); refusing to tune"
                        );
                    }
                    let t_lt = time(&|| run_lt(w_next()))?;
                    progress(&format!(
                        "int8 N={n:>5} K={k:>5} M={m:>4}: fused cfg {:>2} {:>8.1} us, cuBLASLt {t_lt:>8.1} us",
                        best.1, best.0
                    ));
                    if best.0 < t_lt * FUSED_MARGIN {
                        best.1
                    } else {
                        -1
                    }
                };
                if fp8 {
                    progress(&format!(
                        "fp8  N={n:>5} K={k:>5} M={m:>4}: fused cfg {:>2} {:>8.1} us",
                        best.1, best.0
                    ));
                }
                row.push(choice);
            }
            if fp8 {
                fp8_table.push(row)
            } else {
                int8.push(row)
            }
        }
    }
    Ok(TuneFile {
        format: FORMAT,
        gpu: id.name,
        sm: id.sm,
        driver: id.driver,
        tusk_version: env!("CARGO_PKG_VERSION").to_string(),
        int8,
        fp8: modes.contains(&true).then_some(fp8_table),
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
