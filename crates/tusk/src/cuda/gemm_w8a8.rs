//! Host side of tusk's fused-epilogue W8A8 GEMM (kernels/src/gemm_w8a8.rs): the tile
//! configurations, the per-GPU selection tables, per-device tuning overrides
//! (`tusk tune-gemm`), and the launchers.

use super::launch::{Dim3, kernels};
use super::{CudaView, CudaViewMut, DevPtr, Stream, bf16, check_len, dev_ptr};
use anyhow::{Result, bail};
use std::sync::atomic::{AtomicI32, AtomicUsize, Ordering};

/// A tile configuration: CTA BM x BN, warp WM x WN, pipeline stages, stage width in bytes of K.
#[derive(Clone, Copy)]
struct Config {
    bm: u32,
    bn: u32,
    wm: u32,
    wn: u32,
    stages: u32,
    bks: u32,
}

impl Config {
    const fn threads(self) -> u32 {
        (self.bm / self.wm) * (self.bn / self.wn) * 32
    }
    const fn smem(self) -> u32 {
        self.stages * (self.bm + self.bn) * self.bks
    }
}

const fn c(bm: u32, bn: u32, wm: u32, wn: u32, stages: u32, bks: u32) -> Config {
    Config {
        bm,
        bn,
        wm,
        wn,
        stages,
        bks,
    }
}

/// Candidate configurations, indexed by config id (the kernels are `gemm_w8a8_{i8,f8}_c{id}`;
/// keep in step with `gemm_configs!` in kernels/src/gemm_w8a8.rs). All give bit-identical results.
const CONFIGS: [Config; 18] = [
    c(64, 128, 64, 32, 4, 64),
    c(128, 128, 64, 32, 4, 64),
    c(128, 256, 64, 64, 3, 64),
    c(256, 128, 64, 64, 3, 64),
    c(128, 128, 64, 64, 4, 64),
    c(64, 64, 32, 32, 4, 64),
    c(32, 64, 32, 16, 4, 64),
    c(64, 256, 64, 64, 4, 64),
    c(32, 128, 32, 32, 4, 64),
    c(128, 64, 64, 32, 4, 64),
    c(64, 64, 32, 32, 4, 128),
    c(32, 64, 32, 16, 6, 128),
    c(64, 32, 32, 16, 6, 128),
    c(64, 128, 64, 32, 3, 128),
    c(128, 128, 64, 32, 3, 128),
    c(32, 32, 16, 16, 8, 128),
    c(256, 64, 64, 32, 4, 64),
    c(128, 64, 64, 32, 4, 128),
];
const NUM_CONFIGS: usize = CONFIGS.len();

type GemmLauncher = fn(
    Dim3,
    Dim3,
    usize,
    &Stream,
    DevPtr,
    DevPtr,
    DevPtr,
    DevPtr,
    DevPtr,
    i32,
    i32,
    i32,
) -> Result<()>;

const INT8_LAUNCHERS: [GemmLauncher; NUM_CONFIGS] = [
    kernels::gemm_w8a8_i8_c0,
    kernels::gemm_w8a8_i8_c1,
    kernels::gemm_w8a8_i8_c2,
    kernels::gemm_w8a8_i8_c3,
    kernels::gemm_w8a8_i8_c4,
    kernels::gemm_w8a8_i8_c5,
    kernels::gemm_w8a8_i8_c6,
    kernels::gemm_w8a8_i8_c7,
    kernels::gemm_w8a8_i8_c8,
    kernels::gemm_w8a8_i8_c9,
    kernels::gemm_w8a8_i8_c10,
    kernels::gemm_w8a8_i8_c11,
    kernels::gemm_w8a8_i8_c12,
    kernels::gemm_w8a8_i8_c13,
    kernels::gemm_w8a8_i8_c14,
    kernels::gemm_w8a8_i8_c15,
    kernels::gemm_w8a8_i8_c16,
    kernels::gemm_w8a8_i8_c17,
];

#[cfg(tusk_has_fp8_kernels)]
const FP8_LAUNCHERS: [GemmLauncher; NUM_CONFIGS] = [
    kernels::gemm_w8a8_f8_c0,
    kernels::gemm_w8a8_f8_c1,
    kernels::gemm_w8a8_f8_c2,
    kernels::gemm_w8a8_f8_c3,
    kernels::gemm_w8a8_f8_c4,
    kernels::gemm_w8a8_f8_c5,
    kernels::gemm_w8a8_f8_c6,
    kernels::gemm_w8a8_f8_c7,
    kernels::gemm_w8a8_f8_c8,
    kernels::gemm_w8a8_f8_c9,
    kernels::gemm_w8a8_f8_c10,
    kernels::gemm_w8a8_f8_c11,
    kernels::gemm_w8a8_f8_c12,
    kernels::gemm_w8a8_f8_c13,
    kernels::gemm_w8a8_f8_c14,
    kernels::gemm_w8a8_f8_c15,
    kernels::gemm_w8a8_f8_c16,
    kernels::gemm_w8a8_f8_c17,
];

fn launcher(fp8: bool, config: usize) -> Result<GemmLauncher> {
    if !fp8 {
        return Ok(INT8_LAUNCHERS[config]);
    }
    #[cfg(tusk_has_fp8_kernels)]
    {
        Ok(FP8_LAUNCHERS[config])
    }
    #[cfg(not(tusk_has_fp8_kernels))]
    {
        bail!("W8A8 FP8 kernels were not compiled into this build (no sm_89+ target)")
    }
}

// Measured selection (`tusk tune-gemm`, weights streamed from DRAM, on an RTX 3060 for sm_86,
// an L40S for sm_89, and an RTX PRO 6000 Blackwell for sm_120): per model shape and M bucket, the
// fastest configuration, or CUBLAS unless the fused kernel was more than 3% faster than cuBLASLt +
// rescale. Only INT8 may use CUBLAS: its int32 sums are exact, so both paths give bit-identical
// results. FP8 always runs fused, since cuBLASLt's FP8 accumulation order differs and mixing paths
// by M would break batch invariance.
const CUBLAS: i32 = -1;
const NUM_SHAPES: usize = 15;
/// Unique decoder linear `(N, K)` shapes across `elephant-1` (0..5), `joey-1` (5..10), and
/// `mammoth-1` (10..15).
const SHAPES: [(i32, i32); NUM_SHAPES] = [
    // elephant-1 (9B)
    (12288, 4096),
    (10240, 4096),
    (4096, 4096),
    (24576, 4096),
    (4096, 12288),
    // joey-1 (2B)
    (8192, 2048),
    (5120, 2048),
    (2048, 2048),
    (12288, 2048),
    (2048, 6144),
    // mammoth-1 (27B)
    (16384, 5120),
    (14336, 5120),
    (5120, 6144),
    (34816, 5120),
    (5120, 17408),
];
/// M buckets, centred (geometrically) on the measured M = 16, 63, 128, 256, 629, 1024, 2105, 4096.
const BUCKET_MAX: [i32; 7] = [32, 90, 181, 401, 802, 1468, 2936];
/// The M each bucket was measured at (what tuning measures too).
const BUCKET_M: [i32; 8] = [16, 63, 128, 256, 629, 1024, 2105, 4096];
const INT8_SM86: [[i32; 8]; NUM_SHAPES] = [
    // elephant-1
    [15, 10, CUBLAS, 0, CUBLAS, CUBLAS, 2, 2],
    [11, 13, 14, CUBLAS, 0, CUBLAS, 2, CUBLAS],
    [15, 11, 17, 0, 2, CUBLAS, CUBLAS, CUBLAS],
    [11, 13, 17, CUBLAS, CUBLAS, 2, 2, 2],
    [15, 11, 17, 9, CUBLAS, CUBLAS, CUBLAS, CUBLAS],
    // joey-1
    [11, 10, 17, 9, 9, 9, 2, 2],
    [11, 10, 5, 0, 9, 0, 0, 2],
    [6, 6, 5, 5, 9, 9, 0, 2],
    [11, 13, 14, 0, 0, 0, 0, 2],
    [13, 13, 5, 0, 0, CUBLAS, CUBLAS, CUBLAS],
    // mammoth-1
    [15, 13, 14, 0, CUBLAS, CUBLAS, CUBLAS, CUBLAS],
    [15, 13, 14, CUBLAS, CUBLAS, CUBLAS, CUBLAS, CUBLAS],
    [11, 10, 17, 14, CUBLAS, CUBLAS, CUBLAS, CUBLAS],
    [15, 13, CUBLAS, CUBLAS, 2, 3, CUBLAS, CUBLAS],
    [11, 10, 17, 14, CUBLAS, CUBLAS, CUBLAS, CUBLAS],
];
const INT8_SM89: [[i32; 8]; NUM_SHAPES] = [
    // elephant-1
    [15, 15, 12, CUBLAS, CUBLAS, CUBLAS, 2, 2],
    [15, 15, 12, CUBLAS, 14, 14, 2, 3],
    [15, 15, 12, 17, 17, 3, CUBLAS, 3],
    [15, 15, 12, 10, 14, 14, 2, 2],
    [15, 15, 12, CUBLAS, 17, 3, 2, CUBLAS],
    // joey-1
    [12, 15, 10, 17, 13, CUBLAS, 14, 14],
    [11, 10, 5, 5, 13, CUBLAS, 14, 14],
    [12, 15, 11, 10, 5, 14, 14, CUBLAS],
    [12, 15, 12, CUBLAS, CUBLAS, 14, 2, 2],
    [15, 15, 11, 10, 9, 14, 2, CUBLAS],
    // mammoth-1
    [15, 15, 12, 17, 14, 3, 2, 2],
    [15, 15, 12, CUBLAS, 14, 14, 2, 2],
    [11, 15, CUBLAS, 14, 13, CUBLAS, 14, 2],
    [15, 15, 12, 17, 14, 2, 2, 2],
    [11, 15, CUBLAS, 14, 17, 17, 14, CUBLAS],
];
const FP8_SM89: [[i32; 8]; NUM_SHAPES] = [
    // elephant-1
    [15, 15, 12, 13, 2, 2, 2, 2],
    [15, 15, 12, 10, 14, 14, 2, 14],
    [12, 15, 10, 17, 5, 3, 2, 2],
    [15, 15, 12, 10, 14, 14, 2, 2],
    [15, 15, 12, 17, 17, 2, 2, 2],
    // joey-1
    [15, 15, 10, 17, 9, 14, 14, 14],
    [11, 10, 6, 5, 13, 0, 0, 14],
    [15, 15, 12, 10, 5, 9, 14, 9],
    [15, 15, 12, 13, 0, 14, 14, 2],
    [15, 15, 11, 10, 5, 14, 14, 2],
    // mammoth-1
    [15, 15, 10, 14, 14, 2, 2, 2],
    [15, 15, 12, 14, 14, 14, 2, 2],
    [11, 15, 13, 14, 13, 13, 14, 2],
    [15, 15, 12, 17, 2, 2, 2, 2],
    [11, 15, 17, 14, 13, 17, 14, 2],
];
const INT8_SM120: [[i32; 8]; NUM_SHAPES] = [
    // elephant-1
    [13, 13, CUBLAS, CUBLAS, CUBLAS, CUBLAS, CUBLAS, CUBLAS],
    [11, 10, CUBLAS, CUBLAS, CUBLAS, CUBLAS, CUBLAS, CUBLAS],
    [12, 12, 10, CUBLAS, CUBLAS, CUBLAS, CUBLAS, CUBLAS],
    [15, 15, 10, CUBLAS, CUBLAS, 0, 0, 0],
    [15, 12, 10, CUBLAS, CUBLAS, CUBLAS, CUBLAS, CUBLAS],
    // joey-1
    [11, 10, 13, CUBLAS, CUBLAS, CUBLAS, CUBLAS, CUBLAS],
    [15, 11, 10, CUBLAS, 5, CUBLAS, CUBLAS, CUBLAS],
    [15, 15, 12, 10, 17, CUBLAS, CUBLAS, CUBLAS],
    [13, 13, CUBLAS, CUBLAS, CUBLAS, CUBLAS, 0, 0],
    [15, 15, 11, 10, 17, CUBLAS, CUBLAS, CUBLAS],
    // mammoth-1
    [15, 12, CUBLAS, CUBLAS, CUBLAS, CUBLAS, CUBLAS, CUBLAS],
    [15, 12, CUBLAS, CUBLAS, CUBLAS, CUBLAS, CUBLAS, CUBLAS],
    [15, 11, 10, CUBLAS, CUBLAS, CUBLAS, CUBLAS, CUBLAS],
    [15, 12, 17, 14, 14, 14, 1, 1],
    [15, 11, CUBLAS, CUBLAS, CUBLAS, CUBLAS, CUBLAS, CUBLAS],
];
const FP8_SM120: [[i32; 8]; NUM_SHAPES] = [
    // elephant-1
    [13, 13, 14, 10, 14, 9, 0, 9],
    [11, 10, 17, 9, 9, 0, 0, 9],
    [15, 11, 10, 5, 9, 0, 14, 9],
    [15, 15, 10, 5, 9, 0, 0, 0],
    [15, 11, 10, 5, 14, 0, 14, 9],
    // joey-1
    [11, 10, 13, 5, 14, 0, 0, 0],
    [15, 11, 10, 5, 5, 3, 0, 0],
    [15, 15, 12, 10, 17, 5, 5, 0],
    [13, 13, 5, 5, 0, 0, 9, 9],
    [15, 15, 11, 10, 13, 5, 9, 9],
    // mammoth-1
    [15, 12, 10, 13, 9, 0, 0, 9],
    [15, 15, 14, 10, 0, 9, 0, 9],
    [15, 11, 10, 13, 0, 14, 0, 9],
    [15, 12, 17, 14, 9, 9, 0, 9],
    [15, 12, 10, 13, 0, 3, 3, 14],
];
const FP8_DEFAULT: [i32; 8] = [15, 15, 10, 17, 14, 14, 14, 14];

/// Per-device tuning (`tusk tune-gemm`) installs its measured choices here; UNSET falls back to
/// the built-in tables. Indices: [fp8][shape][bucket].
const UNSET: i32 = -2;
static TUNED: [[[AtomicI32; 8]; NUM_SHAPES]; 2] =
    [const { [const { [const { AtomicI32::new(UNSET) }; 8] }; NUM_SHAPES] }; 2];
/// Per-device tuned ragged prefill token cap (`0` = unset, fall back to built-in SM default).
static TUNED_PREFILL_CAP: [AtomicUsize; 2] = [AtomicUsize::new(0), AtomicUsize::new(0)];

fn choose_config(sm: i32, fp8: bool, m: i32, n: i32, k: i32) -> i32 {
    let mut bucket = 0;
    while bucket < 7 && m > BUCKET_MAX[bucket] {
        bucket += 1;
    }
    let shape = SHAPES.iter().rposition(|&s| s == (n, k));
    if let Some(s) = shape {
        let t = TUNED[fp8 as usize][s][bucket].load(Ordering::Relaxed);
        if t != UNSET {
            return t;
        }
    }
    if fp8 {
        return match shape {
            None => FP8_DEFAULT[bucket],
            Some(s) if sm >= 120 => FP8_SM120[s][bucket],
            Some(s) => FP8_SM89[s][bucket],
        };
    }
    match shape {
        None => CUBLAS,
        Some(s) if sm >= 120 => INT8_SM120[s][bucket],
        Some(s) if sm >= 89 => INT8_SM89[s][bucket],
        Some(s) => INT8_SM86[s][bucket],
    }
}

/// Launches one configuration. `Ok(false)` if the shape does not fit it.
fn launch_config(
    fp8: bool,
    config: usize,
    (x, sx): (CudaView<u8>, CudaView<f32>),
    (w, sw): (CudaView<u8>, CudaView<f32>),
    y: CudaViewMut<bf16>,
    (m, n, k): (usize, usize, usize),
    stream: &Stream,
) -> Result<bool> {
    if config >= NUM_CONFIGS {
        bail!("W8A8 GEMM: no configuration {config}");
    }
    check_len("W8A8 GEMM x", x.len(), m * k)?;
    check_len("W8A8 GEMM sx", sx.len(), m)?;
    check_len("W8A8 GEMM w", w.len(), n * k)?;
    check_len("W8A8 GEMM sw", sw.len(), n)?;
    check_len("W8A8 GEMM y", y.len(), m * n)?;
    let cfg = CONFIGS[config];
    if n % cfg.bn as usize != 0 || k % cfg.bks as usize != 0 {
        return Ok(false);
    }
    if m == 0 {
        return Ok(true);
    }
    let grid: Dim3 = ((m as u32).div_ceil(cfg.bm), n as u32 / cfg.bn).into();
    launcher(fp8, config)?(
        grid,
        cfg.threads().into(),
        cfg.smem() as usize,
        stream,
        dev_ptr(&x),
        dev_ptr(&sx),
        dev_ptr(&w),
        dev_ptr(&sw),
        dev_ptr(&y),
        m as i32,
        n as i32,
        k as i32,
    )?;
    Ok(true)
}

/// Runs the fused GEMM with the configuration the selection picks. `Ok(false)` when cuBLASLt
/// should run the call instead (shape not covered, or INT8 where cuBLASLt measured faster).
pub(crate) fn gemm_w8a8_fused(
    sm: i32,
    fp8: bool,
    x: (CudaView<u8>, CudaView<f32>),
    w: (CudaView<u8>, CudaView<f32>),
    y: CudaViewMut<bf16>,
    (m, n, k): (usize, usize, usize),
    stream: &Stream,
) -> Result<bool> {
    if m == 0 {
        return Ok(true);
    }
    match choose(sm, fp8, m as i32, n as i32, k as i32) {
        None => Ok(false),
        Some(config) => launch_config(fp8, config, x, w, y, (m, n, k), stream),
    }
}

/// `y[m, n] = bf16((x[m, k] . w[n, k]) * sx[m] * sw[n])` with one specific configuration
/// (benchmarks and tests). `Ok(false)` if the shape does not fit the configuration.
pub fn gemm_w8a8_config(
    fp8: bool,
    config: usize,
    x: CudaView<u8>,
    sx: CudaView<f32>,
    w: CudaView<u8>,
    sw: CudaView<f32>,
    y: CudaViewMut<bf16>,
    m: usize,
    n: usize,
    k: usize,
    stream: &Stream,
) -> Result<bool> {
    launch_config(fp8, config, (x, sx), (w, sw), y, (m, n, k), stream)
}

/// Number of fused tile configurations.
pub fn num_configs() -> usize {
    NUM_CONFIGS
}

// Tuning interface: the shapes and M buckets the selection table covers, and a setter for one
// cell (a configuration, or `None` for cuBLASLt; INT8 only).

/// The (N, K) weight shapes covered by the selection table.
pub fn shapes() -> &'static [(i32, i32)] {
    &SHAPES
}

/// The representative M of each bucket (what tuning times).
pub fn bucket_ms() -> &'static [i32] {
    &BUCKET_M
}

/// Overrides one selection cell.
pub fn set_tuned(fp8: bool, shape: usize, bucket: usize, config: Option<usize>) -> Result<()> {
    if shape >= SHAPES.len() || bucket >= BUCKET_M.len() {
        bail!("W8A8 tuning: no cell ({shape}, {bucket})");
    }
    let v = match config {
        None if fp8 => bail!("W8A8 tuning: FP8 always uses the fused kernel"),
        None => CUBLAS,
        Some(c) if c < NUM_CONFIGS => c as i32,
        Some(c) => bail!("W8A8 tuning: no configuration {c}"),
    };
    TUNED[fp8 as usize][shape][bucket].store(v, Ordering::Relaxed);
    Ok(())
}

/// The configuration the fused GEMM would use, or `None` when the call goes to cuBLASLt.
pub fn choose(sm: i32, fp8: bool, m: i32, n: i32, k: i32) -> Option<usize> {
    let c = choose_config(sm, fp8, m, n, k);
    (c != CUBLAS).then_some(c as usize)
}

/// Built-in default ragged multi-prefix prefill token cap per SM generation when no tuned cap is
/// installed. Chosen near the GEMM compute-bound knee so short cold prefixes pack together while
/// longer prefixes run solo without added queue latency.
pub const fn default_prefill_batch_token_cap(sm: i32) -> usize {
    if sm >= 120 {
        4096
    } else if sm >= 89 {
        2048
    } else {
        1024
    }
}

/// Installs a per-device tuned ragged prefill token cap for INT8 (`fp8 = false`) or FP8 (`true`).
pub fn set_tuned_prefill_cap(fp8: bool, cap: usize) -> Result<()> {
    if cap == 0 {
        bail!("W8A8 tuning: prefill token cap must be > 0");
    }
    TUNED_PREFILL_CAP[fp8 as usize].store(cap, Ordering::Relaxed);
    Ok(())
}

/// Active ragged multi-prefix prefill token cap (tuned value if installed, else SM default).
pub fn prefill_batch_token_cap(sm: i32, fp8: bool) -> usize {
    let tuned = TUNED_PREFILL_CAP[fp8 as usize].load(Ordering::Relaxed);
    if tuned > 0 {
        tuned
    } else {
        default_prefill_batch_token_cap(sm)
    }
}
