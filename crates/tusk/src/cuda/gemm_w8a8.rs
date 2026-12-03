//! Host side of tusk's fused-epilogue W8A8 GEMM (kernels/src/gemm_w8a8.rs): the tile
//! configurations, the per-GPU selection tables, per-device tuning overrides
//! (`tusk tune-gemm`), and the launchers.

use super::ffi::{self, CudaError, CudaStream};
use super::launch::Kernel;
use std::ffi::{c_int, c_void};
use std::sync::OnceLock;
use std::sync::atomic::{AtomicI32, Ordering};

pub const CUDA_ERROR_INVALID_VALUE: CudaError = 1;
pub const CUDA_ERROR_NOT_SUPPORTED: CudaError = 801;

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

const KERNEL_NAMES: [[&str; NUM_CONFIGS]; 2] = {
    macro_rules! names {
        ($p:literal) => {
            [
                concat!($p, "0"),
                concat!($p, "1"),
                concat!($p, "2"),
                concat!($p, "3"),
                concat!($p, "4"),
                concat!($p, "5"),
                concat!($p, "6"),
                concat!($p, "7"),
                concat!($p, "8"),
                concat!($p, "9"),
                concat!($p, "10"),
                concat!($p, "11"),
                concat!($p, "12"),
                concat!($p, "13"),
                concat!($p, "14"),
                concat!($p, "15"),
                concat!($p, "16"),
                concat!($p, "17"),
            ]
        };
    }
    [names!("gemm_w8a8_i8_c"), names!("gemm_w8a8_f8_c")]
};

// Measured selection (`sweep_w8a8_configs`, weights streamed from DRAM, on an RTX 3060 for sm_86
// and an L40S for sm_89+): per elephant-1 shape and M bucket, the fastest configuration, or
// CUBLAS unless the fused kernel was more than 3% faster than cuBLASLt + rescale. Only INT8 may
// use CUBLAS: its int32 sums are exact, so both paths give bit-identical results. FP8 always runs
// fused, since cuBLASLt's FP8 accumulation order differs and mixing paths by M would break batch
// invariance.
const CUBLAS: i32 = -1;
const SHAPES: [(i32, i32); 5] = [
    (12288, 4096),
    (10240, 4096),
    (4096, 4096),
    (24576, 4096),
    (4096, 12288),
];
/// M buckets, centred (geometrically) on the measured M = 16, 63, 128, 256, 629, 1024, 2105, 4096.
const BUCKET_MAX: [i32; 7] = [32, 90, 181, 401, 802, 1468, 2936];
/// The M each bucket was measured at (what tuning measures too).
const BUCKET_M: [i32; 8] = [16, 63, 128, 256, 629, 1024, 2105, 4096];
const INT8_SM86: [[i32; 8]; 5] = [
    [11, 13, CUBLAS, 9, CUBLAS, CUBLAS, CUBLAS, 2],
    [10, 13, 14, 0, CUBLAS, CUBLAS, CUBLAS, CUBLAS],
    [15, 10, CUBLAS, 13, 14, CUBLAS, CUBLAS, CUBLAS],
    [11, 13, 14, CUBLAS, CUBLAS, 2, 2, 2],
    [10, 11, CUBLAS, CUBLAS, CUBLAS, CUBLAS, CUBLAS, CUBLAS],
];
const INT8_SM89: [[i32; 8]; 5] = [
    [15, 12, 10, CUBLAS, CUBLAS, CUBLAS, 14, 14],
    [15, 15, 12, CUBLAS, 14, CUBLAS, 2, 14],
    [15, 15, 12, 13, CUBLAS, CUBLAS, CUBLAS, CUBLAS],
    [15, 12, 11, 14, 14, 14, 14, 3],
    [15, 15, 11, CUBLAS, CUBLAS, 3, CUBLAS, CUBLAS],
];
const FP8_SM89: [[i32; 8]; 5] = [
    [15, 12, 10, 17, 14, 14, 14, 14],
    [15, 15, 14, 10, 14, 14, 14, 14],
    [15, 15, 10, 17, 5, 14, 14, 14],
    [15, 12, 11, 14, 14, 14, 14, 14],
    [15, 15, 10, 13, 5, 3, 2, 3],
];
const FP8_DEFAULT: [i32; 8] = [15, 15, 10, 17, 14, 14, 14, 14];

/// Per-device tuning (`tusk tune-gemm`) installs its measured choices here; UNSET falls back to
/// the built-in tables. Indices: [fp8][shape][bucket].
const UNSET: i32 = -2;
static TUNED: [[[AtomicI32; 8]; 5]; 2] =
    [const { [const { [const { AtomicI32::new(UNSET) }; 8] }; 5] }; 2];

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
            Some(s) => FP8_SM89[s][bucket],
        };
    }
    match shape {
        None => CUBLAS,
        Some(s) if sm >= 89 => INT8_SM89[s][bucket],
        Some(s) => INT8_SM86[s][bucket],
    }
}

/// The kernel for (fp8, config), looked up and opted in to its dynamic shared memory once.
fn config_kernel(fp8: bool, config: usize) -> Result<Kernel, CudaError> {
    static KERNELS: [[OnceLock<Result<Kernel, CudaError>>; NUM_CONFIGS]; 2] =
        [const { [const { OnceLock::new() }; NUM_CONFIGS] }; 2];
    *KERNELS[fp8 as usize][config].get_or_init(|| {
        let k = Kernel::lookup(KERNEL_NAMES[fp8 as usize][config])?;
        // A driver call costing tens of microseconds: once per variant, not per launch.
        match k.set_max_dynamic_smem(CONFIGS[config].smem() as usize) {
            ffi::CUDA_SUCCESS => Ok(k),
            e => Err(e),
        }
    })
}

unsafe fn launch_config(
    fp8: bool,
    config: i32,
    x: *const c_void,
    sx: *const f32,
    w: *const c_void,
    sw: *const f32,
    y: *mut c_void,
    m: c_int,
    n: c_int,
    k: c_int,
    stream: CudaStream,
) -> CudaError {
    if config < 0 || config as usize >= NUM_CONFIGS {
        return CUDA_ERROR_INVALID_VALUE;
    }
    let cfg = CONFIGS[config as usize];
    if n % cfg.bn as i32 != 0 || k % cfg.bks as i32 != 0 {
        return CUDA_ERROR_NOT_SUPPORTED;
    }
    let kernel = match config_kernel(fp8, config as usize) {
        Ok(k) => k,
        Err(e) => return e,
    };
    let grid = ((m as u32).div_ceil(cfg.bm), n as u32 / cfg.bn);
    let (mut x, mut sx, mut w, mut sw, mut y, mut m, mut n, mut k) = (x, sx, w, sw, y, m, n, k);
    let args: [*mut c_void; 8] = [
        &mut x as *mut _ as *mut c_void,
        &mut sx as *mut _ as *mut c_void,
        &mut w as *mut _ as *mut c_void,
        &mut sw as *mut _ as *mut c_void,
        &mut y as *mut _ as *mut c_void,
        &mut m as *mut _ as *mut c_void,
        &mut n as *mut _ as *mut c_void,
        &mut k as *mut _ as *mut c_void,
    ];
    unsafe { kernel.launch(grid, cfg.threads(), cfg.smem() as usize, stream, &args) }
}

/// Runs the fused GEMM with the configuration the selection picks. Returns
/// cudaErrorNotSupported when cuBLASLt should run the call instead (shape not covered, or INT8
/// where cuBLASLt measured faster); the caller falls back.
pub unsafe fn tusk_gemm_w8a8_fused(
    sm: c_int,
    fp8: c_int,
    x_q: *const c_void,
    sx: *const f32,
    w_q: *const c_void,
    sw: *const f32,
    y_bf16: *mut c_void,
    m: c_int,
    n: c_int,
    k: c_int,
    stream: CudaStream,
) -> CudaError {
    if m <= 0 {
        return ffi::CUDA_SUCCESS;
    }
    let config = choose_config(sm, fp8 != 0, m, n, k);
    if config == CUBLAS {
        return CUDA_ERROR_NOT_SUPPORTED;
    }
    unsafe { launch_config(fp8 != 0, config, x_q, sx, w_q, sw, y_bf16, m, n, k, stream) }
}

/// Runs one specific configuration (benchmarks and tests). cudaErrorNotSupported if the shape
/// does not fit it, cudaErrorInvalidValue for an unknown configuration.
pub unsafe fn tusk_gemm_w8a8_fused_config(
    fp8: c_int,
    config: c_int,
    x_q: *const c_void,
    sx: *const f32,
    w_q: *const c_void,
    sw: *const f32,
    y_bf16: *mut c_void,
    m: c_int,
    n: c_int,
    k: c_int,
    stream: CudaStream,
) -> CudaError {
    if m <= 0 {
        return ffi::CUDA_SUCCESS;
    }
    unsafe { launch_config(fp8 != 0, config, x_q, sx, w_q, sw, y_bf16, m, n, k, stream) }
}

pub unsafe fn tusk_gemm_w8a8_num_configs() -> c_int {
    NUM_CONFIGS as c_int
}

// Tuning interface: the shapes and buckets the selection table covers, and a setter for one cell
// (config index, or -1 for cuBLASLt; INT8 only).
pub unsafe fn tusk_gemm_w8a8_num_shapes() -> c_int {
    SHAPES.len() as c_int
}
pub unsafe fn tusk_gemm_w8a8_num_buckets() -> c_int {
    BUCKET_M.len() as c_int
}
pub unsafe fn tusk_gemm_w8a8_shape(i: c_int, n: *mut c_int, k: *mut c_int) {
    let (sn, sk) = SHAPES[i as usize];
    unsafe {
        *n = sn;
        *k = sk;
    }
}
pub unsafe fn tusk_gemm_w8a8_bucket_m(b: c_int) -> c_int {
    BUCKET_M[b as usize]
}
pub unsafe fn tusk_gemm_w8a8_set_tuned(
    fp8: c_int,
    shape: c_int,
    bucket: c_int,
    config: c_int,
) -> CudaError {
    if !(0..5).contains(&shape) || !(0..8).contains(&bucket) {
        return CUDA_ERROR_INVALID_VALUE;
    }
    if config < CUBLAS || config >= NUM_CONFIGS as i32 || (fp8 != 0 && config == CUBLAS) {
        return CUDA_ERROR_INVALID_VALUE;
    }
    TUNED[(fp8 != 0) as usize][shape as usize][bucket as usize].store(config, Ordering::Relaxed);
    ffi::CUDA_SUCCESS
}

/// The configuration `tusk_gemm_w8a8_fused` would pick, or -1 when the call goes to cuBLASLt.
pub unsafe fn tusk_gemm_w8a8_choose(sm: c_int, fp8: c_int, m: c_int, n: c_int, k: c_int) -> c_int {
    choose_config(sm, fp8 != 0, m, n, k)
}
