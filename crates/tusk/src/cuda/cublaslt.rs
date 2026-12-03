//! tusk's GEMM entry points: cuBLASLt (BF16, and the INT8/FP8 fallbacks) with cached plans and
//! one shared algorithm per shape for batch invariance, in front of tusk's own fused W8A8 kernel.
//! Talks to libcublasLt / libcublas directly through the minimal FFI below.

use super::ffi::{self, CudaError, CudaStream, TuskCublasCtx};
use super::gemm_w8a8::{CUDA_ERROR_NOT_SUPPORTED, tusk_gemm_w8a8_fused};
use std::collections::HashMap;
use std::ffi::{c_char, c_int, c_void};
use std::sync::OnceLock;

// ---------------------------------------------------------------------------------------------
// cuBLASLt / cuBLAS FFI (values from cublasLt.h, cublas_api.h, library_types.h)
// ---------------------------------------------------------------------------------------------

type Status = c_int;
type LtHandle = *mut c_void;
type MatmulDesc = *mut c_void;
type MatrixLayout = *mut c_void;
type MatmulPref = *mut c_void;
type BlasHandle = *mut c_void;

const STATUS_SUCCESS: Status = 0;
const STATUS_ARCH_MISMATCH: Status = 8;
const STATUS_NOT_SUPPORTED: Status = 15;

const OP_N: i32 = 0;
const OP_T: i32 = 1;
const GEMM_DEFAULT_TENSOR_OP: c_int = 99;
const COMPUTE_32F: c_int = 68;
const COMPUTE_32I: c_int = 72;

const R_32F: c_int = 0;
const R_8I: c_int = 3;
const R_32I: c_int = 10;
const R_16BF: c_int = 14;
const R_8F_E4M3: c_int = 28;

const DESC_TRANSA: c_int = 3;
const DESC_TRANSB: c_int = 4;
const DESC_A_SCALE_POINTER: c_int = 17;
const DESC_B_SCALE_POINTER: c_int = 18;
const DESC_FAST_ACCUM: c_int = 25;
const DESC_A_SCALE_MODE: c_int = 31;
const DESC_B_SCALE_MODE: c_int = 32;
const SCALE_SCALAR_32F: i32 = 0;
const SCALE_OUTER_VEC_32F: i32 = 3;

const PREF_MAX_WORKSPACE_BYTES: c_int = 1;
const PREF_REDUCTION_SCHEME_MASK: c_int = 3;
const REDUCTION_SCHEME_NONE: u32 = 0;
const REDUCTION_SCHEME_INPLACE: u32 = 1;
const REDUCTION_SCHEME_COMPUTE_TYPE: u32 = 2;
const REDUCTION_SCHEME_OUTPUT_TYPE: u32 = 4;

const ALGO_CONFIG_ID: c_int = 0;
const ALGO_CONFIG_TILE_ID: c_int = 1;
const ALGO_CONFIG_SPLITK_NUM: c_int = 2;
const ALGO_CONFIG_REDUCTION_SCHEME: c_int = 3;

const CUDA_DEV_ATTR_MAJOR: c_int = 75;
const CUDA_DEV_ATTR_MINOR: c_int = 76;

#[repr(C)]
#[derive(Clone, Copy, Default)]
struct MatmulAlgo {
    data: [u64; 8],
}

#[repr(C)]
#[derive(Clone, Copy, Default)]
struct HeuristicResult {
    algo: MatmulAlgo,
    workspace_size: usize,
    state: Status,
    waves_count: f32,
    reserved: [c_int; 4],
}

#[link(name = "cublasLt")]
unsafe extern "C" {
    fn cublasLtCreate(handle: *mut LtHandle) -> Status;
    fn cublasLtDestroy(handle: LtHandle) -> Status;
    fn cublasLtMatmulDescCreate(desc: *mut MatmulDesc, compute: c_int, scale_type: c_int)
    -> Status;
    fn cublasLtMatmulDescDestroy(desc: MatmulDesc) -> Status;
    fn cublasLtMatmulDescSetAttribute(
        desc: MatmulDesc,
        attr: c_int,
        buf: *const c_void,
        size: usize,
    ) -> Status;
    fn cublasLtMatrixLayoutCreate(
        layout: *mut MatrixLayout,
        ty: c_int,
        rows: u64,
        cols: u64,
        ld: i64,
    ) -> Status;
    fn cublasLtMatrixLayoutDestroy(layout: MatrixLayout) -> Status;
    fn cublasLtMatmulPreferenceCreate(pref: *mut MatmulPref) -> Status;
    fn cublasLtMatmulPreferenceDestroy(pref: MatmulPref) -> Status;
    fn cublasLtMatmulPreferenceSetAttribute(
        pref: MatmulPref,
        attr: c_int,
        buf: *const c_void,
        size: usize,
    ) -> Status;
    fn cublasLtMatmulAlgoGetHeuristic(
        handle: LtHandle,
        desc: MatmulDesc,
        a: MatrixLayout,
        b: MatrixLayout,
        c: MatrixLayout,
        d: MatrixLayout,
        pref: MatmulPref,
        requested: c_int,
        results: *mut HeuristicResult,
        returned: *mut c_int,
    ) -> Status;
    fn cublasLtMatmulAlgoCheck(
        handle: LtHandle,
        desc: MatmulDesc,
        a: MatrixLayout,
        b: MatrixLayout,
        c: MatrixLayout,
        d: MatrixLayout,
        algo: *const MatmulAlgo,
        result: *mut HeuristicResult,
    ) -> Status;
    fn cublasLtMatmulAlgoConfigGetAttribute(
        algo: *const MatmulAlgo,
        attr: c_int,
        buf: *mut c_void,
        size: usize,
        written: *mut usize,
    ) -> Status;
    fn cublasLtMatmul(
        handle: LtHandle,
        desc: MatmulDesc,
        alpha: *const c_void,
        a: *const c_void,
        a_desc: MatrixLayout,
        b: *const c_void,
        b_desc: MatrixLayout,
        beta: *const c_void,
        c: *const c_void,
        c_desc: MatrixLayout,
        d: *mut c_void,
        d_desc: MatrixLayout,
        algo: *const MatmulAlgo,
        workspace: *mut c_void,
        workspace_size: usize,
        stream: CudaStream,
    ) -> Status;
}

#[link(name = "cublas")]
unsafe extern "C" {
    fn cublasCreate_v2(handle: *mut BlasHandle) -> Status;
    fn cublasDestroy_v2(handle: BlasHandle) -> Status;
    fn cublasSetStream_v2(handle: BlasHandle, stream: CudaStream) -> Status;
    fn cublasGemmEx(
        handle: BlasHandle,
        transa: c_int,
        transb: c_int,
        m: c_int,
        n: c_int,
        k: c_int,
        alpha: *const c_void,
        a: *const c_void,
        a_type: c_int,
        lda: c_int,
        b: *const c_void,
        b_type: c_int,
        ldb: c_int,
        beta: *const c_void,
        c: *mut c_void,
        c_type: c_int,
        ldc: c_int,
        compute: c_int,
        algo: c_int,
    ) -> Status;
}

unsafe extern "C" {
    fn cudaGetDeviceProperties(prop: *mut c_void, device: c_int) -> CudaError;
    fn cudaDriverGetVersion(version: *mut c_int) -> CudaError;
}

/// Sets a matmul-descriptor attribute from a value.
unsafe fn set_desc<T>(desc: MatmulDesc, attr: c_int, v: &T) -> bool {
    unsafe {
        cublasLtMatmulDescSetAttribute(desc, attr, v as *const T as *const c_void, size_of::<T>())
            == STATUS_SUCCESS
    }
}

// ---------------------------------------------------------------------------------------------
// Context, plans and algorithm selection
// ---------------------------------------------------------------------------------------------

const MAX_ACC_SCRATCH_BYTES: usize = 64 * 1024 * 1024; // 64 MiB hard cap

/// Plan kinds: 1 = INT8, 2 = FP8 outer-vector scaled, 3 = FP8 scalar -> fp32 fallback, 4 = BF16.
#[derive(Clone, Copy, PartialEq, Eq, Hash)]
struct PlanKey {
    kind: i32,
    m_eff: i32,
    n: i32,
    k: i32,
}

#[derive(Clone, Copy, PartialEq, Eq, Hash)]
struct ShapeKey {
    kind: i32,
    n: i32,
    k: i32,
}

struct CachedPlan {
    desc: MatmulDesc,
    a_desc: MatrixLayout,
    b_desc: MatrixLayout,
    c_desc: MatrixLayout,
    algo: MatmulAlgo,
    has_algo: bool,
}

impl CachedPlan {
    fn new() -> Self {
        CachedPlan {
            desc: std::ptr::null_mut(),
            a_desc: std::ptr::null_mut(),
            b_desc: std::ptr::null_mut(),
            c_desc: std::ptr::null_mut(),
            algo: MatmulAlgo::default(),
            has_algo: false,
        }
    }

    fn destroy(&mut self) {
        unsafe {
            if !self.c_desc.is_null() {
                cublasLtMatrixLayoutDestroy(self.c_desc);
            }
            if !self.b_desc.is_null() {
                cublasLtMatrixLayoutDestroy(self.b_desc);
            }
            if !self.a_desc.is_null() {
                cublasLtMatrixLayoutDestroy(self.a_desc);
            }
            if !self.desc.is_null() {
                cublasLtMatmulDescDestroy(self.desc);
            }
        }
        *self = CachedPlan::new();
    }
}

/// One cuBLASLt algorithm per FP8/BF16 GEMM shape, shared by every M (see `select_shared_algo`).
#[derive(Clone, Copy, Default)]
struct SharedAlgo {
    algo: MatmulAlgo,
    ok: bool,
    fast_accum: bool,
}

struct Ctx {
    lt: LtHandle,
    blas: BlasHandle,
    pref: MatmulPref,
    last_blas_stream: CudaStream,
    workspace: *mut c_void,
    workspace_bytes: usize,
    acc_scratch: *mut c_void,
    acc_bytes: usize,
    pad_x_scratch: *mut c_void,
    pad_x_bytes: usize,
    pad_y_scratch: *mut c_void,
    pad_y_bytes: usize,
    pad_sx_scratch: *mut f32,
    pad_sx_elems: usize,
    d_one_f32: *mut f32,
    fp8_outer_vec_ok: bool,
    /// Benchmarks: bypass the fused kernel (also TUSK_GEMM_BACKEND=cublaslt).
    force_cublaslt: bool,
    sm: i32,
    plans: HashMap<PlanKey, CachedPlan>,
    shared_algos: HashMap<ShapeKey, SharedAlgo>,
}

unsafe fn ensure_buf(ptr: &mut *mut c_void, cap: &mut usize, needed: usize) -> bool {
    if needed <= *cap {
        return true;
    }
    unsafe {
        if !ptr.is_null() && ffi::cudaFree(*ptr) != ffi::CUDA_SUCCESS {
            return false;
        }
        *ptr = std::ptr::null_mut();
        *cap = 0;
        if ffi::cudaMalloc(ptr, needed) != ffi::CUDA_SUCCESS {
            return false;
        }
    }
    *cap = needed;
    true
}

impl Ctx {
    /// First heuristic candidate that does not use non-deterministic in-place (atomic) split-K.
    unsafe fn select_deterministic_heuristic(&self, plan: &CachedPlan) -> Option<MatmulAlgo> {
        const MAX_CANDS: usize = 8;
        let mut cands = [HeuristicResult::default(); MAX_CANDS];
        let mut returned = 0;
        let st = unsafe {
            cublasLtMatmulAlgoGetHeuristic(
                self.lt,
                plan.desc,
                plan.a_desc,
                plan.b_desc,
                plan.c_desc,
                plan.c_desc,
                self.pref,
                MAX_CANDS as c_int,
                cands.as_mut_ptr(),
                &mut returned,
            )
        };
        if st != STATUS_SUCCESS || returned <= 0 {
            return None;
        }
        for cand in &cands[..returned as usize] {
            if cand.state != STATUS_SUCCESS {
                continue;
            }
            let mut red = REDUCTION_SCHEME_NONE;
            let mut sz = 0usize;
            let cst = unsafe {
                cublasLtMatmulAlgoConfigGetAttribute(
                    &cand.algo,
                    ALGO_CONFIG_REDUCTION_SCHEME,
                    &mut red as *mut u32 as *mut c_void,
                    size_of::<u32>(),
                    &mut sz,
                )
            };
            if cst == STATUS_SUCCESS && red == REDUCTION_SCHEME_INPLACE {
                continue;
            }
            return Some(cand.algo);
        }
        None
    }

    /// Creates the matmul descriptor and A/B/C layouts for one (kind, M_eff, N, K); no algorithm.
    unsafe fn build_plan_descs(&self, kind: i32, m_eff: i32, n: i32, k: i32) -> Option<CachedPlan> {
        let mut plan = CachedPlan::new();
        let ok = unsafe { self.fill_plan_descs(&mut plan, kind, m_eff as u64, n as u64, k as u64) };
        if ok {
            Some(plan)
        } else {
            plan.destroy();
            None
        }
    }

    unsafe fn fill_plan_descs(
        &self,
        plan: &mut CachedPlan,
        kind: i32,
        m_eff: u64,
        n: u64,
        k: u64,
    ) -> bool {
        unsafe {
            let layouts = |plan: &mut CachedPlan, a: c_int, b: c_int, c: c_int| {
                cublasLtMatrixLayoutCreate(&mut plan.a_desc, a, k, n, k as i64) == STATUS_SUCCESS
                    && cublasLtMatrixLayoutCreate(&mut plan.b_desc, b, k, m_eff, k as i64)
                        == STATUS_SUCCESS
                    && cublasLtMatrixLayoutCreate(&mut plan.c_desc, c, n, m_eff, n as i64)
                        == STATUS_SUCCESS
            };
            let trans = |desc: MatmulDesc| {
                set_desc(desc, DESC_TRANSA, &OP_T) && set_desc(desc, DESC_TRANSB, &OP_N)
            };
            match kind {
                1 => {
                    // INT8: CUDA_R_8I x CUDA_R_8I -> CUDA_R_32I
                    cublasLtMatmulDescCreate(&mut plan.desc, COMPUTE_32I, R_32I) == STATUS_SUCCESS
                        && trans(plan.desc)
                        && layouts(plan, R_8I, R_8I, R_32I)
                }
                2 => {
                    // FP8 outer-vector scaled -> BF16
                    if cublasLtMatmulDescCreate(&mut plan.desc, COMPUTE_32F, R_32F)
                        != STATUS_SUCCESS
                        || !trans(plan.desc)
                    {
                        return false;
                    }
                    let mode = SCALE_OUTER_VEC_32F;
                    // Dummy 16B-aligned scale pointers for the heuristic lookup (set per call).
                    let dummy: *const c_void = self.workspace;
                    set_desc(plan.desc, DESC_A_SCALE_MODE, &mode)
                        && set_desc(plan.desc, DESC_B_SCALE_MODE, &mode)
                        && set_desc(plan.desc, DESC_A_SCALE_POINTER, &dummy)
                        && set_desc(plan.desc, DESC_B_SCALE_POINTER, &dummy)
                        && layouts(plan, R_8F_E4M3, R_8F_E4M3, R_16BF)
                }
                4 => {
                    // BF16 x BF16 -> BF16, fp32 accumulation
                    cublasLtMatmulDescCreate(&mut plan.desc, COMPUTE_32F, R_32F) == STATUS_SUCCESS
                        && trans(plan.desc)
                        && layouts(plan, R_16BF, R_16BF, R_16BF)
                }
                _ => {
                    // FP8 scalar-1.0 -> FP32 fallback
                    if cublasLtMatmulDescCreate(&mut plan.desc, COMPUTE_32F, R_32F)
                        != STATUS_SUCCESS
                        || !trans(plan.desc)
                    {
                        return false;
                    }
                    let mode = SCALE_SCALAR_32F;
                    set_desc(plan.desc, DESC_A_SCALE_MODE, &mode)
                        && set_desc(plan.desc, DESC_B_SCALE_MODE, &mode)
                        && set_desc(plan.desc, DESC_A_SCALE_POINTER, &self.d_one_f32)
                        && set_desc(plan.desc, DESC_B_SCALE_POINTER, &self.d_one_f32)
                        && layouts(plan, R_8F_E4M3, R_8F_E4M3, R_32F)
                }
            }
        }
    }

    /// Picks the algorithm for an FP8 or BF16 plan. Batch invariance: one cuBLASLt algorithm per
    /// (kind, N, K), chosen at a fixed reference M and reused for every M. Per-M heuristics pick
    /// different kernels (tile shape, split-K) for different batch sizes, which changes each
    /// output element's summation order, so a token's result would depend on what else was
    /// batched with it.
    unsafe fn select_shared_algo(
        &mut self,
        kind: i32,
        m_eff: i32,
        n: i32,
        k: i32,
        plan: &mut CachedPlan,
    ) -> bool {
        let skey = ShapeKey { kind, n, k };
        if !self.shared_algos.contains_key(&skey) {
            // Largest M a plan of this kind and N is ever built for, so every smaller M is within
            // what was validated. FP8 outer-vector and BF16 are not chunked: up to a full prefill.
            let m_ref = if kind == 3 {
                fp8_scalar_max_rows(n)
            } else {
                16384
            };
            let mut shared = SharedAlgo::default();
            if let Some(mut r) = unsafe { self.build_plan_descs(kind, m_ref, n, k) } {
                let mut algo = unsafe { self.select_deterministic_heuristic(&r) };
                // Some cuBLASLt/driver versions for sm_89/sm_120 FP8 only offer FAST_ACCUM=1.
                if algo.is_none()
                    && (kind == 2 || kind == 3)
                    && unsafe { set_desc(r.desc, DESC_FAST_ACCUM, &1i8) }
                {
                    algo = unsafe { self.select_deterministic_heuristic(&r) };
                    shared.fast_accum = algo.is_some();
                }
                if let Some(a) = algo {
                    shared.algo = a;
                    shared.ok = true;
                }
                r.destroy();
            }
            if shared.ok {
                log_algo("shared", kind, m_ref, n, k, &shared.algo, shared.fast_accum);
            }
            self.shared_algos.insert(skey, shared);
        }
        let shared = self.shared_algos[&skey];
        if !shared.ok {
            return false;
        }
        if shared.fast_accum && !unsafe { set_desc(plan.desc, DESC_FAST_ACCUM, &1i8) } {
            return false;
        }
        let mut check = HeuristicResult::default();
        let st = unsafe {
            cublasLtMatmulAlgoCheck(
                self.lt,
                plan.desc,
                plan.a_desc,
                plan.b_desc,
                plan.c_desc,
                plan.c_desc,
                &shared.algo,
                &mut check,
            )
        };
        if st == STATUS_SUCCESS && check.workspace_size <= self.workspace_bytes {
            plan.algo = shared.algo;
            return true;
        }
        // The shared algorithm cannot run this M: fall back to a per-M choice. Correct, but this
        // shape is no longer batch-invariant, so say so.
        eprintln!(
            "[tusk gemm] warning: shared algorithm (kind {kind}) rejected for M_eff={m_eff} N={n} K={k} \
             (status {st}); using a per-M algorithm, results for this shape may vary with batch size"
        );
        match unsafe { self.select_deterministic_heuristic(plan) } {
            Some(a) => {
                plan.algo = a;
                log_algo("per-M fallback", kind, m_eff, n, k, &a, shared.fast_accum);
                true
            }
            None => false,
        }
    }

    /// The cached plan for (kind, M_eff, N, K), built on first use; None if descriptors failed.
    unsafe fn plan(&mut self, kind: i32, m_eff: i32, n: i32, k: i32) -> Option<&mut CachedPlan> {
        let key = PlanKey { kind, m_eff, n, k };
        if !self.plans.contains_key(&key) {
            let mut plan = unsafe { self.build_plan_descs(kind, m_eff, n, k) }?;
            if kind == 2 || kind == 3 || kind == 4 {
                plan.has_algo = unsafe { self.select_shared_algo(kind, m_eff, n, k, &mut plan) };
            } else {
                // INT8 accumulates exactly in int32, so any algorithm gives identical results.
                if let Some(a) = unsafe { self.select_deterministic_heuristic(&plan) } {
                    plan.algo = a;
                    plan.has_algo = true;
                }
            }
            self.plans.insert(key, plan);
        }
        self.plans.get_mut(&key)
    }

    /// cuBLAS on `stream` (set only when it changes).
    unsafe fn blas_on(&mut self, stream: CudaStream) -> Status {
        if self.last_blas_stream != stream {
            let st = unsafe { cublasSetStream_v2(self.blas, stream) };
            if st != STATUS_SUCCESS {
                return st;
            }
            self.last_blas_stream = stream;
        }
        STATUS_SUCCESS
    }

    /// Pads `x` to `m_eff` rows (zero-filled) in scratch unless the caller already did
    /// (`m_cap >= m_eff`); returns the matrix to use, or Err(-1 / -4).
    unsafe fn padded_x(
        &mut self,
        x: *const c_void,
        m: i32,
        m_eff: i32,
        m_cap: i32,
        k: i32,
        stream: CudaStream,
    ) -> Result<*const c_void, c_int> {
        if m_eff == m || m_cap >= m_eff {
            return Ok(x);
        }
        let (mu, ku) = (m as usize, k as usize);
        unsafe {
            if !ensure_buf(
                &mut self.pad_x_scratch,
                &mut self.pad_x_bytes,
                m_eff as usize * ku,
            ) {
                return Err(-1);
            }
            if ffi::cudaMemcpyAsync(
                self.pad_x_scratch,
                x,
                mu * ku,
                ffi::CUDA_MEMCPY_DEVICE_TO_DEVICE,
                stream,
            ) != ffi::CUDA_SUCCESS
            {
                return Err(-4);
            }
            if ffi::cudaMemsetAsync(
                (self.pad_x_scratch as *mut u8).add(mu * ku) as *mut c_void,
                0,
                (m_eff - m) as usize * ku,
                stream,
            ) != ffi::CUDA_SUCCESS
            {
                return Err(-4);
            }
        }
        Ok(self.pad_x_scratch)
    }

    unsafe fn gemm_int8_chunk(
        &mut self,
        x: *const c_void,
        sx: *const f32,
        w: *const c_void,
        sw: *const f32,
        y: *mut c_void,
        m: i32,
        m_cap: i32,
        n: i32,
        k: i32,
        stream: CudaStream,
    ) -> c_int {
        let m_eff = (m + 3) & !3;
        // Zero-copy fast path when the caller pre-padded and zeroed rows [M..M_eff).
        let x_use = match unsafe { self.padded_x(x, m, m_eff, m_cap, k, stream) } {
            Ok(p) => p,
            Err(e) => return e,
        };
        let acc_needed = m_eff as usize * n as usize * 4;
        if !unsafe { ensure_buf(&mut self.acc_scratch, &mut self.acc_bytes, acc_needed) } {
            return -1;
        }
        let (lt, ws, ws_bytes, acc) = (
            self.lt,
            self.workspace,
            self.workspace_bytes,
            self.acc_scratch,
        );
        let alpha = 1i32;
        let beta = 0i32;
        let st = match unsafe { self.plan(1, m_eff, n, k) } {
            Some(plan) if plan.has_algo => unsafe {
                cublasLtMatmul(
                    lt,
                    plan.desc,
                    &alpha as *const i32 as *const c_void,
                    w,
                    plan.a_desc,
                    x_use,
                    plan.b_desc,
                    &beta as *const i32 as *const c_void,
                    acc,
                    plan.c_desc,
                    acc,
                    plan.c_desc,
                    &plan.algo,
                    ws,
                    ws_bytes,
                    stream,
                )
            },
            _ => unsafe {
                let st = self.blas_on(stream);
                if st != STATUS_SUCCESS {
                    return st;
                }
                cublasGemmEx(
                    self.blas,
                    OP_T,
                    OP_N,
                    n,
                    m_eff,
                    k,
                    &alpha as *const i32 as *const c_void,
                    w,
                    R_8I,
                    k,
                    x_use,
                    R_8I,
                    k,
                    &beta as *const i32 as *const c_void,
                    acc,
                    R_32I,
                    n,
                    COMPUTE_32I,
                    GEMM_DEFAULT_TENSOR_OP,
                )
            },
        };
        if st != STATUS_SUCCESS {
            return st;
        }
        let ce = unsafe {
            super::quant::tusk_dequant_i32_to_bf16(acc as *const i32, sx, sw, y, m, n, stream)
        };
        if ce == ffi::CUDA_SUCCESS { 0 } else { -2 }
    }

    unsafe fn gemm_fp8_scalar_chunk(
        &mut self,
        x: *const c_void,
        sx: *const f32,
        w: *const c_void,
        sw: *const f32,
        y: *mut c_void,
        m: i32,
        m_cap: i32,
        n: i32,
        k: i32,
        stream: CudaStream,
    ) -> c_int {
        let m_eff = (m + 15) & !15;
        let x_use = match unsafe { self.padded_x(x, m, m_eff, m_cap, k, stream) } {
            Ok(p) => p,
            Err(e) => return e,
        };
        let acc_needed = m_eff as usize * n as usize * 4;
        if !unsafe { ensure_buf(&mut self.acc_scratch, &mut self.acc_bytes, acc_needed) } {
            return -1;
        }
        let (lt, ws, ws_bytes, acc) = (
            self.lt,
            self.workspace,
            self.workspace_bytes,
            self.acc_scratch,
        );
        let Some(plan) = (unsafe { self.plan(3, m_eff, n, k) }) else {
            return -3;
        };
        if !plan.has_algo {
            return -3;
        }
        let alpha = 1.0f32;
        let beta = 0.0f32;
        let st = unsafe {
            cublasLtMatmul(
                lt,
                plan.desc,
                &alpha as *const f32 as *const c_void,
                w,
                plan.a_desc,
                x_use,
                plan.b_desc,
                &beta as *const f32 as *const c_void,
                acc,
                plan.c_desc,
                acc,
                plan.c_desc,
                &plan.algo,
                ws,
                ws_bytes,
                stream,
            )
        };
        if st != STATUS_SUCCESS {
            return st;
        }
        // The scalar fallback consumes the original `sx` directly.
        let ce = unsafe {
            super::quant::tusk_dequant_f32_to_bf16(acc as *const f32, sx, sw, y, m, n, stream)
        };
        if ce == ffi::CUDA_SUCCESS { 0 } else { -2 }
    }

    /// tusk's own W8A8 GEMM fuses the dequantization into its epilogue; cuBLASLt plus a separate
    /// rescale pass stays as the fallback for other shapes, and can be forced with
    /// TUSK_GEMM_BACKEND=cublaslt (A/B benchmarks). Some(rc) when the fused kernel handled the call.
    unsafe fn try_fused_w8a8(
        &self,
        fp8: bool,
        x: *const c_void,
        sx: *const f32,
        w: *const c_void,
        sw: *const f32,
        y: *mut c_void,
        m: i32,
        n: i32,
        k: i32,
        stream: CudaStream,
    ) -> Option<c_int> {
        static FORCED_CUBLASLT: OnceLock<bool> = OnceLock::new();
        let forced = *FORCED_CUBLASLT
            .get_or_init(|| std::env::var("TUSK_GEMM_BACKEND").is_ok_and(|v| v == "cublaslt"));
        if forced || self.force_cublaslt || (fp8 && self.sm < 89) {
            return None;
        }
        let e = unsafe {
            tusk_gemm_w8a8_fused(self.sm, fp8 as c_int, x, sx, w, sw, y, m, n, k, stream)
        };
        if e == CUDA_ERROR_NOT_SUPPORTED {
            unsafe { ffi::cudaGetLastError() }; // clear; fall back to cuBLASLt
            return None;
        }
        Some(if e == ffi::CUDA_SUCCESS { 0 } else { -6 })
    }
}

fn gemm_debug() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        std::env::var("TUSK_GEMM_DEBUG").is_ok_and(|v| !v.is_empty() && !v.starts_with('0'))
    })
}

fn log_algo(
    what: &str,
    kind: i32,
    m_eff: i32,
    n: i32,
    k: i32,
    algo: &MatmulAlgo,
    fast_accum: bool,
) {
    if !gemm_debug() {
        return;
    }
    let get = |attr: c_int| -> i64 {
        let mut v = 0i32;
        let mut sz = 0usize;
        unsafe {
            cublasLtMatmulAlgoConfigGetAttribute(
                algo,
                attr,
                &mut v as *mut i32 as *mut c_void,
                4,
                &mut sz,
            )
        };
        v as i64
    };
    let (id, tile, splitk) = (
        get(ALGO_CONFIG_ID),
        get(ALGO_CONFIG_TILE_ID),
        get(ALGO_CONFIG_SPLITK_NUM),
    );
    let red = get(ALGO_CONFIG_REDUCTION_SCHEME) as u32;
    eprintln!(
        "[tusk gemm] {what} kind={kind} M_eff={m_eff} N={n} K={k} algo_id={id} tile={tile} splitk={splitk} \
         reduction={red} fast_accum={}",
        fast_accum as i32
    );
}

/// Rows per call on the FP8 scalar->fp32 path: its fp32 accumulator is capped at
/// MAX_ACC_SCRATCH_BYTES.
fn fp8_scalar_max_rows(n: i32) -> i32 {
    let max_rows = (MAX_ACC_SCRATCH_BYTES / (n as usize * 4)) as i32;
    ((max_rows / 16) * 16).max(16)
}

unsafe fn ctx<'a>(raw: TuskCublasCtx) -> &'a mut Ctx {
    unsafe { &mut *(raw as *mut Ctx) }
}

// ---------------------------------------------------------------------------------------------
// Entry points (same names and signatures as the old C API)
// ---------------------------------------------------------------------------------------------

pub unsafe fn tusk_cublas_create(device_id: c_int) -> TuskCublasCtx {
    unsafe {
        if ffi::cudaSetDevice(device_id) != ffi::CUDA_SUCCESS {
            return std::ptr::null_mut();
        }
        let (mut major, mut minor) = (0, 0);
        if ffi::cudaDeviceGetAttribute(&mut major, CUDA_DEV_ATTR_MAJOR, device_id)
            != ffi::CUDA_SUCCESS
            || ffi::cudaDeviceGetAttribute(&mut minor, CUDA_DEV_ATTR_MINOR, device_id)
                != ffi::CUDA_SUCCESS
        {
            return std::ptr::null_mut();
        }
        let mut c = Box::new(Ctx {
            lt: std::ptr::null_mut(),
            blas: std::ptr::null_mut(),
            pref: std::ptr::null_mut(),
            last_blas_stream: std::ptr::null_mut(),
            workspace: std::ptr::null_mut(),
            workspace_bytes: 32 * 1024 * 1024,
            acc_scratch: std::ptr::null_mut(),
            acc_bytes: 0,
            pad_x_scratch: std::ptr::null_mut(),
            pad_x_bytes: 0,
            pad_y_scratch: std::ptr::null_mut(),
            pad_y_bytes: 0,
            pad_sx_scratch: std::ptr::null_mut(),
            pad_sx_elems: 0,
            d_one_f32: std::ptr::null_mut(),
            fp8_outer_vec_ok: false,
            force_cublaslt: false,
            sm: major * 10 + minor,
            plans: HashMap::new(),
            shared_algos: HashMap::new(),
        });
        // Ban in-place split-K (fp32 atomicAdd) for strict cross-restart determinism.
        let red_mask = REDUCTION_SCHEME_COMPUTE_TYPE | REDUCTION_SCHEME_OUTPUT_TYPE;
        let one = 1.0f32;
        let ok = cublasLtCreate(&mut c.lt) == STATUS_SUCCESS
            && cublasCreate_v2(&mut c.blas) == STATUS_SUCCESS
            && cublasLtMatmulPreferenceCreate(&mut c.pref) == STATUS_SUCCESS
            && cublasLtMatmulPreferenceSetAttribute(
                c.pref,
                PREF_MAX_WORKSPACE_BYTES,
                &c.workspace_bytes as *const usize as *const c_void,
                size_of::<usize>(),
            ) == STATUS_SUCCESS
            && cublasLtMatmulPreferenceSetAttribute(
                c.pref,
                PREF_REDUCTION_SCHEME_MASK,
                &red_mask as *const u32 as *const c_void,
                size_of::<u32>(),
            ) == STATUS_SUCCESS
            && ffi::cudaMalloc(&mut c.workspace, c.workspace_bytes) == ffi::CUDA_SUCCESS
            && ffi::cudaMalloc(&mut c.d_one_f32 as *mut *mut f32 as *mut *mut c_void, 4)
                == ffi::CUDA_SUCCESS
            && ffi::cudaMemcpy(
                c.d_one_f32 as *mut c_void,
                &one as *const f32 as *const c_void,
                4,
                ffi::CUDA_MEMCPY_HOST_TO_DEVICE,
            ) == ffi::CUDA_SUCCESS;
        let raw = Box::into_raw(c) as TuskCublasCtx;
        if !ok {
            tusk_cublas_destroy(raw);
            return std::ptr::null_mut();
        }
        // Probe whether cuBLASLt supports OUTER_VEC_32F row-wise FP8 scaling on this GPU/driver.
        let c = ctx(raw);
        c.fp8_outer_vec_ok = c.sm >= 89 && c.plan(2, 16, 4096, 4096).is_some_and(|p| p.has_algo);
        raw
    }
}

pub unsafe fn tusk_cublas_destroy(raw: TuskCublasCtx) {
    if raw.is_null() {
        return;
    }
    let mut c = unsafe { Box::from_raw(raw as *mut Ctx) };
    for plan in c.plans.values_mut() {
        plan.destroy();
    }
    unsafe {
        for p in [
            c.d_one_f32 as *mut c_void,
            c.pad_sx_scratch as *mut c_void,
            c.pad_y_scratch,
            c.pad_x_scratch,
            c.acc_scratch,
            c.workspace,
        ] {
            if !p.is_null() {
                ffi::cudaFree(p);
            }
        }
        if !c.pref.is_null() {
            cublasLtMatmulPreferenceDestroy(c.pref);
        }
        if !c.blas.is_null() {
            cublasDestroy_v2(c.blas);
        }
        if !c.lt.is_null() {
            cublasLtDestroy(c.lt);
        }
    }
}

pub unsafe fn tusk_cublas_fp8_outer_vec_supported(raw: TuskCublasCtx) -> c_int {
    if raw.is_null() {
        0
    } else {
        unsafe { ctx(raw).fp8_outer_vec_ok as c_int }
    }
}

/// Benchmarks: route W8A8 GEMMs through cuBLASLt + rescale instead of the fused kernel.
pub unsafe fn tusk_cublas_set_force_cublaslt(raw: TuskCublasCtx, force: c_int) {
    if !raw.is_null() {
        unsafe { ctx(raw).force_cublaslt = force != 0 };
    }
}

/// Identity of a device for keying per-device tuning: name (NUL-terminated, truncated to `len`)
/// and the driver's CUDA version (e.g. 12090).
pub unsafe fn tusk_device_identity(
    device: c_int,
    name: *mut c_char,
    len: c_int,
    driver_version: *mut c_int,
) -> CudaError {
    // cudaDeviceProp starts with `char name[256]`; its total size varies by CUDA version, so
    // give the runtime a buffer far larger than any version's struct.
    #[repr(C, align(16))]
    struct Props([u8; 8192]);
    let mut props = Box::new(Props([0; 8192]));
    unsafe {
        let e = cudaGetDeviceProperties(props.0.as_mut_ptr() as *mut c_void, device);
        if e != ffi::CUDA_SUCCESS {
            return e;
        }
        if len > 0 {
            let src = &props.0[..256];
            let n = src
                .iter()
                .position(|&b| b == 0)
                .unwrap_or(256)
                .min(len as usize - 1);
            std::ptr::copy_nonoverlapping(src.as_ptr() as *const c_char, name, n);
            *name.add(n) = 0;
        }
        cudaDriverGetVersion(driver_version)
    }
}

/// Row-major BF16 GEMM: Y[M, N] = X[M, K] @ W[N, K]^T (FP32 compute).
pub unsafe fn tusk_gemm_bf16(
    raw: TuskCublasCtx,
    x_bf16: *const c_void,
    w_bf16: *const c_void,
    y_bf16: *mut c_void,
    m: c_int,
    n: c_int,
    k: c_int,
    stream: CudaStream,
) -> c_int {
    if m <= 0 || n <= 0 || k <= 0 {
        return 0;
    }
    let c = unsafe { ctx(raw) };
    let alpha = 1.0f32;
    let beta = 0.0f32;
    let (lt, ws, ws_bytes) = (c.lt, c.workspace, c.workspace_bytes);
    // cuBLASLt with one shared algorithm per (N, K), so results do not depend on M.
    if let Some(plan) = unsafe { c.plan(4, m, n, k) }
        && plan.has_algo
    {
        return unsafe {
            cublasLtMatmul(
                lt,
                plan.desc,
                &alpha as *const f32 as *const c_void,
                w_bf16,
                plan.a_desc,
                x_bf16,
                plan.b_desc,
                &beta as *const f32 as *const c_void,
                y_bf16,
                plan.c_desc,
                y_bf16,
                plan.c_desc,
                &plan.algo,
                ws,
                ws_bytes,
                stream,
            )
        };
    }
    // No cuBLASLt algorithm for this shape: plain cuBLAS (correct, but not batch-invariant).
    unsafe {
        let st = c.blas_on(stream);
        if st != STATUS_SUCCESS {
            return st;
        }
        cublasGemmEx(
            c.blas,
            OP_T,
            OP_N,
            n,
            m,
            k,
            &alpha as *const f32 as *const c_void,
            w_bf16,
            R_16BF,
            k,
            x_bf16,
            R_16BF,
            k,
            &beta as *const f32 as *const c_void,
            y_bf16,
            R_16BF,
            n,
            COMPUTE_32F,
            GEMM_DEFAULT_TENSOR_OP,
        )
    }
}

/// Row-major W8A8 INT8 GEMM: fused kernel, else cuBLASLt in 64 MiB-capped M chunks + rescale.
pub unsafe fn tusk_gemm_int8_w8a8(
    raw: TuskCublasCtx,
    x_i8: *const c_void,
    sx: *const f32,
    w_i8: *const c_void,
    sw: *const f32,
    y_bf16: *mut c_void,
    m: c_int,
    m_cap: c_int,
    n: c_int,
    k: c_int,
    stream: CudaStream,
) -> c_int {
    if m <= 0 || n <= 0 || k <= 0 {
        return 0;
    }
    let c = unsafe { ctx(raw) };
    if let Some(rc) =
        unsafe { c.try_fused_w8a8(false, x_i8, sx, w_i8, sw, y_bf16, m, n, k, stream) }
    {
        return rc;
    }
    let m_cap = m_cap.max(m);
    let max_rows = (((MAX_ACC_SCRATCH_BYTES / (n as usize * 4)) as i32 / 16) * 16).max(16);
    let mut m0 = 0;
    while m0 < m {
        let mc = (m - m0).min(max_rows);
        let rc = unsafe {
            c.gemm_int8_chunk(
                (x_i8 as *const u8).add(m0 as usize * k as usize) as *const c_void,
                sx.add(m0 as usize),
                w_i8,
                sw,
                (y_bf16 as *mut u16).add(m0 as usize * n as usize) as *mut c_void,
                mc,
                m_cap - m0,
                n,
                k,
                stream,
            )
        };
        if rc != 0 {
            return rc;
        }
        m0 += max_rows;
    }
    0
}

/// Row-major W8A8 FP8 GEMM: fused kernel, else cuBLASLt outer-vector scaling, else the scalar
/// fp32 path in 64 MiB-capped chunks + rescale.
pub unsafe fn tusk_gemm_fp8_w8a8(
    raw: TuskCublasCtx,
    x_fp8: *const c_void,
    sx: *const f32,
    w_fp8: *const c_void,
    sw: *const f32,
    y_bf16: *mut c_void,
    m: c_int,
    m_cap: c_int,
    n: c_int,
    k: c_int,
    stream: CudaStream,
) -> c_int {
    if m <= 0 || n <= 0 || k <= 0 {
        return 0;
    }
    let c = unsafe { ctx(raw) };
    if let Some(rc) =
        unsafe { c.try_fused_w8a8(true, x_fp8, sx, w_fp8, sw, y_bf16, m, n, k, stream) }
    {
        return rc;
    }
    let m_cap = m_cap.max(m);

    if c.fp8_outer_vec_ok {
        let rc = unsafe { fp8_outer_vec(c, x_fp8, sx, w_fp8, sw, y_bf16, m, m_cap, n, k, stream) };
        if let Some(rc) = rc {
            return rc;
        }
    }

    // Scalar-1.0 -> FP32 fallback (always within the 64 MiB accumulator cap).
    let max_rows = fp8_scalar_max_rows(n);
    let mut m0 = 0;
    while m0 < m {
        let mc = (m - m0).min(max_rows);
        let rc = unsafe {
            c.gemm_fp8_scalar_chunk(
                (x_fp8 as *const u8).add(m0 as usize * k as usize) as *const c_void,
                sx.add(m0 as usize),
                w_fp8,
                sw,
                (y_bf16 as *mut u16).add(m0 as usize * n as usize) as *mut c_void,
                mc,
                m_cap - m0,
                n,
                k,
                stream,
            )
        };
        if rc != 0 {
            return rc;
        }
        m0 += max_rows;
    }
    0
}

/// The cuBLASLt outer-vector-scaled FP8 path. None when this shape should use the scalar path.
unsafe fn fp8_outer_vec(
    c: &mut Ctx,
    x_fp8: *const c_void,
    sx: *const f32,
    w_fp8: *const c_void,
    sw: *const f32,
    y_bf16: *mut c_void,
    m: c_int,
    m_cap: c_int,
    n: c_int,
    k: c_int,
    stream: CudaStream,
) -> Option<c_int> {
    let m_eff = (m + 15) & !15;
    match unsafe { c.plan(2, m_eff, n, k) } {
        Some(p) if p.has_algo => {}
        _ => return None,
    }
    let mut x_use = x_fp8;
    let mut sx_use = sx;
    let mut y_use = y_bf16;
    let need_copyback = m_eff != m && m_cap < m_eff;
    if need_copyback {
        x_use = match unsafe { c.padded_x(x_fp8, m, m_eff, m_cap, k, stream) } {
            Ok(p) => p,
            Err(e) => return Some(e),
        };
        unsafe {
            if m_eff as usize > c.pad_sx_elems {
                if !c.pad_sx_scratch.is_null()
                    && ffi::cudaFree(c.pad_sx_scratch as *mut c_void) != ffi::CUDA_SUCCESS
                {
                    return Some(-1);
                }
                c.pad_sx_scratch = std::ptr::null_mut();
                c.pad_sx_elems = 0;
                if ffi::cudaMalloc(
                    &mut c.pad_sx_scratch as *mut *mut f32 as *mut *mut c_void,
                    m_eff as usize * 4,
                ) != ffi::CUDA_SUCCESS
                {
                    return Some(-1);
                }
                c.pad_sx_elems = m_eff as usize;
            }
            if ffi::cudaMemcpyAsync(
                c.pad_sx_scratch as *mut c_void,
                sx as *const c_void,
                m as usize * 4,
                ffi::CUDA_MEMCPY_DEVICE_TO_DEVICE,
                stream,
            ) != ffi::CUDA_SUCCESS
            {
                return Some(-4);
            }
            if ffi::cudaMemsetAsync(
                c.pad_sx_scratch.add(m as usize) as *mut c_void,
                0,
                (m_eff - m) as usize * 4,
                stream,
            ) != ffi::CUDA_SUCCESS
            {
                return Some(-4);
            }
            sx_use = c.pad_sx_scratch;
            let need_y = m_eff as usize * n as usize * 2;
            if !ensure_buf(&mut c.pad_y_scratch, &mut c.pad_y_bytes, need_y) {
                return Some(-1);
            }
            y_use = c.pad_y_scratch;
        }
    }
    let (lt, ws, ws_bytes) = (c.lt, c.workspace, c.workspace_bytes);
    let plan = unsafe { c.plan(2, m_eff, n, k) }.expect("plan cached above");
    unsafe {
        if !set_desc(plan.desc, DESC_A_SCALE_POINTER, &sw)
            || !set_desc(plan.desc, DESC_B_SCALE_POINTER, &sx_use)
        {
            return Some(-5);
        }
    }
    let alpha = 1.0f32;
    let beta = 0.0f32;
    let st = unsafe {
        cublasLtMatmul(
            lt,
            plan.desc,
            &alpha as *const f32 as *const c_void,
            w_fp8,
            plan.a_desc,
            x_use,
            plan.b_desc,
            &beta as *const f32 as *const c_void,
            y_use,
            plan.c_desc,
            y_use,
            plan.c_desc,
            &plan.algo,
            ws,
            ws_bytes,
            stream,
        )
    };
    if st == STATUS_SUCCESS {
        if need_copyback
            && unsafe {
                ffi::cudaMemcpyAsync(
                    y_bf16,
                    y_use,
                    m as usize * n as usize * 2,
                    ffi::CUDA_MEMCPY_DEVICE_TO_DEVICE,
                    stream,
                )
            } != ffi::CUDA_SUCCESS
        {
            return Some(-4);
        }
        return Some(0);
    }
    if st == STATUS_NOT_SUPPORTED || st == STATUS_ARCH_MISMATCH {
        // Gracefully demote this shape to the scalar-1.0 -> FP32 + dequant fallback.
        plan.has_algo = false;
        return None;
    }
    Some(st)
}
