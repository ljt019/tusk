//! tusk's GEMM entry points: cuBLASLt (BF16, and the INT8/FP8 fallbacks) with cached plans and
//! one shared algorithm per shape for batch invariance, in front of tusk's own fused W8A8 kernel.
//!
//! cuBLAS and cuBLASLt are reached through cudarc's bindings. Their handles, descriptors and
//! layouts live in small RAII wrappers; device operands arrive as typed views, and raw addresses
//! appear only where they are handed to a cuBLAS call.

use crate::gpu::{self, DeviceBuf, DeviceView, DeviceViewMut, Stream, bf16, check_len, dev_addr};
use crate::weights::QuantMode;
use anyhow::{Context, Result, anyhow, bail};
use cudarc::cublas::{result as blas_r, sys as blas};
use cudarc::cublaslt::{result as lt_r, sys as lt};
use std::cell::{Cell, RefCell};
use std::collections::HashMap;
use std::ffi::c_void;
use std::sync::OnceLock;

use lt::cublasLtMatmulDescAttributes_t as DescAttr;
use lt::cublasLtReductionScheme_t as Reduction;
use lt::cublasStatus_t as Status;

type Algo = lt::cublasLtMatmulAlgo_t;

/// cuBLASLt workspace; algorithms needing more are skipped.
const WORKSPACE_BYTES: usize = 32 * 1024 * 1024;
/// Cap on the fp32/int32 accumulator of the cuBLASLt + rescale paths; longer calls are chunked.
const MAX_ACC_SCRATCH_BYTES: usize = 64 * 1024 * 1024;

// ---------------------------------------------------------------------------------------------
// RAII wrappers over cuBLAS(Lt) handles
// ---------------------------------------------------------------------------------------------

struct LtHandle(lt::cublasLtHandle_t);
impl Drop for LtHandle {
    fn drop(&mut self) {
        // SAFETY: created by `lt_r::create_handle`, destroyed once.
        unsafe { lt_r::destroy_handle(self.0).ok() };
    }
}

struct BlasHandle(blas::cublasHandle_t);
impl Drop for BlasHandle {
    fn drop(&mut self) {
        // SAFETY: created by `blas_r::create_handle`, destroyed once.
        unsafe { blas_r::destroy_handle(self.0).ok() };
    }
}

/// A matmul descriptor.
struct Desc(lt::cublasLtMatmulDesc_t);
impl Desc {
    fn new(compute: lt::cublasComputeType_t, scale: lt::cudaDataType) -> Result<Self> {
        Ok(Self(lt_r::create_matmul_desc(compute, scale)?))
    }
    /// Sets an attribute. `T` must be the attribute's documented type (cublasLt.h).
    fn set<T: Copy>(&self, attr: DescAttr, v: T) -> Result<()> {
        // SAFETY: the descriptor is live; cuBLASLt copies `size_of::<T>()` bytes out of `v`.
        unsafe {
            lt_r::set_matmul_desc_attribute(
                self.0,
                attr,
                &v as *const T as *const c_void,
                size_of::<T>(),
            )
        }
        .map_err(|e| anyhow!("cuBLASLt matmul descriptor attribute {attr:?}: {e}"))
    }
    fn transpose_a(&self) -> Result<()> {
        self.set(
            DescAttr::CUBLASLT_MATMUL_DESC_TRANSA,
            blas::cublasOperation_t::CUBLAS_OP_T as i32,
        )?;
        self.set(
            DescAttr::CUBLASLT_MATMUL_DESC_TRANSB,
            blas::cublasOperation_t::CUBLAS_OP_N as i32,
        )
    }
}
impl Drop for Desc {
    fn drop(&mut self) {
        // SAFETY: created by `lt_r::create_matmul_desc`, destroyed once.
        unsafe { lt_r::destroy_matmul_desc(self.0).ok() };
    }
}

/// A column-major matrix layout.
struct Layout(lt::cublasLtMatrixLayout_t);
impl Layout {
    fn new(ty: lt::cudaDataType, rows: u64, cols: u64, ld: i64) -> Result<Self> {
        Ok(Self(lt_r::create_matrix_layout(ty, rows, cols, ld)?))
    }
}
impl Drop for Layout {
    fn drop(&mut self) {
        // SAFETY: created by `lt_r::create_matrix_layout`, destroyed once.
        unsafe { lt_r::destroy_matrix_layout(self.0).ok() };
    }
}

struct Pref(lt::cublasLtMatmulPreference_t);
impl Pref {
    fn new() -> Result<Self> {
        let pref = Self(lt_r::create_matmul_pref()?);
        // Ban in-place split-K (fp32 atomicAdd) for strict cross-restart determinism.
        let reductions = Reduction::CUBLASLT_REDUCTION_SCHEME_COMPUTE_TYPE as u32
            | Reduction::CUBLASLT_REDUCTION_SCHEME_OUTPUT_TYPE as u32;
        pref.set(
            lt::cublasLtMatmulPreferenceAttributes_t::CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES,
            WORKSPACE_BYTES,
        )?;
        pref.set(
            lt::cublasLtMatmulPreferenceAttributes_t::CUBLASLT_MATMUL_PREF_REDUCTION_SCHEME_MASK,
            reductions,
        )?;
        Ok(pref)
    }
    fn set<T: Copy>(&self, attr: lt::cublasLtMatmulPreferenceAttributes_t, v: T) -> Result<()> {
        // SAFETY: the preference is live; cuBLASLt copies `size_of::<T>()` bytes out of `v`.
        unsafe {
            lt_r::set_matmul_pref_attribute(
                self.0,
                attr,
                &v as *const T as *const c_void,
                size_of::<T>(),
            )
        }
        .map_err(|e| anyhow!("cuBLASLt preference attribute {attr:?}: {e}"))
    }
}
impl Drop for Pref {
    fn drop(&mut self) {
        // SAFETY: created by `lt_r::create_matmul_pref`, destroyed once.
        unsafe { lt_r::destroy_matmul_pref(self.0).ok() };
    }
}

/// A configuration attribute of an algorithm, for diagnostics and the reduction-scheme filter.
fn algo_attr(algo: &Algo, attr: lt::cublasLtMatmulAlgoConfigAttributes_t) -> Option<u32> {
    let mut v = 0u32;
    let mut written = 0usize;
    // SAFETY: `algo` is a valid algorithm struct and `v` has room for the 4-byte attributes
    // queried here (ids, tile, split-K count, reduction scheme).
    let st = unsafe {
        lt::cublasLtMatmulAlgoConfigGetAttribute(
            algo,
            attr,
            &mut v as *mut u32 as *mut c_void,
            size_of::<u32>(),
            &mut written,
        )
    };
    (st == Status::CUBLAS_STATUS_SUCCESS).then_some(v)
}

// ---------------------------------------------------------------------------------------------
// Plans and algorithm selection
// ---------------------------------------------------------------------------------------------

#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
enum Kind {
    /// INT8 x INT8 -> INT32, rescaled by tusk's dequant kernel.
    Int8,
    /// FP8 with per-row / per-column (outer-vector) scales -> BF16.
    Fp8OuterVec,
    /// FP8 with unit scalar scales -> FP32, rescaled by tusk's dequant kernel.
    Fp8Scalar,
    /// BF16 x BF16 -> BF16, FP32 accumulation.
    Bf16,
}

/// A matmul descriptor and A/B/C layouts for one (kind, M_eff, N, K), with its algorithm.
/// cuBLAS sees the row-major problem `y[m, n] = x[m, k] . w[n, k]^T` as column-major
/// `y^T[n, m] = w[k, n]^T . x[k, m]`.
struct Plan {
    desc: Desc,
    a: Layout,
    b: Layout,
    c: Layout,
    algo: Option<Algo>,
}

impl Plan {
    fn new(
        kind: Kind,
        m_eff: usize,
        n: usize,
        k: usize,
        scale_dummy: u64,
        one: u64,
    ) -> Result<Self> {
        use lt::cublasComputeType_t::{CUBLAS_COMPUTE_32F, CUBLAS_COMPUTE_32I};
        use lt::cublasLtMatmulMatrixScale_t::{
            CUBLASLT_MATMUL_MATRIX_SCALE_OUTER_VEC_32F as OUTER_VEC,
            CUBLASLT_MATMUL_MATRIX_SCALE_SCALAR_32F as SCALAR,
        };
        use lt::cudaDataType::{CUDA_R_8F_E4M3, CUDA_R_8I, CUDA_R_16BF, CUDA_R_32F, CUDA_R_32I};
        let (m, n, k) = (m_eff as u64, n as u64, k as u64);
        let (compute, scale, ab, c) = match kind {
            Kind::Int8 => (CUBLAS_COMPUTE_32I, CUDA_R_32I, CUDA_R_8I, CUDA_R_32I),
            Kind::Fp8OuterVec => (CUBLAS_COMPUTE_32F, CUDA_R_32F, CUDA_R_8F_E4M3, CUDA_R_16BF),
            Kind::Fp8Scalar => (CUBLAS_COMPUTE_32F, CUDA_R_32F, CUDA_R_8F_E4M3, CUDA_R_32F),
            Kind::Bf16 => (CUBLAS_COMPUTE_32F, CUDA_R_32F, CUDA_R_16BF, CUDA_R_16BF),
        };
        let desc = Desc::new(compute, scale)?;
        desc.transpose_a()?;
        match kind {
            Kind::Fp8OuterVec => {
                desc.set(DescAttr::CUBLASLT_MATMUL_DESC_A_SCALE_MODE, OUTER_VEC)?;
                desc.set(DescAttr::CUBLASLT_MATMUL_DESC_B_SCALE_MODE, OUTER_VEC)?;
                // Placeholder (16-byte aligned) scale pointers for the heuristic; the real ones
                // are set on every call.
                desc.set(DescAttr::CUBLASLT_MATMUL_DESC_A_SCALE_POINTER, scale_dummy)?;
                desc.set(DescAttr::CUBLASLT_MATMUL_DESC_B_SCALE_POINTER, scale_dummy)?;
            }
            Kind::Fp8Scalar => {
                desc.set(DescAttr::CUBLASLT_MATMUL_DESC_A_SCALE_MODE, SCALAR)?;
                desc.set(DescAttr::CUBLASLT_MATMUL_DESC_B_SCALE_MODE, SCALAR)?;
                desc.set(DescAttr::CUBLASLT_MATMUL_DESC_A_SCALE_POINTER, one)?;
                desc.set(DescAttr::CUBLASLT_MATMUL_DESC_B_SCALE_POINTER, one)?;
            }
            Kind::Int8 | Kind::Bf16 => {}
        }
        Ok(Plan {
            desc,
            a: Layout::new(ab, k, n, k as i64)?,
            b: Layout::new(ab, k, m, k as i64)?,
            c: Layout::new(c, n, m, n as i64)?,
            algo: None,
        })
    }
}

/// One cuBLASLt algorithm per FP8/BF16 shape, shared by every M (see `Inner::shared_algo`).
#[derive(Clone, Copy)]
struct SharedAlgo {
    algo: Option<Algo>,
    fast_accum: bool,
}

/// Grows an optional scratch buffer to at least `len` elements (contents not preserved).
fn scratch<'a, T: gpu::Pod>(
    buf: &'a mut Option<DeviceBuf<T>>,
    len: usize,
    stream: &Stream,
) -> Result<&'a mut DeviceBuf<T>> {
    if buf.as_ref().is_none_or(|b| b.len() < len) {
        *buf = None;
        *buf = Some(gpu::alloc(stream, len)?);
    }
    Ok(buf.as_mut().unwrap())
}

/// Everything a GEMM call mutates: cached plans, shared algorithms and growable scratch.
#[derive(Default)]
struct Inner {
    plans: HashMap<(Kind, usize, usize, usize), Plan>,
    shared: HashMap<(Kind, usize, usize), SharedAlgo>,
    acc_i32: Option<DeviceBuf<i32>>,
    acc_f32: Option<DeviceBuf<f32>>,
    pad_x: Option<DeviceBuf<u8>>,
    pad_sx: Option<DeviceBuf<f32>>,
    pad_y: Option<DeviceBuf<bf16>>,
    blas_stream: Option<cudarc::driver::sys::CUstream>,
}

/// cuBLAS / cuBLASLt state (handles, plan cache, shared algorithms, scratch) for one device.
pub struct BlasContext {
    lt: LtHandle,
    blas: BlasHandle,
    pref: Pref,
    sm: i32,
    workspace: DeviceBuf<u8>,
    /// A device-resident 1.0f, the unit scale of the FP8 scalar path.
    one: DeviceBuf<f32>,
    inner: RefCell<Inner>,
    /// Benchmarks: route W8A8 GEMMs through cuBLASLt + rescale instead of the fused kernel.
    force_blas: Cell<bool>,
    pub fp8_outer_vec_supported: bool,
}

// SAFETY: the handles are used from one thread at a time; the context moves into the GPU worker
// thread. It is deliberately not Sync (`RefCell`/`Cell` inside).
unsafe impl Send for BlasContext {}

fn debug_enabled() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        std::env::var("TUSK_GEMM_DEBUG").is_ok_and(|v| !v.is_empty() && !v.starts_with('0'))
    })
}

fn log_algo(what: &str, kind: Kind, m_eff: usize, n: usize, k: usize, algo: &Algo, fast: bool) {
    if !debug_enabled() {
        return;
    }
    use lt::cublasLtMatmulAlgoConfigAttributes_t as A;
    let get = |a| algo_attr(algo, a).map_or(-1, |v| v as i64);
    eprintln!(
        "[tusk gemm] {what} kind={kind:?} M_eff={m_eff} N={n} K={k} algo_id={} tile={} splitk={} \
         reduction={} fast_accum={}",
        get(A::CUBLASLT_ALGO_CONFIG_ID),
        get(A::CUBLASLT_ALGO_CONFIG_TILE_ID),
        get(A::CUBLASLT_ALGO_CONFIG_SPLITK_NUM),
        get(A::CUBLASLT_ALGO_CONFIG_REDUCTION_SCHEME),
        fast as i32
    );
}

/// Rows per call on a cuBLASLt + rescale path: the 4-byte accumulator stays under
/// MAX_ACC_SCRATCH_BYTES.
fn acc_chunk_rows(n: usize) -> usize {
    ((MAX_ACC_SCRATCH_BYTES / (n * 4)) / 16 * 16).max(16)
}

fn cu_stream_lt(stream: &Stream) -> lt::cudaStream_t {
    stream.cu_stream() as lt::cudaStream_t
}

impl BlasContext {
    pub fn new(device_id: i32) -> Result<Self> {
        let cx = super::cuda::raw_context()?;
        if cx.ordinal() != device_id as usize {
            bail!(
                "cuBLAS context requested on device {device_id}, CUDA is on {}",
                cx.ordinal()
            );
        }
        let (major, minor) = cx.compute_capability()?;
        // The context's own allocations are made once and synchronized; GEMM calls then use them
        // on their own streams.
        let own = gpu::new_stream()?;
        let workspace = gpu::alloc::<u8>(&own, WORKSPACE_BYTES)?;
        let one = gpu::upload(&own, &[1.0f32])?;
        own.synchronize()?;
        let mut ctx = BlasContext {
            lt: LtHandle(lt_r::create_handle().context("cublasLtCreate")?),
            blas: BlasHandle(blas_r::create_handle().context("cublasCreate")?),
            pref: Pref::new()?,
            sm: major * 10 + minor,
            workspace,
            one,
            inner: RefCell::new(Inner::default()),
            force_blas: Cell::new(false),
            fp8_outer_vec_supported: false,
        };
        // Probe whether cuBLASLt supports OUTER_VEC_32F row-wise FP8 scaling on this GPU/driver.
        ctx.fp8_outer_vec_supported = ctx.sm >= 89
            && ctx.with_plan(Kind::Fp8OuterVec, 16, 4096, 4096, |p| p.algo.is_some())?;
        Ok(ctx)
    }

    /// Pre-allocates the capped cuBLASLt accumulator buffer needed by `quant` so no fallback GEMM
    /// allocates on the request path.
    pub fn preallocate_scratch(&self, quant: QuantMode, stream: &Stream) -> Result<()> {
        let mut inner = self.inner.borrow_mut();
        let elems = MAX_ACC_SCRATCH_BYTES / 4;
        match quant {
            QuantMode::Int8 => {
                scratch(&mut inner.acc_i32, elems, stream)?;
            }
            QuantMode::Fp8 => {
                scratch(&mut inner.acc_f32, elems, stream)?;
            }
            QuantMode::Bf16 => {}
        }
        Ok(())
    }

    /// Total device memory owned by this context (workspace, unit scale, pre-allocated scratch).
    pub fn vram_bytes(&self) -> usize {
        let inner = self.inner.borrow();
        self.workspace.num_bytes()
            + self.one.num_bytes()
            + inner.acc_i32.as_ref().map_or(0, |b| b.num_bytes())
            + inner.acc_f32.as_ref().map_or(0, |b| b.num_bytes())
            + inner.pad_x.as_ref().map_or(0, |b| b.num_bytes())
            + inner.pad_sx.as_ref().map_or(0, |b| b.num_bytes())
            + inner.pad_y.as_ref().map_or(0, |b| b.num_bytes())
    }

    /// Benchmarks: route W8A8 GEMMs through cuBLASLt + rescale instead of the fused kernel.
    pub fn set_force_blas(&self, force: bool) {
        self.force_blas.set(force);
    }

    /// Row-major BF16 GEMM `y[m, n] = x[m, k] . w[n, k]^T` (fp32 accumulation), with one shared
    /// cuBLASLt algorithm per (n, k) so results do not depend on `m`.
    pub fn gemm_bf16(
        &self,
        x: DeviceView<bf16>,
        w: DeviceView<bf16>,
        y: DeviceViewMut<bf16>,
        m: usize,
        n: usize,
        k: usize,
        stream: &Stream,
    ) -> Result<()> {
        check_len("BF16 GEMM x", x.len(), m * k)?;
        check_len("BF16 GEMM w", w.len(), n * k)?;
        check_len("BF16 GEMM y", y.len(), m * n)?;
        if m == 0 || n == 0 || k == 0 {
            return Ok(());
        }
        gpu::context()?;
        let (wa, xa, ya) = (dev_addr(&w), dev_addr(&x), dev_addr(&y));
        let ran = self.with_plan(Kind::Bf16, m, n, k, |plan| -> Result<bool> {
            let Some(algo) = plan.algo else {
                return Ok(false);
            };
            // SAFETY: the views were checked to hold x[m, k], w[n, k] and y[m, n].
            unsafe { self.matmul(plan, &algo, &1.0f32, wa, xa, ya, stream) }?;
            Ok(true)
        })??;
        if ran {
            return Ok(());
        }
        // No cuBLASLt algorithm for this shape: plain cuBLAS (correct, but not batch-invariant).
        // SAFETY: as above.
        unsafe {
            self.gemm_ex(
                blas::cudaDataType::CUDA_R_16BF,
                blas::cudaDataType::CUDA_R_16BF,
                blas::cublasComputeType_t::CUBLAS_COMPUTE_32F,
                &1.0f32,
                (m, n, k),
                wa,
                xa,
                ya,
                stream,
            )
        }
    }

    /// Row-major W8A8 GEMM `y[m, n] = bf16((xq[m, k] . wq[n, k]^T) * sx[m] * sw[n])` for INT8 or
    /// FP8 operands: tusk's fused kernel, else cuBLASLt. `x`, `sx` and `y` may hold `m_cap >= m`
    /// rows (zeroed padding cuBLASLt can use instead of copying).
    pub fn gemm_w8a8(
        &self,
        mode: QuantMode,
        (x, sx): (DeviceView<u8>, DeviceView<f32>),
        (w, sw): (DeviceView<u8>, DeviceView<f32>),
        mut y: DeviceViewMut<bf16>,
        m: usize,
        m_cap: usize,
        n: usize,
        k: usize,
        stream: &Stream,
    ) -> Result<()> {
        let m_cap = m_cap.max(m);
        check_len("W8A8 GEMM x", x.len(), m_cap * k)?;
        check_len("W8A8 GEMM sx", sx.len(), m_cap)?;
        check_len("W8A8 GEMM w", w.len(), n * k)?;
        check_len("W8A8 GEMM sw", sw.len(), n)?;
        check_len("W8A8 GEMM y", y.len(), m_cap * n)?;
        if m == 0 || n == 0 || k == 0 {
            return Ok(());
        }
        let fp8 = match mode {
            QuantMode::Int8 => false,
            QuantMode::Fp8 => true,
            QuantMode::Bf16 => bail!("W8A8 GEMM needs quantized operands"),
        };
        gpu::context()?;
        if self.try_fused(
            fp8,
            (x.slice(..), sx.slice(..)),
            (w.slice(..), sw.slice(..)),
            y.slice_mut(..),
            (m, n, k),
            stream,
        )? {
            return Ok(());
        }
        if fp8
            && self.fp8_outer_vec_supported
            && self.fp8_outer_vec(
                (x.slice(..), sx.slice(..)),
                (w.slice(..), sw.slice(..)),
                y.slice_mut(..),
                (m, m_cap, n, k),
                stream,
            )?
        {
            return Ok(());
        }
        // cuBLASLt into a 4-byte accumulator plus tusk's rescale kernel, in row chunks that keep
        // the accumulator under its cap.
        let rows = acc_chunk_rows(n);
        let mut m0 = 0;
        while m0 < m {
            let mc = (m - m0).min(rows);
            let xc = (x.slice(m0 * k..), sx.slice(m0..));
            let yc = y.slice_mut(m0 * n..);
            if fp8 {
                self.fp8_scalar_chunk(
                    xc,
                    (w.slice(..), sw.slice(..)),
                    yc,
                    (mc, m_cap - m0, n, k),
                    stream,
                )?;
            } else {
                self.int8_chunk(
                    xc,
                    (w.slice(..), sw.slice(..)),
                    yc,
                    (mc, m_cap - m0, n, k),
                    stream,
                )?;
            }
            m0 += rows;
        }
        Ok(())
    }

    // -----------------------------------------------------------------------------------------
    // Internals
    // -----------------------------------------------------------------------------------------

    /// tusk's own W8A8 GEMM, which fuses the rescale into its epilogue. `false` when cuBLASLt
    /// should run the call: shape not covered, INT8 where cuBLASLt measured faster, FP8 below
    /// sm_89, or forced (`set_force_blas`, `TUSK_GEMM_BACKEND=cublaslt`).
    fn try_fused(
        &self,
        fp8: bool,
        (x, sx): (DeviceView<u8>, DeviceView<f32>),
        (w, sw): (DeviceView<u8>, DeviceView<f32>),
        mut y: DeviceViewMut<bf16>,
        (m, n, k): (usize, usize, usize),
        stream: &Stream,
    ) -> Result<bool> {
        static FORCED: OnceLock<bool> = OnceLock::new();
        let forced = *FORCED
            .get_or_init(|| std::env::var("TUSK_GEMM_BACKEND").is_ok_and(|v| v == "cublaslt"));
        if forced || self.force_blas.get() || (fp8 && self.sm < 89) {
            return Ok(false);
        }
        gpu::gemm_w8a8::gemm_w8a8_fused(
            self.sm,
            fp8,
            (x.slice(..m * k), sx.slice(..m)),
            (w, sw),
            y.slice_mut(..m * n),
            (m, n, k),
            stream,
        )
    }

    /// Runs `f` on the cached plan for (kind, M_eff, N, K), building it (and choosing its
    /// algorithm) on first use.
    fn with_plan<R>(
        &self,
        kind: Kind,
        m_eff: usize,
        n: usize,
        k: usize,
        f: impl FnOnce(&mut Plan) -> R,
    ) -> Result<R> {
        let key = (kind, m_eff, n, k);
        if !self.inner.borrow().plans.contains_key(&key) {
            let mut plan = self.new_plan(kind, m_eff, n, k)?;
            plan.algo = match kind {
                // INT8 accumulates exactly in int32, so any algorithm gives identical results.
                Kind::Int8 => self.deterministic_heuristic(&plan),
                _ => self.shared_algo(kind, m_eff, n, k, &plan)?,
            };
            self.inner.borrow_mut().plans.insert(key, plan);
        }
        let mut inner = self.inner.borrow_mut();
        Ok(f(inner.plans.get_mut(&key).unwrap()))
    }

    fn new_plan(&self, kind: Kind, m_eff: usize, n: usize, k: usize) -> Result<Plan> {
        Plan::new(
            kind,
            m_eff,
            n,
            k,
            dev_addr(&self.workspace),
            dev_addr(&self.one),
        )
    }

    /// First heuristic candidate that does not use non-deterministic in-place (atomic) split-K.
    fn deterministic_heuristic(&self, plan: &Plan) -> Option<Algo> {
        const MAX_CANDS: usize = 8;
        // SAFETY: an all-zero heuristic result is a valid (if meaningless) value of this POD
        // struct; cuBLASLt overwrites the first `returned` entries.
        let mut cands: [lt::cublasLtMatmulHeuristicResult_t; MAX_CANDS] =
            unsafe { std::mem::zeroed() };
        let mut returned = 0;
        // SAFETY: the handle, descriptor, layouts and preference are live, and `cands` has room
        // for MAX_CANDS results.
        let st = unsafe {
            lt::cublasLtMatmulAlgoGetHeuristic(
                self.lt.0,
                plan.desc.0,
                plan.a.0,
                plan.b.0,
                plan.c.0,
                plan.c.0,
                self.pref.0,
                MAX_CANDS as i32,
                cands.as_mut_ptr(),
                &mut returned,
            )
        };
        if st != Status::CUBLAS_STATUS_SUCCESS {
            return None;
        }
        let inplace = Reduction::CUBLASLT_REDUCTION_SCHEME_INPLACE as u32;
        cands[..returned.max(0) as usize]
            .iter()
            .filter(|c| c.state == Status::CUBLAS_STATUS_SUCCESS)
            .find(|c| {
                algo_attr(
                    &c.algo,
                    lt::cublasLtMatmulAlgoConfigAttributes_t::CUBLASLT_ALGO_CONFIG_REDUCTION_SCHEME,
                ) != Some(inplace)
            })
            .map(|c| c.algo)
    }

    /// Picks the algorithm for an FP8 or BF16 plan. Batch invariance: one cuBLASLt algorithm per
    /// (kind, N, K), chosen at a fixed reference M and reused for every M. Per-M heuristics pick
    /// different kernels (tile shape, split-K) for different batch sizes, which changes each
    /// output element's summation order, so a token's result would depend on what else was
    /// batched with it.
    fn shared_algo(
        &self,
        kind: Kind,
        m_eff: usize,
        n: usize,
        k: usize,
        plan: &Plan,
    ) -> Result<Option<Algo>> {
        let skey = (kind, n, k);
        let cached = self.inner.borrow().shared.get(&skey).copied();
        let shared = match cached {
            Some(s) => s,
            None => {
                // The largest M a plan of this kind and N is ever built for, so every smaller M is
                // within what was validated. FP8 outer-vector and BF16 are not chunked.
                let m_ref = if kind == Kind::Fp8Scalar {
                    acc_chunk_rows(n)
                } else {
                    16384
                };
                let r = self.new_plan(kind, m_ref, n, k)?;
                let mut s = SharedAlgo {
                    algo: self.deterministic_heuristic(&r),
                    fast_accum: false,
                };
                // Some cuBLASLt/driver versions for sm_89/sm_120 FP8 only offer FAST_ACCUM=1.
                if s.algo.is_none()
                    && matches!(kind, Kind::Fp8OuterVec | Kind::Fp8Scalar)
                    && r.desc
                        .set(DescAttr::CUBLASLT_MATMUL_DESC_FAST_ACCUM, 1i8)
                        .is_ok()
                {
                    s.algo = self.deterministic_heuristic(&r);
                    s.fast_accum = s.algo.is_some();
                }
                if let Some(a) = &s.algo {
                    log_algo("shared", kind, m_ref, n, k, a, s.fast_accum);
                }
                self.inner.borrow_mut().shared.insert(skey, s);
                s
            }
        };
        let Some(algo) = shared.algo else {
            return Ok(None);
        };
        if shared.fast_accum {
            plan.desc
                .set(DescAttr::CUBLASLT_MATMUL_DESC_FAST_ACCUM, 1i8)?;
        }
        // SAFETY: an all-zero heuristic result is a valid value of this POD struct.
        let mut check: lt::cublasLtMatmulHeuristicResult_t = unsafe { std::mem::zeroed() };
        // SAFETY: handle, descriptor and layouts are live; `algo` and `check` are valid structs.
        let st = unsafe {
            lt::cublasLtMatmulAlgoCheck(
                self.lt.0,
                plan.desc.0,
                plan.a.0,
                plan.b.0,
                plan.c.0,
                plan.c.0,
                &algo,
                &mut check,
            )
        };
        if st == Status::CUBLAS_STATUS_SUCCESS && check.workspaceSize <= WORKSPACE_BYTES {
            return Ok(Some(algo));
        }
        // The shared algorithm cannot run this M: fall back to a per-M choice. Correct, but this
        // shape is no longer batch-invariant, so say so.
        eprintln!(
            "[tusk gemm] warning: shared algorithm ({kind:?}) rejected for M_eff={m_eff} N={n} \
             K={k} ({st:?}); using a per-M algorithm, results for this shape may vary with batch size"
        );
        let per_m = self.deterministic_heuristic(plan);
        if let Some(a) = &per_m {
            log_algo("per-M fallback", kind, m_eff, n, k, a, shared.fast_accum);
        }
        Ok(per_m)
    }

    /// `d = alpha * (a^T . b)` for a plan (beta = 0, D in place of C).
    ///
    /// # Safety
    /// `a`, `b` and `d` must be device addresses of matrices matching the plan's layouts, and
    /// `alpha` the plan's scale type.
    unsafe fn matmul<T>(
        &self,
        plan: &Plan,
        algo: &Algo,
        alpha: &T,
        a: u64,
        b: u64,
        d: u64,
        stream: &Stream,
    ) -> Result<(), lt_r::CublasError> {
        let beta = [0u8; 8]; // zero of any 4-byte scale type
        let ws = dev_addr(&self.workspace);
        // SAFETY: per the caller's contract; the workspace holds WORKSPACE_BYTES, the size the
        // preference promised the algorithm.
        unsafe {
            lt_r::matmul(
                self.lt.0,
                plan.desc.0,
                alpha as *const T as *const c_void,
                beta.as_ptr() as *const c_void,
                a as *const c_void,
                plan.a.0,
                b as *const c_void,
                plan.b.0,
                d as *const c_void,
                plan.c.0,
                d as *mut c_void,
                plan.c.0,
                algo,
                ws as *mut c_void,
                WORKSPACE_BYTES,
                cu_stream_lt(stream),
            )
        }
    }

    /// Plain cuBLAS `cublasGemmEx` (row-major y = x . w^T), the fallback when cuBLASLt offers no
    /// algorithm.
    ///
    /// # Safety
    /// `w`, `x` and `y` must be device addresses of `[n, k]`, `[m, k]` and `[m, n]` matrices of
    /// the given types, and `alpha` the compute type's scale type.
    unsafe fn gemm_ex<T>(
        &self,
        ab: blas::cudaDataType,
        c: blas::cudaDataType,
        compute: blas::cublasComputeType_t,
        alpha: &T,
        (m, n, k): (usize, usize, usize),
        w: u64,
        x: u64,
        y: u64,
        stream: &Stream,
    ) -> Result<()> {
        let cu = stream.cu_stream();
        {
            let mut inner = self.inner.borrow_mut();
            if inner.blas_stream != Some(cu) {
                // SAFETY: the handle is live and `cu` a valid stream.
                unsafe { blas_r::set_stream(self.blas.0, cu as blas::cudaStream_t) }?;
                inner.blas_stream = Some(cu);
            }
        }
        let beta = [0u8; 8];
        // SAFETY: per the caller's contract.
        unsafe {
            blas_r::gemm_ex(
                self.blas.0,
                blas::cublasOperation_t::CUBLAS_OP_T,
                blas::cublasOperation_t::CUBLAS_OP_N,
                n as i32,
                m as i32,
                k as i32,
                alpha as *const T as *const c_void,
                w as *const c_void,
                ab,
                k as i32,
                x as *const c_void,
                ab,
                k as i32,
                beta.as_ptr() as *const c_void,
                y as *mut c_void,
                c,
                n as i32,
                compute,
                blas::cublasGemmAlgo_t::CUBLAS_GEMM_DEFAULT_TENSOR_OP,
            )
        }
        .map_err(|e| anyhow!("cublasGemmEx: {e}"))
    }

    /// Device address of `x` with at least `m_eff` rows: as given when the caller already padded
    /// (`m_cap >= m_eff`) or no padding is needed, else copied into zero-padded scratch.
    fn padded_x(
        &self,
        inner: &mut Inner,
        x: DeviceView<u8>,
        (m, m_eff, m_cap, k): (usize, usize, usize, usize),
        stream: &Stream,
    ) -> Result<u64> {
        if m_eff == m || m_cap >= m_eff {
            return Ok(dev_addr(&x.slice(..m_eff * k)));
        }
        let pad = scratch(&mut inner.pad_x, m_eff * k, stream)?;
        gpu::copy(stream, x.slice(..m * k), pad.slice_mut(..m * k))?;
        gpu::zero(stream, pad.slice_mut(m * k..m_eff * k))?;
        Ok(dev_addr(pad))
    }

    fn int8_chunk(
        &self,
        (x, sx): (DeviceView<u8>, DeviceView<f32>),
        (w, sw): (DeviceView<u8>, DeviceView<f32>),
        mut y: DeviceViewMut<bf16>,
        (m, m_cap, n, k): (usize, usize, usize, usize),
        stream: &Stream,
    ) -> Result<()> {
        let m_eff = (m + 3) & !3;
        let algo = self.with_plan(Kind::Int8, m_eff, n, k, |p| p.algo)?;
        let (x_use, acc_addr) = {
            let mut inner = self.inner.borrow_mut();
            let inner = &mut *inner;
            let x_use = self.padded_x(inner, x, (m, m_eff, m_cap, k), stream)?;
            (
                x_use,
                dev_addr(scratch(&mut inner.acc_i32, m_eff * n, stream)?),
            )
        };
        let wa = dev_addr(&w);
        match algo {
            Some(algo) => self.with_plan(Kind::Int8, m_eff, n, k, |plan| {
                // SAFETY: x_use holds [m_eff, k] int8, w [n, k], acc [m_eff, n] int32.
                unsafe { self.matmul(plan, &algo, &1i32, wa, x_use, acc_addr, stream) }
            })??,
            // SAFETY: as above.
            None => unsafe {
                self.gemm_ex(
                    blas::cudaDataType::CUDA_R_8I,
                    blas::cudaDataType::CUDA_R_32I,
                    blas::cublasComputeType_t::CUBLAS_COMPUTE_32I,
                    &1i32,
                    (m_eff, n, k),
                    wa,
                    x_use,
                    acc_addr,
                    stream,
                )
            }?,
        }
        let inner = self.inner.borrow();
        let acc = inner.acc_i32.as_ref().unwrap().slice(..m * n);
        gpu::quant::dequant_i32_to_bf16(
            acc,
            sx.slice(..m),
            sw,
            y.slice_mut(..m * n),
            m,
            n,
            stream,
        )
    }

    fn fp8_scalar_chunk(
        &self,
        (x, sx): (DeviceView<u8>, DeviceView<f32>),
        (w, sw): (DeviceView<u8>, DeviceView<f32>),
        mut y: DeviceViewMut<bf16>,
        (m, m_cap, n, k): (usize, usize, usize, usize),
        stream: &Stream,
    ) -> Result<()> {
        let m_eff = (m + 15) & !15;
        let algo = self
            .with_plan(Kind::Fp8Scalar, m_eff, n, k, |p| p.algo)?
            .ok_or_else(|| {
                anyhow!("FP8 GEMM: no cuBLASLt algorithm for M_eff={m_eff} N={n} K={k}")
            })?;
        let (x_use, acc_addr) = {
            let mut inner = self.inner.borrow_mut();
            let inner = &mut *inner;
            let x_use = self.padded_x(inner, x, (m, m_eff, m_cap, k), stream)?;
            (
                x_use,
                dev_addr(scratch(&mut inner.acc_f32, m_eff * n, stream)?),
            )
        };
        let wa = dev_addr(&w);
        self.with_plan(Kind::Fp8Scalar, m_eff, n, k, |plan| {
            // SAFETY: x_use holds [m_eff, k] e4m3, w [n, k], acc [m_eff, n] f32.
            unsafe { self.matmul(plan, &algo, &1.0f32, wa, x_use, acc_addr, stream) }
        })??;
        let inner = self.inner.borrow();
        let acc = inner.acc_f32.as_ref().unwrap().slice(..m * n);
        // The scalar path consumes the original per-row scales directly.
        gpu::quant::dequant_f32_to_bf16(
            acc,
            sx.slice(..m),
            sw,
            y.slice_mut(..m * n),
            m,
            n,
            stream,
        )
    }

    /// The cuBLASLt outer-vector-scaled FP8 path. `false` when this shape should use the scalar
    /// path instead.
    fn fp8_outer_vec(
        &self,
        (x, sx): (DeviceView<u8>, DeviceView<f32>),
        (w, sw): (DeviceView<u8>, DeviceView<f32>),
        mut y: DeviceViewMut<bf16>,
        (m, m_cap, n, k): (usize, usize, usize, usize),
        stream: &Stream,
    ) -> Result<bool> {
        let m_eff = (m + 15) & !15;
        let Some(algo) = self.with_plan(Kind::Fp8OuterVec, m_eff, n, k, |p| p.algo)? else {
            return Ok(false);
        };
        // Without caller padding, run on zero-padded copies of x and sx into a padded y.
        let copyback = m_eff != m && m_cap < m_eff;
        let (x_use, sx_use, y_use) = {
            let mut inner = self.inner.borrow_mut();
            let inner = &mut *inner;
            if copyback {
                let x_use = self.padded_x(inner, x, (m, m_eff, m_cap, k), stream)?;
                let pad_sx = scratch(&mut inner.pad_sx, m_eff, stream)?;
                gpu::copy(stream, sx.slice(..m), pad_sx.slice_mut(..m))?;
                gpu::zero(stream, pad_sx.slice_mut(m..m_eff))?;
                let sx_use = dev_addr(pad_sx);
                let y_use = dev_addr(scratch(&mut inner.pad_y, m_eff * n, stream)?);
                (x_use, sx_use, y_use)
            } else {
                (dev_addr(&x), dev_addr(&sx), dev_addr(&y))
            }
        };
        let (wa, swa) = (dev_addr(&w), dev_addr(&sw));
        let st = self.with_plan(Kind::Fp8OuterVec, m_eff, n, k, |plan| -> Result<_> {
            plan.desc
                .set(DescAttr::CUBLASLT_MATMUL_DESC_A_SCALE_POINTER, swa)?;
            plan.desc
                .set(DescAttr::CUBLASLT_MATMUL_DESC_B_SCALE_POINTER, sx_use)?;
            // SAFETY: x_use / sx_use hold m_eff rows, w [n, k], sw [n], y_use [m_eff, n] bf16.
            let r = unsafe { self.matmul(plan, &algo, &1.0f32, wa, x_use, y_use, stream) };
            if let Err(lt_r::CublasError(
                Status::CUBLAS_STATUS_NOT_SUPPORTED | Status::CUBLAS_STATUS_ARCH_MISMATCH,
            )) = r
            {
                // Demote this shape to the scalar path from now on.
                plan.algo = None;
            }
            Ok(r)
        })??;
        match st {
            Ok(()) => {
                if copyback {
                    let inner = self.inner.borrow();
                    let py = inner.pad_y.as_ref().unwrap().slice(..m * n);
                    gpu::copy(stream, py, y.slice_mut(..m * n))?;
                }
                Ok(true)
            }
            Err(lt_r::CublasError(
                Status::CUBLAS_STATUS_NOT_SUPPORTED | Status::CUBLAS_STATUS_ARCH_MISMATCH,
            )) => Ok(false),
            Err(e) => Err(anyhow!("FP8 cuBLASLt GEMM (M={m} N={n} K={k}): {e}")),
        }
    }
}
