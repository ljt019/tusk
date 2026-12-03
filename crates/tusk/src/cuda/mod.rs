#![allow(dead_code)]
#![allow(clippy::too_many_arguments, clippy::missing_safety_doc)]
//! tusk's CUDA host layer, built on cudarc (driver API, cuBLAS, cuBLASLt; all loaded at run time).
//!
//! The process uses one device: [`init_device`] retains its primary context, and every helper
//! here binds that context to the calling thread before touching the driver, so engine worker
//! threads and test threads can use it freely.
pub mod attention;
mod cublaslt;
pub mod gdn;
pub mod gemm_w8a8;
pub mod launch;
pub mod mlp;
pub mod norm;
pub mod quant;
pub mod rope;

pub use cublaslt::CublasContext;

use anyhow::{Result, anyhow, bail};
use cudarc::driver::{CudaContext, result, sys};
use std::marker::PhantomData;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, OnceLock};

static CONTEXT: OnceLock<Arc<CudaContext>> = OnceLock::new();
static SEALED_COUNT: AtomicUsize = AtomicUsize::new(0);

/// RAII guard that forbids any new `cuda::alloc` or `cuda::grow_pinned` while held.
/// `ElephantEngine` acquires one at the end of `load()` so the request path is mechanically
/// guaranteed to do zero runtime device allocations.
pub struct SealGuard;

impl SealGuard {
    pub fn seal() -> Self {
        SEALED_COUNT.fetch_add(1, Ordering::Release);
        Self
    }
}

impl Drop for SealGuard {
    fn drop(&mut self) {
        SEALED_COUNT.fetch_sub(1, Ordering::Release);
    }
}

fn check_unsealed(what: &str) -> Result<()> {
    if SEALED_COUNT.load(Ordering::Acquire) > 0 {
        bail!("{what}: CUDA allocation attempted after engine VRAM seal");
    }
    Ok(())
}

/// The process's CUDA context, bound to the calling thread.
pub fn context() -> Result<&'static Arc<CudaContext>> {
    let ctx = CONTEXT
        .get()
        .ok_or_else(|| anyhow!("CUDA used before init_device"))?;
    ctx.bind_to_thread()?;
    Ok(ctx)
}

#[derive(Debug, Clone)]
pub struct GpuInfo {
    pub device_id: i32,
    pub sm_major: i32,
    pub sm_minor: i32,
    pub sm_count: i32,
    pub free_bytes: usize,
    pub total_bytes: usize,
}

impl GpuInfo {
    pub fn sm_code(&self) -> i32 {
        self.sm_major * 10 + self.sm_minor
    }

    pub fn supports_native_fp8(&self) -> bool {
        self.sm_code() >= 89
    }
}

pub fn init_device(device_id: i32) -> Result<GpuInfo> {
    let ctx = match CONTEXT.get() {
        Some(ctx) => {
            if ctx.ordinal() != device_id as usize {
                bail!(
                    "CUDA already initialised on device {}, cannot switch to {device_id}",
                    ctx.ordinal()
                );
            }
            ctx
        }
        None => {
            let ctx = CudaContext::new(device_id as usize)?;
            // tusk orders all work on one stream per engine; cudarc's per-buffer events would
            // only add driver calls to every launch.
            // SAFETY: tusk orders every buffer's uses on one stream itself (or synchronizes).
            unsafe { ctx.disable_event_tracking() };
            let _ = CONTEXT.set(ctx);
            CONTEXT.get().unwrap()
        }
    };
    ctx.bind_to_thread()?;
    let (major, minor) = ctx.compute_capability()?;
    let sms = ctx.attribute(sys::CUdevice_attribute::CU_DEVICE_ATTRIBUTE_MULTIPROCESSOR_COUNT)?;
    let (free, total) = mem_info()?;
    Ok(GpuInfo {
        device_id,
        sm_major: major,
        sm_minor: minor,
        sm_count: sms,
        free_bytes: free,
        total_bytes: total,
    })
}

/// Free and total device memory. Unused memory cached by the stream-ordered pool is released
/// first, so "free" matches what plain cudaMalloc/cudaFree accounting would report.
/// Used during startup sizing only (not on the request hot path).
pub fn mem_info() -> Result<(usize, usize)> {
    let ctx = context()?;
    // SAFETY: the default pool of the bound context's device; trimming only releases unused memory.
    unsafe {
        let mut pool = std::ptr::null_mut();
        sys::cuDeviceGetDefaultMemPool(&mut pool, ctx.cu_device()).result()?;
        result::mem_pool::trim_to(pool, 0)?;
    }
    Ok(result::mem_get_info()?)
}

/// Free and total device memory without trimming the stream-ordered memory pool.
pub fn mem_info_raw() -> Result<(usize, usize)> {
    context()?;
    Ok(result::mem_get_info()?)
}

// ---------------------------------------------------------------------------------------------
// Device memory: cudarc `CudaSlice<T>` owns it; launchers take `CudaView<T>` / `CudaViewMut<T>`.
// ---------------------------------------------------------------------------------------------

pub use cudarc::driver::{
    CudaSlice, CudaStream, CudaView, CudaViewMut, DevicePtr, DeviceRepr, DeviceSlice,
    ValidAsZeroBits,
};
pub use half::bf16;

/// A stream on the process's context; device buffers keep a handle to the stream they were
/// allocated on (cudarc frees them in order on it).
pub type Stream = Arc<CudaStream>;

/// Creates a new stream on the process's CUDA context.
pub fn new_stream() -> Result<Stream> {
    Ok(context()?.new_stream()?)
}

/// Element types that may be allocated uninitialized and copied freely: every bit pattern is a
/// valid value (integers, floats, bf16).
pub trait Pod: DeviceRepr + ValidAsZeroBits + bytemuck::Pod + Default + 'static {}
impl<T: DeviceRepr + ValidAsZeroBits + bytemuck::Pod + Default + 'static> Pod for T {}

/// Allocates `len` zeroed elements on `stream`, from the device's stream-ordered pool: allocation
/// and the free on drop are ordered with the stream's work, so a buffer can be dropped while
/// kernels using it are still queued. [`mem_info`] trims the pool first, so free-memory queries
/// still count only what tusk holds.
pub fn alloc<T: Pod>(stream: &Stream, len: usize) -> Result<CudaSlice<T>> {
    check_unsealed("cuda::alloc")?;
    context()?;
    Ok(stream.alloc_zeros::<T>(len)?)
}

/// A pre-allocated GPU byte slab that hands out bounds- and alignment-checked typed views.
pub struct ByteSlab {
    buf: CudaSlice<u8>,
}

impl ByteSlab {
    pub fn alloc(stream: &Stream, bytes: usize) -> Result<Self> {
        Ok(Self {
            buf: alloc::<u8>(stream, bytes)?,
        })
    }

    pub fn len_bytes(&self) -> usize {
        self.buf.len()
    }

    /// Read-only typed view of `elems` elements of `T` starting at `byte_off`.
    pub fn view<T: Pod>(&self, byte_off: usize, elems: usize) -> Result<CudaView<'_, T>> {
        let size = size_of::<T>();
        let align = align_of::<T>();
        let byte_len = elems
            .checked_mul(size)
            .ok_or_else(|| anyhow!("ByteSlab::view size overflow"))?;
        let end = byte_off
            .checked_add(byte_len)
            .ok_or_else(|| anyhow!("ByteSlab::view offset overflow"))?;
        if !byte_off.is_multiple_of(align) || !byte_off.is_multiple_of(size) {
            bail!("ByteSlab::view offset {byte_off} is not {align}-byte aligned");
        }
        if end > self.buf.len() {
            bail!(
                "ByteSlab::view {byte_off}..{end} exceeds slab size {}",
                self.buf.len()
            );
        }
        let slice = self.buf.slice(byte_off..end);
        // SAFETY: `byte_off` is aligned for `T`, `end - byte_off == elems * size_of::<T>()`,
        // every bit pattern is valid (`T: Pod`), and `self.buf` stays borrowed for `'_`.
        unsafe { slice.transmute::<T>(elems) }
            .ok_or_else(|| anyhow!("ByteSlab::view transmute failed"))
    }

    /// Mutable typed view over the entire slab as elements of `T` (truncated to whole elements).
    pub fn as_mut<T: Pod>(&mut self) -> Result<CudaViewMut<'_, T>> {
        let elems = self.buf.len() / size_of::<T>();
        // SAFETY: CUDA allocations are at least 256-byte aligned, `elems * size_of::<T>() <= len`,
        // every bit pattern is valid (`T: Pod`), and `self.buf` is mutably borrowed for `'_`.
        unsafe { self.buf.transmute_mut::<T>(elems) }
            .ok_or_else(|| anyhow!("ByteSlab::as_mut transmute failed"))
    }
}

pub fn alloc_zeros<T: Pod>(stream: &Stream, len: usize) -> Result<CudaSlice<T>> {
    alloc(stream, len)
}

/// A device copy of `data`, complete when this returns.
pub fn upload<T: Pod>(stream: &Stream, data: &[T]) -> Result<CudaSlice<T>> {
    let mut buf = alloc(stream, data.len())?;
    if !data.is_empty() {
        stream.memcpy_htod(data, &mut buf)?;
        stream.synchronize()?;
    }
    Ok(buf)
}

/// Copies `data` into the start of `dst` (stream-ordered).
pub fn write<T: Pod>(stream: &Stream, data: &[T], mut dst: CudaViewMut<'_, T>) -> Result<()> {
    if data.len() > dst.len() {
        bail!(
            "host-to-device copy of {} elements into {}",
            data.len(),
            dst.len()
        );
    }
    if !data.is_empty() {
        stream.memcpy_htod(data, &mut dst)?;
    }
    Ok(())
}

/// Copies the start of `src` into `dst`, waiting for the stream so prior work is included.
pub fn read<T: Pod>(stream: &Stream, src: CudaView<'_, T>, dst: &mut [T]) -> Result<()> {
    if dst.len() > src.len() {
        bail!(
            "device-to-host copy of {} elements from {}",
            dst.len(),
            src.len()
        );
    }
    if !dst.is_empty() {
        stream.memcpy_dtoh(&src.slice(..dst.len()), dst)?;
        stream.synchronize()?;
    }
    Ok(())
}

/// The first `len` elements of `src` as a `Vec`.
pub fn download<T: Pod>(stream: &Stream, src: CudaView<'_, T>, len: usize) -> Result<Vec<T>> {
    let mut v = vec![T::default(); len];
    read(stream, src, &mut v)?;
    Ok(v)
}

/// Device-to-device copy of `src` into the start of `dst` (stream-ordered).
pub fn copy<T: Pod>(
    stream: &Stream,
    src: CudaView<'_, T>,
    mut dst: CudaViewMut<'_, T>,
) -> Result<()> {
    if src.len() > dst.len() {
        bail!("device copy of {} elements into {}", src.len(), dst.len());
    }
    if !src.is_empty() {
        stream.memcpy_dtod(&src, &mut dst)?;
    }
    Ok(())
}

/// Zeroes `dst` (stream-ordered).
pub fn zero<T: Pod>(stream: &Stream, mut dst: CudaViewMut<'_, T>) -> Result<()> {
    if !dst.is_empty() {
        stream.memset_zeros(&mut dst)?;
    }
    Ok(())
}

/// Makes `buf` hold at least `len` elements. Contents are not preserved. The old allocation is
/// released first, so growing never needs old + new memory at once; on failure `buf` is empty.
pub fn grow<T: Pod>(stream: &Stream, buf: &mut CudaSlice<T>, len: usize) -> Result<()> {
    if len <= buf.len() {
        return Ok(());
    }
    *buf = stream.null()?;
    *buf = alloc(stream, len)?;
    Ok(())
}

/// A raw device pointer passed to PTX kernel `.param .u64 .ptr` arguments (distinct from `i64`
/// scalar parameters so pointer and integer arguments cannot be swapped at compile time).
#[repr(transparent)]
#[derive(Clone, Copy, Debug)]
pub(crate) struct DevPtr(pub(crate) u64);

impl DevPtr {
    pub(crate) const NULL: Self = Self(0);
}

/// Raw device address of any view or slice (zero-overhead because event tracking is disabled).
pub(crate) fn dev_addr<T>(v: &impl DevicePtr<T>) -> u64 {
    v.device_ptr(v.stream()).0
}

/// Device pointer of any view or slice, for typed kernel launches.
pub(crate) fn dev_ptr<T>(v: &impl DevicePtr<T>) -> DevPtr {
    DevPtr(dev_addr(v))
}

/// `Some(view)` as a device pointer, `None` as null (kernels treat null as "absent").
pub(crate) fn opt_ptr<T>(v: &Option<impl DevicePtr<T>>) -> DevPtr {
    v.as_ref().map_or(DevPtr::NULL, dev_ptr)
}

/// Fails unless a view holds at least `need` elements.
pub(crate) fn check_len(what: &str, have: usize, need: usize) -> Result<()> {
    if have < need {
        bail!("{what}: device buffer has {have} elements, needs {need}");
    }
    Ok(())
}

// ---------------------------------------------------------------------------------------------
// Host-validated device index and pointer tables for ragged / gather / scatter kernels.
// ---------------------------------------------------------------------------------------------

/// Device row indices verified on the host to all lie in `0..row_limit`.
pub struct RowIndices<'a> {
    view: CudaView<'a, i32>,
    row_limit: usize,
}

impl<'a> RowIndices<'a> {
    /// Validates `indices` against `row_limit` and writes them into `dst` (stream-ordered).
    pub fn write_into(
        stream: &Stream,
        dst: &'a mut CudaSlice<i32>,
        indices: &[i32],
        row_limit: usize,
    ) -> Result<Self> {
        check_row_indices(indices, row_limit)?;
        write(stream, indices, dst.as_view_mut())?;
        Ok(Self {
            view: dst.slice(..indices.len()),
            row_limit,
        })
    }

    pub fn len(&self) -> usize {
        self.view.len()
    }

    pub fn row_limit(&self) -> usize {
        self.row_limit
    }

    pub(crate) fn ptr(&self) -> DevPtr {
        dev_ptr(&self.view)
    }
}

/// Owned [`RowIndices`] buffer for one-off uploads.
pub struct RowIndicesBuf {
    buf: CudaSlice<i32>,
    row_limit: usize,
}

impl RowIndicesBuf {
    pub fn upload(stream: &Stream, indices: &[i32], row_limit: usize) -> Result<Self> {
        check_row_indices(indices, row_limit)?;
        Ok(Self {
            buf: upload(stream, indices)?,
            row_limit,
        })
    }

    pub fn as_view(&self) -> RowIndices<'_> {
        RowIndices {
            view: self.buf.as_view(),
            row_limit: self.row_limit,
        }
    }
}

fn check_row_indices(indices: &[i32], row_limit: usize) -> Result<()> {
    for (i, &idx) in indices.iter().enumerate() {
        if idx < 0 || (idx as usize) >= row_limit {
            bail!("row index[{i}] = {idx} out of range 0..{row_limit}");
        }
    }
    Ok(())
}

/// Device `cu_seqlens` (`[num_seqs + 1]`) verified on the host to start at 0 and be non-decreasing.
pub struct SeqLens<'a> {
    view: CudaView<'a, i32>,
    num_seqs: usize,
    total_tokens: usize,
    max_seq_len: usize,
}

impl<'a> SeqLens<'a> {
    /// Validates `cu_seqlens` and writes them into `dst` (stream-ordered).
    pub fn write_into(
        stream: &Stream,
        dst: &'a mut CudaSlice<i32>,
        cu_seqlens: &[i32],
    ) -> Result<Self> {
        let (num_seqs, total_tokens, max_seq_len) = check_cu_seqlens(cu_seqlens)?;
        write(stream, cu_seqlens, dst.as_view_mut())?;
        Ok(Self {
            view: dst.slice(..cu_seqlens.len()),
            num_seqs,
            total_tokens,
            max_seq_len,
        })
    }

    pub fn num_seqs(&self) -> usize {
        self.num_seqs
    }

    pub fn total_tokens(&self) -> usize {
        self.total_tokens
    }

    pub fn max_seq_len(&self) -> usize {
        self.max_seq_len
    }

    pub(crate) fn ptr(&self) -> DevPtr {
        dev_ptr(&self.view)
    }
}

/// Owned [`SeqLens`] buffer for one-off uploads.
pub struct SeqLensBuf {
    buf: CudaSlice<i32>,
    num_seqs: usize,
    total_tokens: usize,
    max_seq_len: usize,
}

impl SeqLensBuf {
    pub fn upload(stream: &Stream, cu_seqlens: &[i32]) -> Result<Self> {
        let (num_seqs, total_tokens, max_seq_len) = check_cu_seqlens(cu_seqlens)?;
        Ok(Self {
            buf: upload(stream, cu_seqlens)?,
            num_seqs,
            total_tokens,
            max_seq_len,
        })
    }

    pub fn as_view(&self) -> SeqLens<'_> {
        SeqLens {
            view: self.buf.as_view(),
            num_seqs: self.num_seqs,
            total_tokens: self.total_tokens,
            max_seq_len: self.max_seq_len,
        }
    }
}

fn check_cu_seqlens(cu: &[i32]) -> Result<(usize, usize, usize)> {
    if cu.is_empty() || cu[0] != 0 {
        bail!("cu_seqlens must start with 0");
    }
    let mut max_len = 0usize;
    for w in cu.windows(2) {
        if w[1] < w[0] {
            bail!("cu_seqlens is not monotonic: {} -> {}", w[0], w[1]);
        }
        max_len = max_len.max((w[1] - w[0]) as usize);
    }
    Ok((cu.len() - 1, *cu.last().unwrap() as usize, max_len))
}

/// Device `token_to_branch` map verified to match a `cu_seqlens` layout.
pub struct TokToBranch<'a> {
    view: CudaView<'a, i32>,
    num_branches: usize,
}

impl<'a> TokToBranch<'a> {
    /// Validates `tok2br` against `cu_seqlens` and writes it into `dst` (stream-ordered).
    pub fn write_into(
        stream: &Stream,
        dst: &'a mut CudaSlice<i32>,
        cu_seqlens: &[i32],
        tok2br: &[i32],
    ) -> Result<Self> {
        let (num_branches, total_tokens, _) = check_cu_seqlens(cu_seqlens)?;
        if tok2br.len() != total_tokens {
            bail!(
                "token_to_branch len {} != cu_seqlens total {total_tokens}",
                tok2br.len()
            );
        }
        for b in 0..num_branches {
            let (s, e) = (cu_seqlens[b] as usize, cu_seqlens[b + 1] as usize);
            if tok2br[s..e].iter().any(|&v| v != b as i32) {
                bail!("token_to_branch disagrees with cu_seqlens at branch {b}");
            }
        }
        write(stream, tok2br, dst.as_view_mut())?;
        Ok(Self {
            view: dst.slice(..tok2br.len()),
            num_branches,
        })
    }

    pub fn len(&self) -> usize {
        self.view.len()
    }

    pub fn num_branches(&self) -> usize {
        self.num_branches
    }

    pub(crate) fn ptr(&self) -> DevPtr {
        dev_ptr(&self.view)
    }
}

/// Device `prefix_lens` (`[num_branches]`, all `>= 0`) paired with its host slice so
/// [`PtrPacker::push_scaled`] validates K/V cache buffers against the exact lengths uploaded.
pub struct PrefixLens<'a> {
    view: CudaView<'a, i32>,
    host: &'a [i32],
}

impl<'a> PrefixLens<'a> {
    pub fn write_into(
        stream: &Stream,
        dst: &'a mut CudaSlice<i32>,
        lens: &'a [i32],
    ) -> Result<Self> {
        for (i, &l) in lens.iter().enumerate() {
            if l < 0 {
                bail!("negative prefix length {l} at branch {i}");
            }
        }
        write(stream, lens, dst.as_view_mut())?;
        Ok(Self {
            view: dst.slice(..lens.len()),
            host: lens,
        })
    }

    pub fn len(&self) -> usize {
        self.host.len()
    }

    pub(crate) fn ptr(&self) -> DevPtr {
        dev_ptr(&self.view)
    }
}

/// A handle to one typed slice inside a [`PackedPtrs`] upload.
#[derive(Clone, Copy)]
pub struct PtrSlot<T> {
    offset: usize,
    count: usize,
    min_elems: usize,
    _t: PhantomData<T>,
}

/// Packs multiple per-branch device-address tables into one H2D transfer, binding the result's
/// lifetime `'buf` to the pointed-to device buffers so they cannot drop while in use.
pub struct PtrPacker<'buf> {
    addrs: Vec<u64>,
    _bufs: PhantomData<&'buf ()>,
}

impl<'buf> PtrPacker<'buf> {
    pub fn with_capacity(cap: usize) -> Self {
        Self {
            addrs: Vec::with_capacity(cap),
            _bufs: PhantomData,
        }
    }

    /// Appends one device address per view, checking that every view holds at least `min_elems`.
    pub fn push_fixed<T: 'buf>(
        &mut self,
        views: impl IntoIterator<Item = CudaView<'buf, T>>,
        min_elems: usize,
    ) -> Result<PtrSlot<T>> {
        let offset = self.addrs.len();
        for (i, v) in views.into_iter().enumerate() {
            if v.len() < min_elems {
                bail!(
                    "pointer table entry {i} has {} elements, needs {min_elems}",
                    v.len()
                );
            }
            self.addrs.push(dev_addr(&v));
        }
        Ok(PtrSlot {
            offset,
            count: self.addrs.len() - offset,
            min_elems,
            _t: PhantomData,
        })
    }

    /// Appends one device address per view, checking that view `i` holds at least
    /// `lens[i] * stride` elements (e.g. per-branch KV caches of varying `prefix_len`).
    pub fn push_scaled<T: 'buf>(
        &mut self,
        views: impl IntoIterator<Item = CudaView<'buf, T>>,
        lens: &PrefixLens<'_>,
        stride: usize,
    ) -> Result<PtrSlot<T>> {
        let counts = lens.host;
        let offset = self.addrs.len();
        let mut n = 0usize;
        for (i, v) in views.into_iter().enumerate() {
            let Some(&c) = counts.get(i) else {
                bail!(
                    "pointer table has more views than counts ({})",
                    counts.len()
                );
            };
            let need = (c as usize) * stride;
            if v.len() < need {
                bail!(
                    "pointer table entry {i} has {} elements, needs {need}",
                    v.len()
                );
            }
            self.addrs.push(dev_addr(&v));
            n += 1;
        }
        if n != counts.len() {
            bail!("pointer table has {n} views, expected {}", counts.len());
        }
        Ok(PtrSlot {
            offset,
            count: n,
            min_elems: stride,
            _t: PhantomData,
        })
    }

    /// Uploads all packed tables into `dst` in one transfer (stream-ordered).
    pub fn write_into<'tbl>(
        self,
        stream: &Stream,
        dst: &'tbl mut CudaSlice<u64>,
    ) -> Result<PackedPtrs<'buf, 'tbl>> {
        write(stream, &self.addrs, dst.as_view_mut())?;
        Ok(PackedPtrs {
            table: dst.slice(..self.addrs.len()),
            _bufs: PhantomData,
        })
    }
}

/// Device-resident packed pointer tables whose pointed-to buffers stay borrowed for `'buf`.
pub struct PackedPtrs<'buf, 'tbl> {
    table: CudaView<'tbl, u64>,
    _bufs: PhantomData<&'buf ()>,
}

impl<'buf, 'tbl> PackedPtrs<'buf, 'tbl> {
    pub fn get<T>(&self, slot: PtrSlot<T>) -> PtrTable<'buf, 'tbl, T> {
        PtrTable {
            view: self.table.slice(slot.offset..slot.offset + slot.count),
            min_elems: slot.min_elems,
            _bufs: PhantomData,
        }
    }
}

/// A device array of read-only pointers to `T` buffers, each validated to hold at least
/// `min_elems` elements (or `prefix_lens[i] * min_elems` for scaled KV tables), borrowing
/// the targets for `'buf`.
pub struct PtrTable<'buf, 'tbl, T> {
    view: CudaView<'tbl, u64>,
    min_elems: usize,
    _bufs: PhantomData<&'buf T>,
}

impl<T> PtrTable<'_, '_, T> {
    pub fn len(&self) -> usize {
        self.view.len()
    }

    pub fn min_elems(&self) -> usize {
        self.min_elems
    }

    pub(crate) fn ptr(&self) -> DevPtr {
        dev_ptr(&self.view)
    }
}

/// Page-locked host staging memory (e.g. the CPU-resident embed_tokens gather).
pub type Pinned<T = bf16> = cudarc::driver::PinnedHostSlice<T>;

/// Makes `buf` hold at least `len` page-locked elements (contents not preserved).
pub fn grow_pinned<T: Pod>(buf: &mut Option<Pinned<T>>, len: usize) -> Result<()> {
    if len == 0 || buf.as_ref().is_some_and(|b| b.len() >= len) {
        return Ok(());
    }
    check_unsealed("cuda::grow_pinned")?;
    *buf = None;
    // SAFETY: page-locked elements; every bit pattern is a valid `T` (`Pod`).
    *buf = Some(unsafe { context()?.alloc_pinned::<T>(len) }?);
    Ok(())
}

/// The device's name and the driver's CUDA version (e.g. 12090), for keying per-device tuning.
pub fn device_identity() -> Result<(String, i32)> {
    let ctx = context()?;
    let name = ctx.name()?;
    let mut version = 0;
    // SAFETY: writes one int.
    unsafe { sys::cuDriverGetVersion(&mut version).result()? };
    Ok((name, version))
}
