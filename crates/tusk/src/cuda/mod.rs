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
use std::sync::{Arc, OnceLock};

static CONTEXT: OnceLock<Arc<CudaContext>> = OnceLock::new();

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

// ---------------------------------------------------------------------------------------------
// Device memory: cudarc `CudaSlice<T>` owns it; launchers take typed views (`Dev` / `DevMut`).
// ---------------------------------------------------------------------------------------------

pub use cudarc::driver::{
    CudaSlice, CudaStream, CudaView, CudaViewMut, DevicePtr, DeviceRepr, DeviceSlice,
    ValidAsZeroBits,
};
pub use half::bf16;

/// A stream on the process's context; device buffers keep a handle to the stream they were
/// allocated on (cudarc frees them in order on it).
pub type Stream = Arc<CudaStream>;

/// A blocking stream (`cuStreamCreate` default flags, like `cudaStreamCreate`): it synchronizes
/// with the legacy default stream, so synchronous copies wait for its work. cudarc only creates
/// non-blocking streams, so it is created here and wrapped; the handle is never destroyed,
/// since buffers can hold it until process exit (streams are few).
pub fn new_stream() -> Result<Stream> {
    let ctx = context()?;
    let cu = result::stream::create(result::stream::StreamKind::Default)?;
    // SAFETY: `cu` was just created on this context and is never destroyed (see above).
    Ok(unsafe { ctx.wrap_borrowed_stream(cu) })
}

/// Element types that may be allocated uninitialized and copied freely: every bit pattern is a
/// valid value (integers, floats, bf16).
pub trait Pod: DeviceRepr + ValidAsZeroBits + Copy + Default + 'static {}
impl<T: DeviceRepr + ValidAsZeroBits + Copy + Default + 'static> Pod for T {}

/// Allocates `len` elements on `stream` with unspecified contents, from the device's
/// stream-ordered pool: allocation and the free on drop are ordered with the stream's work, so a
/// buffer can be dropped while kernels using it are still queued. [`mem_info`] trims the pool
/// first, so free-memory queries still count only what tusk holds.
pub fn alloc<T: Pod>(stream: &Stream, len: usize) -> Result<CudaSlice<T>> {
    context()?;
    // SAFETY: every bit pattern is a valid `T` (`Pod`), so unspecified contents are fine.
    Ok(unsafe { stream.alloc::<T>(len) }?)
}

pub fn alloc_zeros<T: Pod>(stream: &Stream, len: usize) -> Result<CudaSlice<T>> {
    let mut buf = alloc(stream, len)?;
    if len > 0 {
        stream.memset_zeros(&mut buf)?;
    }
    Ok(buf)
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

/// A device copy of raw bytes reinterpreted as `T` (e.g. a bf16 tensor straight from a
/// safetensors mmap), complete when this returns.
pub fn upload_bytes<T: Pod>(stream: &Stream, bytes: &[u8]) -> Result<CudaSlice<T>> {
    let size = std::mem::size_of::<T>();
    if !bytes.len().is_multiple_of(size) {
        bail!(
            "{} bytes is not a whole number of {size}-byte elements",
            bytes.len()
        );
    }
    let mut buf = alloc::<T>(stream, bytes.len() / size)?;
    write_bytes(stream, bytes, &mut buf.dev_mut(), 0)?;
    stream.synchronize()?;
    Ok(buf)
}

/// Copies raw bytes into `dst` starting `byte_off` bytes in (stream-ordered).
pub fn write_bytes<T: Pod>(
    stream: &Stream,
    bytes: &[u8],
    dst: &mut DevMut<'_, T>,
    byte_off: usize,
) -> Result<()> {
    if byte_off + bytes.len() > dst.len * std::mem::size_of::<T>() {
        bail!(
            "host-to-device copy of {} bytes at {byte_off} overruns the buffer",
            bytes.len()
        );
    }
    if !bytes.is_empty() {
        context()?;
        // SAFETY: the range was checked against `dst`; for pageable `bytes` the driver stages the
        // copy before returning, so the host slice need not outlive the call.
        unsafe {
            result::memcpy_htod_async(dst.addr + byte_off as u64, bytes, stream.cu_stream())?
        };
    }
    Ok(())
}

/// Copies `data` into the start of `dst` (stream-ordered).
pub fn write<T: Pod>(stream: &Stream, data: &[T], dst: &mut DevMut<'_, T>) -> Result<()> {
    if data.len() > dst.len {
        bail!(
            "host-to-device copy of {} elements into {}",
            data.len(),
            dst.len
        );
    }
    if !data.is_empty() {
        context()?;
        // SAFETY: as in `write_bytes`.
        unsafe { result::memcpy_htod_async(dst.addr, data, stream.cu_stream())? };
    }
    Ok(())
}

/// Copies the start of `src` into `dst`, waiting for the stream first so prior work is included.
pub fn read<T: Pod>(stream: &Stream, src: Dev<'_, T>, dst: &mut [T]) -> Result<()> {
    if dst.len() > src.len {
        bail!(
            "device-to-host copy of {} elements from {}",
            dst.len(),
            src.len
        );
    }
    if !dst.is_empty() {
        context()?;
        stream.synchronize()?;
        // SAFETY: `src` holds at least `dst.len()` elements (checked); the copy is synchronous.
        unsafe { result::memcpy_dtoh_sync(dst, src.addr)? };
    }
    Ok(())
}

/// The first `len` elements of `src` as a `Vec`.
pub fn download<T: Pod>(stream: &Stream, src: Dev<'_, T>, len: usize) -> Result<Vec<T>> {
    let mut v = vec![T::default(); len];
    read(stream, src, &mut v)?;
    Ok(v)
}

/// Device-to-device copy of `src` into the start of `dst` (stream-ordered).
pub fn copy<T: Pod>(stream: &Stream, src: Dev<'_, T>, dst: &mut DevMut<'_, T>) -> Result<()> {
    if src.len > dst.len {
        bail!("device copy of {} elements into {}", src.len, dst.len);
    }
    if src.len > 0 {
        context()?;
        // SAFETY: both views were checked to hold `src.len` elements.
        unsafe {
            result::memcpy_dtod_async(
                dst.addr,
                src.addr,
                src.len * std::mem::size_of::<T>(),
                stream.cu_stream(),
            )?
        };
    }
    Ok(())
}

/// Zeroes `dst` (stream-ordered).
pub fn zero<T: Pod>(stream: &Stream, dst: &mut DevMut<'_, T>) -> Result<()> {
    if dst.len > 0 {
        context()?;
        // SAFETY: the view's own extent.
        unsafe {
            result::memset_d8_async(
                dst.addr,
                0,
                dst.len * std::mem::size_of::<T>(),
                stream.cu_stream(),
            )?
        };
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

/// A read-only typed view of device memory: `len` elements of `T` at a device address, valid
/// for `'a`. Created from cudarc slices and views (borrow-checked) or, for regions of a shared
/// scratch arena, with the `unsafe` [`Dev::from_raw`].
#[derive(Clone, Copy)]
pub struct Dev<'a, T> {
    addr: sys::CUdeviceptr,
    len: usize,
    _p: std::marker::PhantomData<&'a T>,
}

/// A writable typed view of device memory (see [`Dev`]).
pub struct DevMut<'a, T> {
    addr: sys::CUdeviceptr,
    len: usize,
    _p: std::marker::PhantomData<&'a mut T>,
}

impl<'a, T> Dev<'a, T> {
    /// # Safety
    /// `addr` must point to `len` initialized elements that stay allocated, and are not written
    /// through another view while kernels using this one may run, for `'a`.
    pub unsafe fn from_raw(addr: sys::CUdeviceptr, len: usize) -> Self {
        Self {
            addr,
            len,
            _p: std::marker::PhantomData,
        }
    }
    pub fn len(&self) -> usize {
        self.len
    }
    pub fn is_empty(&self) -> bool {
        self.len == 0
    }
    pub fn addr(&self) -> sys::CUdeviceptr {
        self.addr
    }
    /// Elements `[start, start + len)`.
    pub fn sub(self, start: usize, len: usize) -> Self {
        assert!(
            start + len <= self.len,
            "device view [{start}, {}) of {}",
            start + len,
            self.len
        );
        Self {
            addr: self.addr + (start * std::mem::size_of::<T>()) as u64,
            len,
            _p: std::marker::PhantomData,
        }
    }
    /// Elements from `start` to the end.
    pub fn from(self, start: usize) -> Self {
        let len = self.len - start;
        self.sub(start, len)
    }
}

impl<'a, T> DevMut<'a, T> {
    /// # Safety
    /// `addr` must point to `len` elements that stay allocated, and are not accessed through any
    /// other view while kernels using this one may run, for `'a`.
    pub unsafe fn from_raw(addr: sys::CUdeviceptr, len: usize) -> Self {
        Self {
            addr,
            len,
            _p: std::marker::PhantomData,
        }
    }
    pub fn len(&self) -> usize {
        self.len
    }
    pub fn is_empty(&self) -> bool {
        self.len == 0
    }
    pub fn addr(&self) -> sys::CUdeviceptr {
        self.addr
    }
    /// Reborrows as a shorter-lived writable view.
    pub fn reborrow(&mut self) -> DevMut<'_, T> {
        DevMut {
            addr: self.addr,
            len: self.len,
            _p: std::marker::PhantomData,
        }
    }
    pub fn as_dev(&self) -> Dev<'_, T> {
        Dev {
            addr: self.addr,
            len: self.len,
            _p: std::marker::PhantomData,
        }
    }
    /// Elements `[start, start + len)`.
    pub fn sub(self, start: usize, len: usize) -> Self {
        assert!(
            start + len <= self.len,
            "device view [{start}, {}) of {}",
            start + len,
            self.len
        );
        Self {
            addr: self.addr + (start * std::mem::size_of::<T>()) as u64,
            len,
            _p: std::marker::PhantomData,
        }
    }
    /// Elements from `start` to the end.
    pub fn from(self, start: usize) -> Self {
        let len = self.len - start;
        self.sub(start, len)
    }
}

/// Typed views of cudarc device memory.
pub trait AsDev<T> {
    fn dev(&self) -> Dev<'_, T>;
}
pub trait AsDevMut<T>: AsDev<T> {
    fn dev_mut(&mut self) -> DevMut<'_, T>;
}

impl<T> AsDev<T> for CudaSlice<T> {
    fn dev(&self) -> Dev<'_, T> {
        let (addr, _) = self.device_ptr(self.stream());
        Dev {
            addr,
            len: self.len(),
            _p: std::marker::PhantomData,
        }
    }
}
impl<T> AsDevMut<T> for CudaSlice<T> {
    fn dev_mut(&mut self) -> DevMut<'_, T> {
        // tusk disables cudarc's event tracking (see `init_device`), so the read accessor yields
        // the same address without per-call stream bookkeeping; `&mut self` keeps it exclusive.
        let (addr, _) = self.device_ptr(self.stream());
        DevMut {
            addr,
            len: self.len(),
            _p: std::marker::PhantomData,
        }
    }
}
impl<T> AsDev<T> for CudaView<'_, T> {
    fn dev(&self) -> Dev<'_, T> {
        let (addr, _) = self.device_ptr(self.stream());
        Dev {
            addr,
            len: self.len(),
            _p: std::marker::PhantomData,
        }
    }
}
impl<T> AsDev<T> for CudaViewMut<'_, T> {
    fn dev(&self) -> Dev<'_, T> {
        let (addr, _) = self.device_ptr(self.stream());
        Dev {
            addr,
            len: self.len(),
            _p: std::marker::PhantomData,
        }
    }
}
impl<T> AsDevMut<T> for CudaViewMut<'_, T> {
    fn dev_mut(&mut self) -> DevMut<'_, T> {
        // tusk disables cudarc's event tracking (see `init_device`), so the read accessor yields
        // the same address without per-call stream bookkeeping; `&mut self` keeps it exclusive.
        let (addr, _) = self.device_ptr(self.stream());
        DevMut {
            addr,
            len: self.len(),
            _p: std::marker::PhantomData,
        }
    }
}

/// Typed views of a byte arena whose regions are used as different types at different times
/// (the engine's per-phase scratch). The caller picks non-overlapping regions per phase.
pub trait Arena {
    /// # Safety
    /// `[byte_off, byte_off + len * size_of::<T>())` must lie inside the arena, be aligned for
    /// `T`, and hold initialized data that nothing writes while kernels read this view.
    unsafe fn region<T>(&self, byte_off: usize, len: usize) -> Dev<'_, T>;
    /// # Safety
    /// As for [`Arena::region`], and nothing else may access the region while this view is
    /// in use.
    unsafe fn region_mut<T>(&self, byte_off: usize, len: usize) -> DevMut<'_, T>;
}

impl Arena for CudaSlice<u8> {
    unsafe fn region<T>(&self, byte_off: usize, len: usize) -> Dev<'_, T> {
        assert!(
            byte_off + len * std::mem::size_of::<T>() <= self.len(),
            "arena region out of range"
        );
        let base = self.dev().addr;
        Dev {
            addr: base + byte_off as u64,
            len,
            _p: std::marker::PhantomData,
        }
    }
    unsafe fn region_mut<T>(&self, byte_off: usize, len: usize) -> DevMut<'_, T> {
        assert!(
            byte_off + len * std::mem::size_of::<T>() <= self.len(),
            "arena region out of range"
        );
        let base = self.dev().addr;
        DevMut {
            addr: base + byte_off as u64,
            len,
            _p: std::marker::PhantomData,
        }
    }
}

/// `Some(view)` as a device address, `None` as null (kernels treat null as "absent").
pub(crate) fn opt_addr<T>(v: &Option<Dev<'_, T>>) -> u64 {
    v.as_ref().map_or(0, |v| v.addr)
}
pub(crate) fn opt_addr_mut<T>(v: &Option<DevMut<'_, T>>) -> u64 {
    v.as_ref().map_or(0, |v| v.addr)
}

/// Fails unless a view holds at least `need` elements.
pub(crate) fn check_len(what: &str, have: usize, need: usize) -> Result<()> {
    if have < need {
        bail!("{what}: device buffer has {have} elements, needs {need}");
    }
    Ok(())
}

/// Page-locked host staging memory (e.g. the CPU-resident embed_tokens gather).
pub type Pinned = cudarc::driver::PinnedHostSlice<u8>;

/// Makes `buf` hold at least `bytes` page-locked bytes (contents not preserved).
pub fn grow_pinned(buf: &mut Option<Pinned>, bytes: usize) -> Result<()> {
    if bytes == 0 || buf.as_ref().is_some_and(|b| b.len() >= bytes) {
        return Ok(());
    }
    *buf = None;
    // SAFETY: page-locked bytes; every bit pattern is a valid u8.
    *buf = Some(unsafe { context()?.alloc_pinned::<u8>(bytes) }?);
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
