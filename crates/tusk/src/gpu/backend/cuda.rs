//! CUDA runtime & driver adapter (built on `cudarc`, dynamically loaded at run time).

use crate::gpu::GpuInfo;
use crate::gpu::launch::Dim3;
use anyhow::{Result, anyhow, bail};
use cudarc::driver::{
    CudaContext, CudaFunction, CudaModule, CudaSlice, CudaStream, CudaView, CudaViewMut,
    DevicePtr as CudarcDevicePtr, DeviceRepr, DriverError, PinnedHostSlice, ValidAsZeroBits,
    result, sys,
};
use cudarc::nvrtc::Ptx;
use parking_lot::Mutex;
use std::ffi::c_void;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, OnceLock};

pub type DeviceBuf<T> = CudaSlice<T>;
pub type DeviceView<'a, T> = CudaView<'a, T>;
pub type DeviceViewMut<'a, T> = CudaViewMut<'a, T>;
pub type Stream = Arc<CudaStream>;
pub type Pinned<T = half::bf16> = PinnedHostSlice<T>;

pub trait Pod: DeviceRepr + ValidAsZeroBits + bytemuck::Pod + Default + 'static {}
impl<T: DeviceRepr + ValidAsZeroBits + bytemuck::Pod + Default + 'static> Pod for T {}

pub(crate) trait RawDevicePtr<T> {
    fn raw_dev_addr(&self) -> u64;
}

impl<T, P: CudarcDevicePtr<T>> RawDevicePtr<T> for P {
    fn raw_dev_addr(&self) -> u64 {
        self.device_ptr(self.stream()).0
    }
}

static CONTEXT: OnceLock<Arc<CudaContext>> = OnceLock::new();
static FATBIN: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/tusk_kernels.fatbin"));

/// The process's CUDA context, bound to the calling thread.
pub(crate) fn raw_context() -> Result<&'static Arc<CudaContext>> {
    let ctx = CONTEXT
        .get()
        .ok_or_else(|| anyhow!("CUDA used before init_device"))?;
    ctx.bind_to_thread()?;
    Ok(ctx)
}

pub fn bind_context() -> Result<()> {
    let _ = raw_context()?;
    Ok(())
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
    let arch_code = major * 10 + minor;
    let sms = ctx.attribute(sys::CUdevice_attribute::CU_DEVICE_ATTRIBUTE_MULTIPROCESSOR_COUNT)?;
    let (free, total) = mem_info()?;
    Ok(GpuInfo {
        device_id,
        arch: format!("sm_{arch_code}"),
        arch_code,
        sm_count: sms,
        free_bytes: free,
        total_bytes: total,
    })
}

pub fn mem_info() -> Result<(usize, usize)> {
    let ctx = raw_context()?;
    // SAFETY: the default pool of the bound context's device; trimming only releases unused memory.
    unsafe {
        let mut pool = std::ptr::null_mut();
        sys::cuDeviceGetDefaultMemPool(&mut pool, ctx.cu_device()).result()?;
        result::mem_pool::trim_to(pool, 0)?;
    }
    Ok(result::mem_get_info()?)
}

pub fn mem_info_raw() -> Result<(usize, usize)> {
    bind_context()?;
    Ok(result::mem_get_info()?)
}

pub fn new_stream() -> Result<Stream> {
    Ok(raw_context()?.new_stream()?)
}

pub fn alloc_zeros<T: Pod>(stream: &Stream, len: usize) -> Result<DeviceBuf<T>> {
    bind_context()?;
    Ok(stream.alloc_zeros::<T>(len)?)
}

pub fn alloc_empty<T: Pod>(stream: &Stream) -> Result<DeviceBuf<T>> {
    Ok(stream.null()?)
}

pub fn memcpy_htod<T: Pod>(
    stream: &Stream,
    data: &[T],
    dst: &mut DeviceViewMut<'_, T>,
) -> Result<()> {
    stream.memcpy_htod(data, dst)?;
    Ok(())
}

pub fn memcpy_dtoh<T: Pod>(
    stream: &Stream,
    src: &DeviceView<'_, T>,
    dst: &mut [T],
) -> Result<()> {
    stream.memcpy_dtoh(&src.slice(..dst.len()), dst)?;
    Ok(())
}

pub fn memcpy_dtod<T: Pod>(
    stream: &Stream,
    src: &DeviceView<'_, T>,
    dst: &mut DeviceViewMut<'_, T>,
) -> Result<()> {
    stream.memcpy_dtod(src, dst)?;
    Ok(())
}

pub fn memset_zeros<T: Pod>(stream: &Stream, dst: &mut DeviceViewMut<'_, T>) -> Result<()> {
    stream.memset_zeros(dst)?;
    Ok(())
}

pub fn alloc_pinned<T: Pod>(len: usize) -> Result<Pinned<T>> {
    // SAFETY: page-locked elements; every bit pattern is a valid `T` (`Pod`).
    Ok(unsafe { raw_context()?.alloc_pinned::<T>(len) }?)
}

pub fn device_identity() -> Result<(String, i32)> {
    let ctx = raw_context()?;
    let name = ctx.name()?;
    let mut version = 0;
    // SAFETY: writes one int.
    unsafe { sys::cuDriverGetVersion(&mut version).result()? };
    Ok((name, version))
}

fn module() -> Result<&'static Arc<CudaModule>> {
    static MODULE: OnceLock<Arc<CudaModule>> = OnceLock::new();
    if let Some(m) = MODULE.get() {
        return Ok(m);
    }
    let m = raw_context()?.load_module(Ptx::from_binary(FATBIN.to_vec()))?;
    Ok(MODULE.get_or_init(|| m))
}

pub fn preload_module() -> Result<()> {
    let _ = module()?;
    Ok(())
}

/// A kernel in the embedded CUDA fatbin, with cached dynamic shared-memory opt-in.
pub(crate) struct Kernel {
    f: CudaFunction,
    name: &'static str,
    max_smem: AtomicUsize,
    smem_lock: Mutex<()>,
}

impl Kernel {
    fn lookup(name: &'static str) -> Result<Self> {
        let f = module()?
            .load_function(name)
            .map_err(|e| anyhow!("kernel {name} not found in the embedded module: {e}"))?;
        Ok(Kernel {
            f,
            name,
            max_smem: AtomicUsize::new(0),
            smem_lock: Mutex::new(()),
        })
    }

    pub(crate) fn cached(
        slot: &'static OnceLock<Kernel>,
        name: &'static str,
    ) -> Result<&'static Kernel> {
        if let Some(k) = slot.get() {
            return Ok(k);
        }
        let k = Kernel::lookup(name)?;
        Ok(slot.get_or_init(|| k))
    }

    fn ensure_dynamic_smem(&self, bytes: usize) -> Result<()> {
        if bytes == 0 || bytes <= self.max_smem.load(Ordering::Acquire) {
            return Ok(());
        }
        let _guard = self.smem_lock.lock();
        if bytes <= self.max_smem.load(Ordering::Relaxed) {
            return Ok(());
        }
        self.f
            .set_attribute(
                sys::CUfunction_attribute::CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES,
                bytes as i32,
            )
            .map_err(|e| anyhow!("{}: dynamic shared memory opt-in: {e}", self.name))?;
        self.max_smem.store(bytes, Ordering::Release);
        Ok(())
    }

    pub(crate) unsafe fn launch(
        &self,
        grid: impl Into<Dim3>,
        block: impl Into<Dim3>,
        smem: usize,
        stream: &Stream,
        args: &mut [*mut c_void],
    ) -> Result<()> {
        bind_context()?;
        self.ensure_dynamic_smem(smem)?;
        let (g, b) = (grid.into(), block.into());
        // SAFETY: per this function's contract.
        unsafe {
            result::launch_kernel(
                self.f.cu_function(),
                (g.x, g.y, g.z),
                (b.x, b.y, b.z),
                smem as u32,
                stream.cu_stream(),
                args,
            )
        }
        .map_err(|e: DriverError| anyhow!("launching {}: {e}", self.name))
    }
}
