//! Loading and launching tusk's Rust GPU kernels (crates/tusk-kernels).
//!
//! build.rs compiles that crate to PTX with cuda-oxide, packs a cubin per target arch (plus PTX
//! for newer GPUs) into one fatbin, and generates typed host launch wrappers in [`kernels`] from
//! the compiled PTX entry signatures.

use super::{DevPtr, Stream};
use cudarc::driver::{CudaFunction, CudaModule, DriverError, result, sys};
use cudarc::nvrtc::Ptx;
use parking_lot::Mutex;
use std::ffi::c_void;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, OnceLock};

static FATBIN: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/tusk_kernels.fatbin"));

fn module() -> anyhow::Result<&'static Arc<CudaModule>> {
    static MODULE: OnceLock<Arc<CudaModule>> = OnceLock::new();
    if let Some(m) = MODULE.get() {
        return Ok(m);
    }
    let m = super::context()?.load_module(Ptx::from_binary(FATBIN.to_vec()))?;
    Ok(MODULE.get_or_init(|| m))
}

/// Eagerly loads the embedded kernel fatbin into the current CUDA context (used at startup so
/// driver module memory lands before sizing the prefix slab).
pub fn preload_module() -> anyhow::Result<()> {
    let _ = module()?;
    Ok(())
}

/// A kernel in the embedded module, with cached dynamic shared-memory opt-in.
pub(crate) struct Kernel {
    f: CudaFunction,
    name: &'static str,
    max_smem: AtomicUsize,
    smem_lock: Mutex<()>,
}

impl Kernel {
    fn lookup(name: &'static str) -> anyhow::Result<Self> {
        let f = module()?
            .load_function(name)
            .map_err(|e| anyhow::anyhow!("kernel {name} not found in the embedded module: {e}"))?;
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
    ) -> anyhow::Result<&'static Kernel> {
        if let Some(k) = slot.get() {
            return Ok(k);
        }
        let k = Kernel::lookup(name)?;
        Ok(slot.get_or_init(|| k))
    }

    /// Opts this kernel in to at least `bytes` of dynamic shared memory (once per new high-water
    /// mark, never in the steady-state hot path).
    fn ensure_dynamic_smem(&self, bytes: usize) -> anyhow::Result<()> {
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
            .map_err(|e| anyhow::anyhow!("{}: dynamic shared memory opt-in: {e}", self.name))?;
        self.max_smem.store(bytes, Ordering::Release);
        Ok(())
    }

    /// Launches with `args` pointing at each kernel argument in order. This is cudarc's raw
    /// `cuLaunchKernel` rather than its launch builder, which would allocate per launch for
    /// argument and event bookkeeping tusk does not use.
    ///
    /// # Safety
    /// `args` must match the kernel's parameter list exactly (count, types, sizes), the launch
    /// shape must be what the kernel expects, and every pointer argument must be valid for the
    /// accesses the kernel makes.
    pub(crate) unsafe fn launch(
        &self,
        grid: impl Into<Dim3>,
        block: impl Into<Dim3>,
        smem: usize,
        stream: &Stream,
        args: &mut [*mut c_void],
    ) -> anyhow::Result<()> {
        super::context()?;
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
        .map_err(|e: DriverError| anyhow::anyhow!("launching {}: {e}", self.name))
    }
}

#[derive(Clone, Copy, Debug)]
pub struct Dim3 {
    pub x: u32,
    pub y: u32,
    pub z: u32,
}

impl From<u32> for Dim3 {
    fn from(x: u32) -> Self {
        Dim3 { x, y: 1, z: 1 }
    }
}
impl From<i32> for Dim3 {
    fn from(x: i32) -> Self {
        Dim3 {
            x: x as u32,
            y: 1,
            z: 1,
        }
    }
}
impl From<(u32, u32)> for Dim3 {
    fn from((x, y): (u32, u32)) -> Self {
        Dim3 { x, y, z: 1 }
    }
}
impl From<(i32, i32)> for Dim3 {
    fn from((x, y): (i32, i32)) -> Self {
        Dim3 {
            x: x as u32,
            y: y as u32,
            z: 1,
        }
    }
}
impl From<(u32, u32, u32)> for Dim3 {
    fn from((x, y, z): (u32, u32, u32)) -> Self {
        Dim3 { x, y, z }
    }
}
impl From<(i32, i32, i32)> for Dim3 {
    fn from((x, y, z): (i32, i32, i32)) -> Self {
        Dim3 {
            x: x as u32,
            y: y as u32,
            z: z as u32,
        }
    }
}

/// Typed host launchers generated by `build.rs` from the compiled PTX entry points.
#[allow(dead_code, clippy::too_many_arguments)]
pub(crate) mod kernels {
    use super::{DevPtr, Dim3, Kernel, Stream};
    use std::ffi::c_void;
    use std::sync::OnceLock;

    include!(concat!(env!("OUT_DIR"), "/kernels.rs"));
}
