//! Loading and launching tusk's Rust GPU kernels (crates/tusk-kernels).
//!
//! build.rs compiles that crate to PTX with cuda-oxide and packs a cubin per target arch, plus
//! PTX for newer GPUs, into one fatbin. It is embedded here, loaded once as a module into the
//! process's context (cudarc), and kernels are looked up by their (unmangled) Rust names and
//! launched with `cuLaunchKernel` on tusk's own streams.

use cudarc::driver::{CudaModule, CudaStream, DriverError, result, sys};
use cudarc::nvrtc::Ptx;
use std::ffi::c_void;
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

/// A kernel in the embedded module.
#[derive(Clone, Copy)]
pub struct Kernel {
    f: sys::CUfunction,
    pub name: &'static str,
}
// SAFETY: a CUfunction is an immutable handle into a module that lives for the whole process.
unsafe impl Send for Kernel {}
unsafe impl Sync for Kernel {}

impl Kernel {
    pub fn lookup(name: &'static str) -> anyhow::Result<Self> {
        let f = module()?
            .load_function(name)
            .map_err(|e| anyhow::anyhow!("kernel {name} not found in the embedded module: {e}"))?;
        Ok(Kernel {
            f: f.cu_function(),
            name,
        })
    }

    /// Opts this kernel in to `bytes` of dynamic shared memory (beyond the 48 KiB default).
    pub fn set_max_dynamic_smem(self, bytes: usize) -> anyhow::Result<()> {
        super::context()?;
        // SAFETY: a live function handle and an attribute that takes an int.
        unsafe {
            result::function::set_function_attribute(
                self.f,
                sys::CUfunction_attribute::CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES,
                bytes as i32,
            )
        }
        .map_err(|e| anyhow::anyhow!("{}: dynamic shared memory opt-in: {e}", self.name))
    }

    /// Launches with `args` pointing at each kernel argument in order. This is cudarc's raw
    /// `cuLaunchKernel` rather than its launch builder, which would allocate per launch for
    /// argument and event bookkeeping tusk does not use.
    ///
    /// # Safety
    /// `args` must match the kernel's parameter list exactly (count, types, sizes), the launch
    /// shape must be what the kernel expects, and every pointer argument must be valid for the
    /// accesses the kernel makes.
    pub unsafe fn launch(
        self,
        grid: impl Into<Dim3>,
        block: impl Into<Dim3>,
        smem: usize,
        stream: &impl AsCuStream,
        args: &mut [*mut c_void],
    ) -> anyhow::Result<()> {
        super::context()?;
        let (g, b) = (grid.into(), block.into());
        // SAFETY: per this function's contract.
        unsafe {
            result::launch_kernel(
                self.f,
                (g.x, g.y, g.z),
                (b.x, b.y, b.z),
                smem as u32,
                stream.cu(),
                args,
            )
        }
        .map_err(|e: DriverError| anyhow::anyhow!("launching {}: {e}", self.name))
    }
}

/// Anything that names a CUDA stream.
pub trait AsCuStream {
    fn cu(&self) -> sys::CUstream;
}
impl AsCuStream for CudaStream {
    fn cu(&self) -> sys::CUstream {
        self.cu_stream()
    }
}
impl AsCuStream for Arc<CudaStream> {
    fn cu(&self) -> sys::CUstream {
        self.cu_stream()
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

/// The named kernel, looked up once per call site. Evaluates to `anyhow::Result<Kernel>`.
macro_rules! kernel {
    ($name:literal) => {{
        static K: std::sync::OnceLock<$crate::cuda::launch::Kernel> = std::sync::OnceLock::new();
        match K.get() {
            Some(k) => Ok(*k),
            None => $crate::cuda::launch::Kernel::lookup($name).map(|k| *K.get_or_init(|| k)),
        }
    }};
}
pub(crate) use kernel;

/// Launches a kernel: `launch!(kernel, grid, block, smem, stream; arg, ...)` with `kernel` an
/// `anyhow::Result<Kernel>` (usually `kernel!("name")`), evaluating to `anyhow::Result<()>`.
/// Each argument is copied into a temporary that lives until the launch returns and passed by
/// address, so its Rust type must be exactly the kernel parameter's type (`i32` for `int`,
/// `f32`, `u64` device addresses for pointers, e.g. `view.addr()`).
macro_rules! launch {
    ($k:expr, $grid:expr, $block:expr, $smem:expr, $stream:expr; $($arg:expr),* $(,)?) => {
        match $k {
            // SAFETY: the caller of `launch!` passes exactly the kernel's parameters.
            Ok(k) => unsafe {
                $crate::cuda::launch::Kernel::launch(
                    k,
                    $grid,
                    $block,
                    $smem as usize,
                    $stream,
                    &mut [$(&mut { $arg } as *mut _ as *mut std::ffi::c_void),*],
                )
            },
            Err(e) => Err(e),
        }
    };
}
pub(crate) use launch;
