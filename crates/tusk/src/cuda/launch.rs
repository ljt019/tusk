//! Loading and launching tusk's Rust GPU kernels (crates/tusk-kernels).
//!
//! build.rs compiles that crate to PTX with cuda-oxide and packs a cubin per target arch, plus
//! PTX for newer GPUs, into one fatbin. It is embedded here and loaded once with the runtime's
//! context-independent library API; kernels are looked up by their (unmangled) Rust names and
//! launched with `cudaLaunchKernel` on tusk's own streams.

use super::ffi::{self, CudaError, CudaStream};
use std::ffi::{CString, c_void};
use std::sync::OnceLock;

#[repr(C, align(64))]
struct Aligned<T: ?Sized>(T);

static FATBIN: &Aligned<[u8]> = &Aligned(*include_bytes!(concat!(
    env!("OUT_DIR"),
    "/tusk_kernels.fatbin"
)));

#[derive(Clone, Copy)]
struct Library(ffi::CudaLibrary);
// SAFETY: a cudaLibrary_t is an opaque, context-independent handle usable from any thread.
unsafe impl Send for Library {}
unsafe impl Sync for Library {}

fn library() -> Result<Library, CudaError> {
    static LIB: OnceLock<Result<Library, CudaError>> = OnceLock::new();
    *LIB.get_or_init(|| {
        let mut lib = std::ptr::null_mut();
        let err = unsafe {
            ffi::cudaLibraryLoadData(
                &mut lib,
                FATBIN.0.as_ptr() as *const c_void,
                std::ptr::null_mut(),
                std::ptr::null_mut(),
                0,
                std::ptr::null_mut(),
                std::ptr::null_mut(),
                0,
            )
        };
        if err == ffi::CUDA_SUCCESS {
            Ok(Library(lib))
        } else {
            Err(err)
        }
    })
}

/// A kernel in the embedded library.
#[derive(Clone, Copy)]
pub struct Kernel(ffi::CudaKernel);
// SAFETY: as for `Library`; kernel handles are context-independent.
unsafe impl Send for Kernel {}
unsafe impl Sync for Kernel {}

impl Kernel {
    pub fn lookup(name: &str) -> Result<Self, CudaError> {
        let lib = library()?;
        let cname = CString::new(name).expect("kernel name");
        let mut k = std::ptr::null_mut();
        let err = unsafe { ffi::cudaLibraryGetKernel(&mut k, lib.0, cname.as_ptr()) };
        if err == ffi::CUDA_SUCCESS {
            Ok(Kernel(k))
        } else {
            Err(err)
        }
    }

    /// Opts this kernel in to `bytes` of dynamic shared memory (beyond the 48 KiB default).
    pub fn set_max_dynamic_smem(self, bytes: usize) -> CudaError {
        unsafe {
            ffi::cudaFuncSetAttribute(
                self.0 as *const c_void,
                ffi::CUDA_FUNC_ATTR_MAX_DYNAMIC_SHARED_MEMORY_SIZE,
                bytes as i32,
            )
        }
    }

    /// Launches with `args` pointing at each kernel argument in order.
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
        stream: CudaStream,
        args: &[*mut c_void],
    ) -> CudaError {
        unsafe {
            ffi::cudaLaunchKernel(
                self.0 as *const c_void,
                grid.into(),
                block.into(),
                args.as_ptr() as *mut *mut c_void,
                smem,
                stream,
            )
        }
    }
}

pub use ffi::Dim3;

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

/// The named kernel, looked up once per call site. Evaluates to `Result<Kernel, CudaError>`.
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

/// Launches a kernel: `launch!(kernel, grid, block, smem, stream; arg, ...)`, returning the
/// `CudaError` (or the lookup error). Each argument is copied into a temporary that lives until
/// the launch returns and passed by address, so its Rust type must be exactly the kernel
/// parameter's type (`i32` for `int`, `f32`, a pointer type for pointers).
macro_rules! launch {
    ($k:expr, $grid:expr, $block:expr, $smem:expr, $stream:expr; $($arg:expr),* $(,)?) => {
        match $k {
            Ok(k) => unsafe {
                $crate::cuda::launch::Kernel::launch(
                    k,
                    $grid,
                    $block,
                    $smem as usize,
                    $stream,
                    &[$(&mut { $arg } as *mut _ as *mut std::ffi::c_void),*],
                )
            },
            Err(e) => e,
        }
    };
}
pub(crate) use launch;
