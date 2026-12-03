#![allow(dead_code)]
#![allow(clippy::too_many_arguments, clippy::missing_safety_doc)]
mod attention;
mod cublaslt;
pub mod ffi;
mod gdn;
mod gemm_w8a8;
pub mod launch;
mod mlp;
mod norm;
mod quant;
mod rope;

use anyhow::{Result, bail};
use std::ffi::{CStr, c_void};
use std::ptr;

#[inline]
pub fn cuda_check(err: ffi::CudaError, ctx: &str) -> Result<()> {
    if err == ffi::CUDA_SUCCESS {
        return Ok(());
    }
    // Reset the runtime's last-error slot. Kernel wrappers report `cudaGetLastError()`, so a
    // handled failure (e.g. an out-of-memory cudaMalloc) would otherwise resurface as a bogus
    // error from the next, unrelated kernel launch. Sticky errors cannot be cleared this way.
    unsafe {
        ffi::cudaGetLastError();
    }
    let msg = unsafe {
        let p = ffi::cudaGetErrorString(err);
        if p.is_null() {
            "unknown CUDA error".to_string()
        } else {
            CStr::from_ptr(p).to_string_lossy().into_owned()
        }
    };
    bail!("CUDA error in {ctx} (code {err}): {msg}")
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
    unsafe {
        cuda_check(ffi::cudaSetDevice(device_id), "cudaSetDevice")?;
        let mut major = 0;
        let mut minor = 0;
        let mut sms = 0;
        cuda_check(
            ffi::cudaDeviceGetAttribute(
                &mut major,
                ffi::CUDA_DEV_ATTR_COMPUTE_CAPABILITY_MAJOR,
                device_id,
            ),
            "cudaDeviceGetAttribute(major)",
        )?;
        cuda_check(
            ffi::cudaDeviceGetAttribute(
                &mut minor,
                ffi::CUDA_DEV_ATTR_COMPUTE_CAPABILITY_MINOR,
                device_id,
            ),
            "cudaDeviceGetAttribute(minor)",
        )?;
        cuda_check(
            ffi::cudaDeviceGetAttribute(
                &mut sms,
                ffi::CUDA_DEV_ATTR_MULTIPROCESSOR_COUNT,
                device_id,
            ),
            "cudaDeviceGetAttribute(sms)",
        )?;
        let mut free = 0usize;
        let mut total = 0usize;
        cuda_check(ffi::cudaMemGetInfo(&mut free, &mut total), "cudaMemGetInfo")?;
        Ok(GpuInfo {
            device_id,
            sm_major: major,
            sm_minor: minor,
            sm_count: sms,
            free_bytes: free,
            total_bytes: total,
        })
    }
}

pub fn mem_info() -> Result<(usize, usize)> {
    let mut free = 0usize;
    let mut total = 0usize;
    unsafe {
        cuda_check(ffi::cudaMemGetInfo(&mut free, &mut total), "cudaMemGetInfo")?;
    }
    Ok((free, total))
}

/// Owned GPU memory allocation (RAII).
pub struct DeviceBuffer {
    ptr: *mut c_void,
    bytes: usize,
}

// GPU pointers are owned exclusively and synchronized via stream before transfer across threads.
unsafe impl Send for DeviceBuffer {}
unsafe impl Sync for DeviceBuffer {}

impl DeviceBuffer {
    pub fn alloc(bytes: usize) -> Result<Self> {
        if bytes == 0 {
            return Ok(Self {
                ptr: ptr::null_mut(),
                bytes: 0,
            });
        }
        let mut ptr: *mut c_void = ptr::null_mut();
        unsafe {
            cuda_check(ffi::cudaMalloc(&mut ptr, bytes), "cudaMalloc")?;
        }
        Ok(Self { ptr, bytes })
    }

    pub fn alloc_zeroed(bytes: usize, stream: &CudaStream) -> Result<Self> {
        let buf = Self::alloc(bytes)?;
        if bytes > 0 {
            unsafe {
                cuda_check(
                    ffi::cudaMemsetAsync(buf.ptr, 0, bytes, stream.raw()),
                    "cudaMemsetAsync",
                )?;
            }
        }
        Ok(buf)
    }

    pub fn from_bytes(data: &[u8]) -> Result<Self> {
        let buf = Self::alloc(data.len())?;
        if !data.is_empty() {
            unsafe {
                cuda_check(
                    ffi::cudaMemcpy(
                        buf.ptr,
                        data.as_ptr() as *const c_void,
                        data.len(),
                        ffi::CUDA_MEMCPY_HOST_TO_DEVICE,
                    ),
                    "cudaMemcpy(H2D)",
                )?;
            }
        }
        Ok(buf)
    }

    pub fn from_slice<T: Copy>(data: &[T]) -> Result<Self> {
        let bytes = std::mem::size_of_val(data);
        let buf = Self::alloc(bytes)?;
        if bytes > 0 {
            unsafe {
                cuda_check(
                    ffi::cudaMemcpy(
                        buf.ptr,
                        data.as_ptr() as *const c_void,
                        bytes,
                        ffi::CUDA_MEMCPY_HOST_TO_DEVICE,
                    ),
                    "cudaMemcpy(H2D slice)",
                )?;
            }
        }
        Ok(buf)
    }

    /// A buffer with no allocation.
    pub fn empty() -> Self {
        Self {
            ptr: ptr::null_mut(),
            bytes: 0,
        }
    }

    /// Grows the buffer to at least `bytes`. Contents are not preserved. The old allocation is
    /// freed first, so growing never needs old + new memory at once; if the new allocation
    /// fails, the buffer is left empty.
    pub fn ensure_capacity(&mut self, bytes: usize) -> Result<()> {
        if bytes <= self.bytes {
            return Ok(());
        }
        *self = Self::empty();
        *self = Self::alloc(bytes)?;
        Ok(())
    }

    pub fn copy_from_host_async<T: Copy>(&self, data: &[T], stream: &CudaStream) -> Result<()> {
        let bytes = std::mem::size_of_val(data);
        assert!(
            bytes <= self.bytes,
            "H2D overflow: {bytes} > {}",
            self.bytes
        );
        if bytes > 0 {
            unsafe {
                cuda_check(
                    ffi::cudaMemcpyAsync(
                        self.ptr,
                        data.as_ptr() as *const c_void,
                        bytes,
                        ffi::CUDA_MEMCPY_HOST_TO_DEVICE,
                        stream.raw(),
                    ),
                    "cudaMemcpyAsync(H2D)",
                )?;
            }
        }
        Ok(())
    }

    pub fn copy_to_host<T: Copy>(&self, dst: &mut [T]) -> Result<()> {
        let bytes = std::mem::size_of_val(dst);
        assert!(
            bytes <= self.bytes,
            "D2H overflow: {bytes} > {}",
            self.bytes
        );
        if bytes > 0 {
            unsafe {
                cuda_check(
                    ffi::cudaMemcpy(
                        dst.as_mut_ptr() as *mut c_void,
                        self.ptr,
                        bytes,
                        ffi::CUDA_MEMCPY_DEVICE_TO_HOST,
                    ),
                    "cudaMemcpy(D2H)",
                )?;
            }
        }
        Ok(())
    }

    pub fn copy_to_host_async<T: Copy>(&self, dst: &mut [T], stream: &CudaStream) -> Result<()> {
        let bytes = std::mem::size_of_val(dst);
        assert!(
            bytes <= self.bytes,
            "D2H overflow: {bytes} > {}",
            self.bytes
        );
        if bytes > 0 {
            unsafe {
                cuda_check(
                    ffi::cudaMemcpyAsync(
                        dst.as_mut_ptr() as *mut c_void,
                        self.ptr,
                        bytes,
                        ffi::CUDA_MEMCPY_DEVICE_TO_HOST,
                        stream.raw(),
                    ),
                    "cudaMemcpyAsync(D2H)",
                )?;
            }
        }
        Ok(())
    }

    #[inline]
    pub fn as_ptr(&self) -> *const c_void {
        self.ptr
    }

    #[inline]
    pub fn as_mut_ptr(&self) -> *mut c_void {
        self.ptr
    }

    #[inline]
    pub fn len_bytes(&self) -> usize {
        self.bytes
    }
}

impl Drop for DeviceBuffer {
    fn drop(&mut self) {
        if !self.ptr.is_null() {
            unsafe {
                let _ = ffi::cudaFree(self.ptr);
            }
            self.ptr = ptr::null_mut();
        }
    }
}

/// Page-locked host staging buffer for fast async H2D transfers (e.g. CPU-pinned embed_tokens gather).
pub struct PinnedBuffer {
    ptr: *mut u8,
    bytes: usize,
}

unsafe impl Send for PinnedBuffer {}
unsafe impl Sync for PinnedBuffer {}

impl PinnedBuffer {
    pub fn alloc(bytes: usize) -> Result<Self> {
        if bytes == 0 {
            return Ok(Self {
                ptr: ptr::null_mut(),
                bytes: 0,
            });
        }
        let mut p: *mut c_void = ptr::null_mut();
        unsafe {
            cuda_check(ffi::cudaMallocHost(&mut p, bytes), "cudaMallocHost")?;
        }
        Ok(Self {
            ptr: p as *mut u8,
            bytes,
        })
    }

    pub fn ensure_capacity(&mut self, bytes: usize) -> Result<()> {
        if bytes <= self.bytes {
            return Ok(());
        }
        *self = Self::alloc(bytes)?;
        Ok(())
    }

    pub fn as_mut_slice(&mut self, len: usize) -> &mut [u8] {
        assert!(len <= self.bytes);
        if len == 0 {
            &mut []
        } else {
            unsafe { std::slice::from_raw_parts_mut(self.ptr, len) }
        }
    }

    pub fn as_slice(&self, len: usize) -> &[u8] {
        assert!(len <= self.bytes);
        if len == 0 {
            &[]
        } else {
            unsafe { std::slice::from_raw_parts(self.ptr, len) }
        }
    }
}

impl Drop for PinnedBuffer {
    fn drop(&mut self) {
        if !self.ptr.is_null() {
            unsafe {
                let _ = ffi::cudaFreeHost(self.ptr as *mut c_void);
            }
            self.ptr = ptr::null_mut();
        }
    }
}

pub struct CudaStream {
    raw: ffi::CudaStream,
}

unsafe impl Send for CudaStream {}
unsafe impl Sync for CudaStream {}

impl CudaStream {
    pub fn new() -> Result<Self> {
        let mut raw: ffi::CudaStream = ptr::null_mut();
        unsafe {
            cuda_check(ffi::cudaStreamCreate(&mut raw), "cudaStreamCreate")?;
        }
        Ok(Self { raw })
    }

    #[inline]
    pub fn raw(&self) -> ffi::CudaStream {
        self.raw
    }

    pub fn synchronize(&self) -> Result<()> {
        unsafe {
            cuda_check(
                ffi::cudaStreamSynchronize(self.raw),
                "cudaStreamSynchronize",
            )
        }
    }
}

impl Drop for CudaStream {
    fn drop(&mut self) {
        if !self.raw.is_null() {
            unsafe {
                let _ = ffi::cudaStreamDestroy(self.raw);
            }
            self.raw = ptr::null_mut();
        }
    }
}

pub struct CublasContext {
    raw: ffi::TuskCublasCtx,
    pub fp8_outer_vec_supported: bool,
}

// CublasContext mutates internal scratch buffers and plan cache without a lock; it is Send
// (transferred into the dedicated GPU worker thread) but intentionally NOT Sync.
unsafe impl Send for CublasContext {}

impl CublasContext {
    pub fn new(device_id: i32) -> Result<Self> {
        let raw = unsafe { ffi::tusk_cublas_create(device_id) };
        if raw.is_null() {
            bail!("failed to create cuBLASLt context on device {device_id}");
        }
        let fp8_outer_vec_supported = unsafe { ffi::tusk_cublas_fp8_outer_vec_supported(raw) != 0 };
        Ok(Self {
            raw,
            fp8_outer_vec_supported,
        })
    }

    #[inline]
    pub fn raw(&self) -> ffi::TuskCublasCtx {
        self.raw
    }
}

impl Drop for CublasContext {
    fn drop(&mut self) {
        if !self.raw.is_null() {
            unsafe { ffi::tusk_cublas_destroy(self.raw) };
            self.raw = ptr::null_mut();
        }
    }
}
