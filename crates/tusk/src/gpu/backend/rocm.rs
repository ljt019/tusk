//! ROCm HIP & rocBLAS backend adapter (built on `rocm-rs`).

use crate::gpu::launch::Dim3;
use crate::gpu::{GpuInfo, bf16, check_len, dev_addr};
use crate::weights::QuantMode;
use anyhow::{Result, anyhow, bail};
use rocm_rs::hip::{bindings as hip_raw, ffi as hip};
use rocm_rs::rocblas::ffi as rblas;
use std::cell::{Cell, RefCell};
use std::collections::HashMap;
use std::ffi::{CStr, CString, c_void};
use std::marker::PhantomData;
use std::ops::{Bound, RangeBounds};
use std::sync::{Arc, OnceLock};

// Beta solution-query symbol exported by librocblas.so (ROCm 5.x-7.x) for pinning one Tensile
// kernel per (N, K) shape across all batch sizes M (exact batch invariance for BF16 GEMMs).
unsafe extern "C" {
    fn rocblas_gemm_ex_get_solutions(
        handle: rblas::rocblas_handle,
        trans_a: rblas::rocblas_operation,
        trans_b: rblas::rocblas_operation,
        m: rblas::rocblas_int,
        n: rblas::rocblas_int,
        k: rblas::rocblas_int,
        alpha: *const c_void,
        a: *const c_void,
        a_type: rblas::rocblas_datatype,
        lda: rblas::rocblas_int,
        b: *const c_void,
        b_type: rblas::rocblas_datatype,
        ldb: rblas::rocblas_int,
        beta: *const c_void,
        c: *const c_void,
        c_type: rblas::rocblas_datatype,
        ldc: rblas::rocblas_int,
        d: *mut c_void,
        d_type: rblas::rocblas_datatype,
        ldd: rblas::rocblas_int,
        compute_type: rblas::rocblas_datatype,
        algo: rblas::rocblas_gemm_algo,
        flags: u32,
        list_array: *mut rblas::rocblas_int,
        list_size: *mut rblas::rocblas_int,
    ) -> rblas::rocblas_status;
}

/// Cap on the int32 accumulator of the rocBLAS + rescale path; longer calls are chunked.
const MAX_ACC_SCRATCH_BYTES: usize = 64 * 1024 * 1024;

pub trait Pod: bytemuck::Pod + Default + 'static {}
impl<T: bytemuck::Pod + Default + 'static> Pod for T {}

pub(crate) trait RawDevicePtr<T> {
    fn raw_dev_addr(&self) -> u64;
}

fn hip_check(err: hip::hipError_t, what: &str) -> Result<()> {
    if err == hip::hipError_t_hipSuccess {
        return Ok(());
    }
    let msg = unsafe {
        let p = hip::hipGetErrorString(err);
        if p.is_null() {
            format!("hipError {err}")
        } else {
            CStr::from_ptr(p).to_string_lossy().into_owned()
        }
    };
    bail!("{what}: {msg} (code {err})");
}

fn rblas_check(st: rblas::rocblas_status, what: &str) -> Result<()> {
    if st == rblas::rocblas_status__rocblas_status_success {
        return Ok(());
    }
    let msg = unsafe {
        let p = rblas::rocblas_status_to_string(st);
        if p.is_null() {
            format!("rocblas_status {st}")
        } else {
            CStr::from_ptr(p).to_string_lossy().into_owned()
        }
    };
    bail!("{what}: {msg} (code {st})");
}

fn resolve_range(len: usize, bounds: impl RangeBounds<usize>) -> (usize, usize) {
    let start = match bounds.start_bound() {
        Bound::Included(&s) => s,
        Bound::Excluded(&s) => s + 1,
        Bound::Unbounded => 0,
    };
    let end = match bounds.end_bound() {
        Bound::Included(&e) => e + 1,
        Bound::Excluded(&e) => e,
        Bound::Unbounded => len,
    };
    assert!(
        start <= end && end <= len,
        "GPU slice range {start}..{end} out of bounds for len {len}"
    );
    (start, end)
}

// ---------------------------------------------------------------------------------------------
// Device memory & typed views
// ---------------------------------------------------------------------------------------------

pub struct DeviceBuf<T> {
    ptr: *mut c_void,
    len: usize,
    _t: PhantomData<T>,
}

// SAFETY: GPU device pointers are ordinary 64-bit addresses; Rust's ownership and borrowing rules
// guarantee exclusive mutable access on host timelines.
unsafe impl<T: Send> Send for DeviceBuf<T> {}
unsafe impl<T: Sync> Sync for DeviceBuf<T> {}

impl<T> Drop for DeviceBuf<T> {
    fn drop(&mut self) {
        if !self.ptr.is_null() {
            unsafe {
                let _ = hip::hipFree(self.ptr);
            }
        }
    }
}

impl<T> DeviceBuf<T> {
    pub fn len(&self) -> usize {
        self.len
    }

    pub fn is_empty(&self) -> bool {
        self.len == 0
    }

    pub fn num_bytes(&self) -> usize {
        self.len * size_of::<T>()
    }

    pub fn as_view(&self) -> DeviceView<'_, T> {
        DeviceView {
            ptr: self.ptr as u64,
            len: self.len,
            _t: PhantomData,
        }
    }

    pub fn as_view_mut(&mut self) -> DeviceViewMut<'_, T> {
        DeviceViewMut {
            ptr: self.ptr as u64,
            len: self.len,
            _t: PhantomData,
        }
    }

    pub fn slice(&self, bounds: impl RangeBounds<usize>) -> DeviceView<'_, T> {
        self.as_view().slice(bounds)
    }

    pub fn slice_mut(&mut self, bounds: impl RangeBounds<usize>) -> DeviceViewMut<'_, T> {
        let (start, end) = resolve_range(self.len, bounds);
        DeviceViewMut {
            ptr: (self.ptr as u64).wrapping_add((start * size_of::<T>()) as u64),
            len: end - start,
            _t: PhantomData,
        }
    }

    pub fn split_at_mut(&mut self, mid: usize) -> (DeviceViewMut<'_, T>, DeviceViewMut<'_, T>) {
        assert!(
            mid <= self.len,
            "DeviceBuf::split_at_mut({mid}) out of bounds for len {}",
            self.len
        );
        let left = DeviceViewMut {
            ptr: self.ptr as u64,
            len: mid,
            _t: PhantomData,
        };
        let right = DeviceViewMut {
            ptr: (self.ptr as u64).wrapping_add((mid * size_of::<T>()) as u64),
            len: self.len - mid,
            _t: PhantomData,
        };
        (left, right)
    }

    pub unsafe fn transmute<U>(&self, elems: usize) -> Option<DeviceView<'_, U>> {
        if elems.checked_mul(size_of::<U>())? > self.num_bytes() {
            return None;
        }
        Some(DeviceView {
            ptr: self.ptr as u64,
            len: elems,
            _t: PhantomData,
        })
    }

    pub unsafe fn transmute_mut<U>(&mut self, elems: usize) -> Option<DeviceViewMut<'_, U>> {
        if elems.checked_mul(size_of::<U>())? > self.num_bytes() {
            return None;
        }
        Some(DeviceViewMut {
            ptr: self.ptr as u64,
            len: elems,
            _t: PhantomData,
        })
    }
}

impl<T> RawDevicePtr<T> for DeviceBuf<T> {
    fn raw_dev_addr(&self) -> u64 {
        self.ptr as u64
    }
}

pub struct DeviceView<'a, T> {
    ptr: u64,
    len: usize,
    _t: PhantomData<&'a [T]>,
}

impl<T> Copy for DeviceView<'_, T> {}
impl<T> Clone for DeviceView<'_, T> {
    fn clone(&self) -> Self {
        *self
    }
}

impl<'a, T> DeviceView<'a, T> {
    pub fn len(&self) -> usize {
        self.len
    }

    pub fn is_empty(&self) -> bool {
        self.len == 0
    }

    pub fn num_bytes(&self) -> usize {
        self.len * size_of::<T>()
    }

    pub fn as_view(&self) -> DeviceView<'a, T> {
        *self
    }

    pub fn slice(&self, bounds: impl RangeBounds<usize>) -> DeviceView<'a, T> {
        let (start, end) = resolve_range(self.len, bounds);
        DeviceView {
            ptr: self.ptr.wrapping_add((start * size_of::<T>()) as u64),
            len: end - start,
            _t: PhantomData,
        }
    }

    pub unsafe fn transmute<U>(&self, elems: usize) -> Option<DeviceView<'a, U>> {
        if elems.checked_mul(size_of::<U>())? > self.num_bytes() {
            return None;
        }
        Some(DeviceView {
            ptr: self.ptr,
            len: elems,
            _t: PhantomData,
        })
    }
}

impl<T> RawDevicePtr<T> for DeviceView<'_, T> {
    fn raw_dev_addr(&self) -> u64 {
        self.ptr
    }
}

pub struct DeviceViewMut<'a, T> {
    ptr: u64,
    len: usize,
    _t: PhantomData<&'a mut [T]>,
}

impl<'a, T> DeviceViewMut<'a, T> {
    pub fn len(&self) -> usize {
        self.len
    }

    pub fn is_empty(&self) -> bool {
        self.len == 0
    }

    pub fn num_bytes(&self) -> usize {
        self.len * size_of::<T>()
    }

    pub fn as_view(&self) -> DeviceView<'_, T> {
        DeviceView {
            ptr: self.ptr,
            len: self.len,
            _t: PhantomData,
        }
    }

    pub fn into_view(self) -> DeviceView<'a, T> {
        DeviceView {
            ptr: self.ptr,
            len: self.len,
            _t: PhantomData,
        }
    }

    pub fn as_view_mut(&mut self) -> DeviceViewMut<'_, T> {
        DeviceViewMut {
            ptr: self.ptr,
            len: self.len,
            _t: PhantomData,
        }
    }

    pub fn slice(&self, bounds: impl RangeBounds<usize>) -> DeviceView<'_, T> {
        self.as_view().slice(bounds)
    }

    pub fn slice_mut(&mut self, bounds: impl RangeBounds<usize>) -> DeviceViewMut<'_, T> {
        let (start, end) = resolve_range(self.len, bounds);
        DeviceViewMut {
            ptr: self.ptr.wrapping_add((start * size_of::<T>()) as u64),
            len: end - start,
            _t: PhantomData,
        }
    }

    pub fn split_at_mut(&mut self, mid: usize) -> (DeviceViewMut<'_, T>, DeviceViewMut<'_, T>) {
        assert!(
            mid <= self.len,
            "DeviceViewMut::split_at_mut({mid}) out of bounds for len {}",
            self.len
        );
        let left = DeviceViewMut {
            ptr: self.ptr,
            len: mid,
            _t: PhantomData,
        };
        let right = DeviceViewMut {
            ptr: self.ptr.wrapping_add((mid * size_of::<T>()) as u64),
            len: self.len - mid,
            _t: PhantomData,
        };
        (left, right)
    }

    pub unsafe fn transmute_mut<U>(&mut self, elems: usize) -> Option<DeviceViewMut<'_, U>> {
        if elems.checked_mul(size_of::<U>())? > self.num_bytes() {
            return None;
        }
        Some(DeviceViewMut {
            ptr: self.ptr,
            len: elems,
            _t: PhantomData,
        })
    }
}

impl<T> RawDevicePtr<T> for DeviceViewMut<'_, T> {
    fn raw_dev_addr(&self) -> u64 {
        self.ptr
    }
}

// ---------------------------------------------------------------------------------------------
// Streams & Pinned host memory
// ---------------------------------------------------------------------------------------------

pub struct HipStream {
    raw: hip::hipStream_t,
}

unsafe impl Send for HipStream {}
unsafe impl Sync for HipStream {}

impl HipStream {
    pub fn synchronize(&self) -> Result<()> {
        bind_context()?;
        hip_check(
            unsafe { hip::hipStreamSynchronize(self.raw) },
            "hipStreamSynchronize",
        )
    }

    pub fn null<T>(&self) -> Result<DeviceBuf<T>> {
        Ok(DeviceBuf {
            ptr: std::ptr::null_mut(),
            len: 0,
            _t: PhantomData,
        })
    }

    pub(crate) fn raw(&self) -> hip::hipStream_t {
        self.raw
    }
}

impl Drop for HipStream {
    fn drop(&mut self) {
        if !self.raw.is_null() {
            unsafe {
                let _ = hip::hipStreamDestroy(self.raw);
            }
        }
    }
}

pub type Stream = Arc<HipStream>;

pub struct Pinned<T = bf16> {
    ptr: *mut T,
    len: usize,
}

unsafe impl<T: Send> Send for Pinned<T> {}
unsafe impl<T: Sync> Sync for Pinned<T> {}

impl<T> Drop for Pinned<T> {
    fn drop(&mut self) {
        if !self.ptr.is_null() {
            unsafe {
                let _ = hip::hipHostFree(self.ptr as *mut c_void);
            }
        }
    }
}

impl<T> Pinned<T> {
    pub fn len(&self) -> usize {
        self.len
    }

    pub fn is_empty(&self) -> bool {
        self.len == 0
    }

    pub fn as_slice(&self) -> Result<&[T]> {
        if self.len == 0 {
            return Ok(&[]);
        }
        Ok(unsafe { std::slice::from_raw_parts(self.ptr, self.len) })
    }

    pub fn as_mut_slice(&mut self) -> Result<&mut [T]> {
        if self.len == 0 {
            return Ok(&mut []);
        }
        Ok(unsafe { std::slice::from_raw_parts_mut(self.ptr, self.len) })
    }
}

// ---------------------------------------------------------------------------------------------
// Device lifecycle & transfers
// ---------------------------------------------------------------------------------------------

static DEVICE_ID: OnceLock<i32> = OnceLock::new();
static ARCH_CODE: OnceLock<i32> = OnceLock::new();
static HSACO: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/tusk_kernels.hsaco"));

pub fn bind_context() -> Result<()> {
    let &id = DEVICE_ID
        .get()
        .ok_or_else(|| anyhow!("ROCm HIP used before init_device"))?;
    hip_check(unsafe { hip::hipSetDevice(id) }, "hipSetDevice")
}

fn parse_gfx_arch(raw: &str) -> (String, i32) {
    let base = raw.split(':').next().unwrap_or(raw).trim();
    let code = base
        .strip_prefix("gfx")
        .and_then(|digits| digits.parse::<i32>().ok())
        .unwrap_or(0);
    (base.to_string(), code)
}

pub fn init_device(device_id: i32) -> Result<GpuInfo> {
    if let Some(&existing) = DEVICE_ID.get()
        && existing != device_id
    {
        bail!("ROCm HIP already initialised on device {existing}, cannot switch to {device_id}");
    }
    hip_check(unsafe { hip::hipSetDevice(device_id) }, "hipSetDevice")?;
    let _ = DEVICE_ID.set(device_id);

    let mut props: hip::hipDeviceProp_tR0600 = unsafe { std::mem::zeroed() };
    hip_check(
        unsafe { hip::hipGetDevicePropertiesR0600(&mut props, device_id) },
        "hipGetDeviceProperties",
    )?;
    let arch_raw = unsafe {
        CStr::from_ptr(props.gcnArchName.as_ptr())
            .to_string_lossy()
            .into_owned()
    };
    let (arch, arch_code) = parse_gfx_arch(&arch_raw);
    let _ = ARCH_CODE.set(arch_code);

    let (free, total) = mem_info()?;
    Ok(GpuInfo {
        device_id,
        arch,
        arch_code,
        sm_count: props.multiProcessorCount,
        free_bytes: free,
        total_bytes: total,
    })
}

pub fn mem_info() -> Result<(usize, usize)> {
    bind_context()?;
    let (mut free, mut total) = (0usize, 0usize);
    hip_check(
        unsafe { hip::hipMemGetInfo(&mut free, &mut total) },
        "hipMemGetInfo",
    )?;
    Ok((free, total))
}

pub fn mem_info_raw() -> Result<(usize, usize)> {
    mem_info()
}

pub fn new_stream() -> Result<Stream> {
    bind_context()?;
    let mut raw: hip::hipStream_t = std::ptr::null_mut();
    hip_check(unsafe { hip::hipStreamCreate(&mut raw) }, "hipStreamCreate")?;
    Ok(Arc::new(HipStream { raw }))
}

pub fn alloc_zeros<T: Pod>(stream: &Stream, len: usize) -> Result<DeviceBuf<T>> {
    bind_context()?;
    if len == 0 {
        return Ok(DeviceBuf {
            ptr: std::ptr::null_mut(),
            len: 0,
            _t: PhantomData,
        });
    }
    let bytes = len
        .checked_mul(size_of::<T>())
        .ok_or_else(|| anyhow!("alloc_zeros byte size overflow"))?;
    let mut ptr: *mut c_void = std::ptr::null_mut();
    hip_check(unsafe { hip::hipMalloc(&mut ptr, bytes) }, "hipMalloc")?;
    if let Err(e) = hip_check(
        unsafe { hip_raw::hipMemsetAsync(ptr, 0, bytes, stream.raw()) },
        "hipMemsetAsync",
    ) {
        unsafe {
            let _ = hip::hipFree(ptr);
        }
        return Err(e);
    }
    Ok(DeviceBuf {
        ptr,
        len,
        _t: PhantomData,
    })
}

pub fn alloc_empty<T: Pod>(_stream: &Stream) -> Result<DeviceBuf<T>> {
    Ok(DeviceBuf {
        ptr: std::ptr::null_mut(),
        len: 0,
        _t: PhantomData,
    })
}

pub fn memcpy_htod<T: Pod>(
    stream: &Stream,
    data: &[T],
    dst: &mut DeviceViewMut<'_, T>,
) -> Result<()> {
    bind_context()?;
    let bytes = std::mem::size_of_val(data);
    if bytes == 0 {
        return Ok(());
    }
    hip_check(
        unsafe {
            hip::hipMemcpyAsync(
                dst.ptr as *mut c_void,
                data.as_ptr() as *const c_void,
                bytes,
                hip::hipMemcpyKind_hipMemcpyHostToDevice,
                stream.raw(),
            )
        },
        "hipMemcpyAsync HtoD",
    )?;
    // Ensure pageable host slice is fully consumed before the caller drops or reuses it.
    stream.synchronize()
}

pub fn memcpy_dtoh<T: Pod>(stream: &Stream, src: &DeviceView<'_, T>, dst: &mut [T]) -> Result<()> {
    bind_context()?;
    let bytes = std::mem::size_of_val(dst);
    if bytes == 0 {
        return Ok(());
    }
    hip_check(
        unsafe {
            hip::hipMemcpyAsync(
                dst.as_mut_ptr() as *mut c_void,
                src.ptr as *const c_void,
                bytes,
                hip::hipMemcpyKind_hipMemcpyDeviceToHost,
                stream.raw(),
            )
        },
        "hipMemcpyAsync DtoH",
    )
}

pub fn memcpy_dtod<T: Pod>(
    stream: &Stream,
    src: &DeviceView<'_, T>,
    dst: &mut DeviceViewMut<'_, T>,
) -> Result<()> {
    bind_context()?;
    let bytes = src.num_bytes();
    if bytes == 0 {
        return Ok(());
    }
    hip_check(
        unsafe {
            hip::hipMemcpyAsync(
                dst.ptr as *mut c_void,
                src.ptr as *const c_void,
                bytes,
                hip::hipMemcpyKind_hipMemcpyDeviceToDevice,
                stream.raw(),
            )
        },
        "hipMemcpyAsync DtoD",
    )
}

pub fn memset_zeros<T: Pod>(stream: &Stream, dst: &mut DeviceViewMut<'_, T>) -> Result<()> {
    bind_context()?;
    let bytes = dst.num_bytes();
    if bytes == 0 {
        return Ok(());
    }
    hip_check(
        unsafe { hip_raw::hipMemsetAsync(dst.ptr as *mut c_void, 0, bytes, stream.raw()) },
        "hipMemsetAsync",
    )
}

pub fn alloc_pinned<T: Pod>(len: usize) -> Result<Pinned<T>> {
    bind_context()?;
    if len == 0 {
        return Ok(Pinned {
            ptr: std::ptr::null_mut(),
            len: 0,
        });
    }
    let bytes = len
        .checked_mul(size_of::<T>())
        .ok_or_else(|| anyhow!("alloc_pinned byte size overflow"))?;
    let mut ptr: *mut c_void = std::ptr::null_mut();
    hip_check(
        unsafe { hip::hipHostMalloc(&mut ptr, bytes, hip::hipHostMallocDefault) },
        "hipHostMalloc",
    )?;
    Ok(Pinned {
        ptr: ptr as *mut T,
        len,
    })
}

pub fn device_identity() -> Result<(String, i32)> {
    let &id = DEVICE_ID
        .get()
        .ok_or_else(|| anyhow!("ROCm HIP used before init_device"))?;
    let mut props: hip::hipDeviceProp_tR0600 = unsafe { std::mem::zeroed() };
    hip_check(
        unsafe { hip::hipGetDevicePropertiesR0600(&mut props, id) },
        "hipGetDeviceProperties",
    )?;
    let name = unsafe {
        CStr::from_ptr(props.name.as_ptr())
            .to_string_lossy()
            .into_owned()
    };
    let mut version = 0;
    hip_check(
        unsafe { hip::hipRuntimeGetVersion(&mut version) },
        "hipRuntimeGetVersion",
    )?;
    Ok((name, version))
}

// ---------------------------------------------------------------------------------------------
// Embedded AMDGCN HSACO module & kernel launcher
// ---------------------------------------------------------------------------------------------

struct HipModule(hip::hipModule_t);
unsafe impl Send for HipModule {}
unsafe impl Sync for HipModule {}

fn module() -> Result<&'static HipModule> {
    static MODULE: OnceLock<HipModule> = OnceLock::new();
    if let Some(m) = MODULE.get() {
        return Ok(m);
    }
    bind_context()?;
    let mut m: hip::hipModule_t = std::ptr::null_mut();
    hip_check(
        unsafe { hip::hipModuleLoadData(&mut m, HSACO.as_ptr() as *const c_void) },
        "hipModuleLoadData(tusk_kernels.hsaco)",
    )?;
    Ok(MODULE.get_or_init(|| HipModule(m)))
}

pub fn preload_module() -> Result<()> {
    let _ = module()?;
    Ok(())
}

pub(crate) struct Kernel {
    f: hip_raw::hipFunction_t,
    name: &'static str,
}

unsafe impl Send for Kernel {}
unsafe impl Sync for Kernel {}

impl Kernel {
    fn lookup(name: &'static str) -> Result<Self> {
        let cname = CString::new(name)?;
        let mut f: hip_raw::hipFunction_t = std::ptr::null_mut();
        hip_check(
            unsafe { hip::hipModuleGetFunction(&mut f, module()?.0, cname.as_ptr()) },
            &format!("hipModuleGetFunction({name})"),
        )?;
        Ok(Kernel { f, name })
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

    pub(crate) unsafe fn launch(
        &self,
        grid: impl Into<Dim3>,
        block: impl Into<Dim3>,
        smem: usize,
        stream: &Stream,
        args: &mut [*mut c_void],
    ) -> Result<()> {
        bind_context()?;
        let (g, b) = (grid.into(), block.into());
        hip_check(
            unsafe {
                hip::hipModuleLaunchKernel(
                    self.f,
                    g.x,
                    g.y,
                    g.z,
                    b.x,
                    b.y,
                    b.z,
                    smem as u32,
                    stream.raw(),
                    args.as_mut_ptr(),
                    std::ptr::null_mut(),
                )
            },
            &format!("hipModuleLaunchKernel({})", self.name),
        )
    }
}

// ---------------------------------------------------------------------------------------------
// rocBLAS GEMM context (BF16 + INT8 fallback in front of tusk's fused RDNA 3.5 WMMA W8A8 GEMM)
// ---------------------------------------------------------------------------------------------

struct RocblasHandle(rblas::rocblas_handle);

impl Drop for RocblasHandle {
    fn drop(&mut self) {
        if !self.0.is_null() {
            unsafe {
                let _ = rblas::rocblas_destroy_handle(self.0);
            }
        }
    }
}

#[derive(Default)]
struct Inner {
    acc_i32: Option<DeviceBuf<i32>>,
    blas_stream: Option<hip::hipStream_t>,
    /// One pinned rocBLAS solution index per BF16 `(N, K)` shape so results are bit-exact across M.
    bf16_solutions: HashMap<(usize, usize), Option<i32>>,
}

/// rocBLAS state and pre-allocated INT8 fallback accumulator for one device.
pub struct BlasContext {
    handle: RocblasHandle,
    arch_code: i32,
    inner: RefCell<Inner>,
    force_blas: Cell<bool>,
    pub fp8_outer_vec_supported: bool,
}

// SAFETY: used from one worker thread at a time (deliberately not Sync).
unsafe impl Send for BlasContext {}

fn acc_chunk_rows(n: usize) -> usize {
    ((MAX_ACC_SCRATCH_BYTES / (n * 4)) / 16 * 16).max(16)
}

impl BlasContext {
    pub fn new(device_id: i32) -> Result<Self> {
        let &cur = DEVICE_ID
            .get()
            .ok_or_else(|| anyhow!("rocBLAS context requested before init_device"))?;
        if cur != device_id {
            bail!("rocBLAS context requested on device {device_id}, HIP is on {cur}");
        }
        bind_context()?;
        let mut raw: rblas::rocblas_handle = std::ptr::null_mut();
        rblas_check(
            unsafe { rblas::rocblas_create_handle(&mut raw) },
            "rocblas_create_handle",
        )?;
        // Ban atomic split-K reductions for strict cross-restart determinism.
        rblas_check(
            unsafe {
                rblas::rocblas_set_atomics_mode(
                    raw,
                    rblas::rocblas_atomics_mode__rocblas_atomics_not_allowed,
                )
            },
            "rocblas_set_atomics_mode",
        )?;
        Ok(Self {
            handle: RocblasHandle(raw),
            arch_code: *ARCH_CODE.get().unwrap_or(&1151),
            inner: RefCell::new(Inner::default()),
            force_blas: Cell::new(false),
            fp8_outer_vec_supported: false,
        })
    }

    pub fn preallocate_scratch(&self, quant: QuantMode, stream: &Stream) -> Result<()> {
        if matches!(quant, QuantMode::Int8) {
            let mut inner = self.inner.borrow_mut();
            let elems = MAX_ACC_SCRATCH_BYTES / 4;
            if inner.acc_i32.as_ref().is_none_or(|b| b.len() < elems) {
                inner.acc_i32 = None;
                inner.acc_i32 = Some(crate::gpu::alloc(stream, elems)?);
            }
        }
        Ok(())
    }

    pub fn vram_bytes(&self) -> usize {
        self.inner
            .borrow()
            .acc_i32
            .as_ref()
            .map_or(0, |b| b.num_bytes())
    }

    /// Benchmarks: route W8A8 GEMMs through rocBLAS + rescale instead of the fused WMMA kernel.
    pub fn set_force_blas(&self, force: bool) {
        self.force_blas.set(force);
    }

    fn bind_stream(&self, stream: &Stream) -> Result<()> {
        let raw = stream.raw();
        let mut inner = self.inner.borrow_mut();
        if inner.blas_stream != Some(raw) {
            rblas_check(
                unsafe { rblas::rocblas_set_stream(self.handle.0, raw as rblas::hipStream_t) },
                "rocblas_set_stream",
            )?;
            inner.blas_stream = Some(raw);
        }
        Ok(())
    }

    /// Picks and caches one rocBLAS solution index per BF16 `(N, K)` shape (chosen at a fixed
    /// reference M and checked at M=1) so every batch size executes the exact same Tensile kernel
    /// with identical fp32 reduction order.
    fn shared_bf16_solution(
        &self,
        n: usize,
        k: usize,
        w_addr: u64,
        x_addr: u64,
        y_addr: u64,
    ) -> Option<i32> {
        if let Some(&cached) = self.inner.borrow().bf16_solutions.get(&(n, k)) {
            return cached;
        }
        let alpha = 1.0f32;
        let beta = 0.0f32;
        let m_ref = 256i32;
        let mut count: rblas::rocblas_int = 0;
        let st = unsafe {
            rocblas_gemm_ex_get_solutions(
                self.handle.0,
                rblas::rocblas_operation__rocblas_operation_transpose,
                rblas::rocblas_operation__rocblas_operation_none,
                n as i32,
                m_ref,
                k as i32,
                &alpha as *const f32 as *const c_void,
                w_addr as *const c_void,
                rblas::rocblas_datatype__rocblas_datatype_bf16_r,
                k as i32,
                x_addr as *const c_void,
                rblas::rocblas_datatype__rocblas_datatype_bf16_r,
                k as i32,
                &beta as *const f32 as *const c_void,
                y_addr as *const c_void,
                rblas::rocblas_datatype__rocblas_datatype_bf16_r,
                n as i32,
                y_addr as *mut c_void,
                rblas::rocblas_datatype__rocblas_datatype_bf16_r,
                n as i32,
                rblas::rocblas_datatype__rocblas_datatype_f32_r,
                rblas::rocblas_gemm_algo__rocblas_gemm_algo_solution_index,
                0,
                std::ptr::null_mut(),
                &mut count,
            )
        };
        let mut chosen = None;
        if st == rblas::rocblas_status__rocblas_status_success && count > 0 {
            let mut sols = vec![0i32; (count as usize).min(64)];
            let mut cap = sols.len() as rblas::rocblas_int;
            let st2 = unsafe {
                rocblas_gemm_ex_get_solutions(
                    self.handle.0,
                    rblas::rocblas_operation__rocblas_operation_transpose,
                    rblas::rocblas_operation__rocblas_operation_none,
                    n as i32,
                    m_ref,
                    k as i32,
                    &alpha as *const f32 as *const c_void,
                    w_addr as *const c_void,
                    rblas::rocblas_datatype__rocblas_datatype_bf16_r,
                    k as i32,
                    x_addr as *const c_void,
                    rblas::rocblas_datatype__rocblas_datatype_bf16_r,
                    k as i32,
                    &beta as *const f32 as *const c_void,
                    y_addr as *const c_void,
                    rblas::rocblas_datatype__rocblas_datatype_bf16_r,
                    n as i32,
                    y_addr as *mut c_void,
                    rblas::rocblas_datatype__rocblas_datatype_bf16_r,
                    n as i32,
                    rblas::rocblas_datatype__rocblas_datatype_f32_r,
                    rblas::rocblas_gemm_algo__rocblas_gemm_algo_solution_index,
                    0,
                    sols.as_mut_ptr(),
                    &mut cap,
                )
            };
            if st2 == rblas::rocblas_status__rocblas_status_success {
                // Pick the first solution valid across both small (M=1) and large (M=4096) batches.
                // Note: rocBLAS 7 encodes hipBLASLt backend solution indices as negative i32s;
                // only `0` is the default/unspecified sentinel.
                for &sol in &sols[..cap as usize] {
                    if sol == 0 {
                        continue;
                    }
                    let ok_small = self.check_bf16_solution(1, n, k, w_addr, x_addr, y_addr, sol);
                    let ok_large =
                        self.check_bf16_solution(4096, n, k, w_addr, x_addr, y_addr, sol);
                    if ok_small && ok_large {
                        chosen = Some(sol);
                        break;
                    }
                }
            }
        }
        self.inner
            .borrow_mut()
            .bf16_solutions
            .insert((n, k), chosen);
        chosen
    }

    fn check_bf16_solution(
        &self,
        m: usize,
        n: usize,
        k: usize,
        w_addr: u64,
        x_addr: u64,
        y_addr: u64,
        sol: i32,
    ) -> bool {
        let alpha = 1.0f32;
        let beta = 0.0f32;
        let st = unsafe {
            rblas::rocblas_gemm_ex(
                self.handle.0,
                rblas::rocblas_operation__rocblas_operation_transpose,
                rblas::rocblas_operation__rocblas_operation_none,
                n as i32,
                m as i32,
                k as i32,
                &alpha as *const f32 as *const c_void,
                w_addr as *const c_void,
                rblas::rocblas_datatype__rocblas_datatype_bf16_r,
                k as i32,
                x_addr as *const c_void,
                rblas::rocblas_datatype__rocblas_datatype_bf16_r,
                k as i32,
                &beta as *const f32 as *const c_void,
                y_addr as *const c_void,
                rblas::rocblas_datatype__rocblas_datatype_bf16_r,
                n as i32,
                y_addr as *mut c_void,
                rblas::rocblas_datatype__rocblas_datatype_bf16_r,
                n as i32,
                rblas::rocblas_datatype__rocblas_datatype_f32_r,
                rblas::rocblas_gemm_algo__rocblas_gemm_algo_solution_index,
                sol,
                rblas::rocblas_gemm_flags__rocblas_gemm_flags_check_solution_index,
            )
        };
        st == rblas::rocblas_status__rocblas_status_success
    }

    /// Row-major BF16 GEMM `y[m, n] = x[m, k] . w[n, k]^T` (fp32 accumulation), pinned to one
    /// shared rocBLAS solution index per `(n, k)` for bit-exact batch invariance across `m`.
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
        bind_context()?;
        self.bind_stream(stream)?;
        let (wa, xa, ya) = (dev_addr(&w), dev_addr(&x), dev_addr(&y));
        let (algo, sol_idx) = match self.shared_bf16_solution(n, k, wa, xa, ya) {
            Some(sol) => (
                rblas::rocblas_gemm_algo__rocblas_gemm_algo_solution_index,
                sol,
            ),
            None => (rblas::rocblas_gemm_algo__rocblas_gemm_algo_standard, 0),
        };
        let alpha = 1.0f32;
        let beta = 0.0f32;
        rblas_check(
            unsafe {
                rblas::rocblas_gemm_ex(
                    self.handle.0,
                    rblas::rocblas_operation__rocblas_operation_transpose,
                    rblas::rocblas_operation__rocblas_operation_none,
                    n as i32,
                    m as i32,
                    k as i32,
                    &alpha as *const f32 as *const c_void,
                    wa as *const c_void,
                    rblas::rocblas_datatype__rocblas_datatype_bf16_r,
                    k as i32,
                    xa as *const c_void,
                    rblas::rocblas_datatype__rocblas_datatype_bf16_r,
                    k as i32,
                    &beta as *const f32 as *const c_void,
                    ya as *const c_void,
                    rblas::rocblas_datatype__rocblas_datatype_bf16_r,
                    n as i32,
                    ya as *mut c_void,
                    rblas::rocblas_datatype__rocblas_datatype_bf16_r,
                    n as i32,
                    rblas::rocblas_datatype__rocblas_datatype_f32_r,
                    algo,
                    sol_idx,
                    0,
                )
            },
            "rocblas_gemm_ex(bf16)",
        )
    }

    /// Row-major W8A8 GEMM `y[m, n] = bf16((xq[m, k] . wq[n, k]^T) * sx[m] * sw[n])`:
    /// tusk's fused RDNA 3.5 WMMA kernel, else rocBLAS INT8 + rescale.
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
        match mode {
            QuantMode::Int8 => {}
            QuantMode::Fp8 => bail!("FP8 W8A8 GEMM is not supported on this ROCm GPU"),
            QuantMode::Bf16 => bail!("W8A8 GEMM needs quantized operands"),
        }
        bind_context()?;

        static FORCED: OnceLock<bool> = OnceLock::new();
        let forced = *FORCED.get_or_init(|| {
            std::env::var("TUSK_GEMM_BACKEND")
                .is_ok_and(|v| v == "rocblas" || v == "cublaslt" || v == "blas")
        });
        if !forced
            && !self.force_blas.get()
            && crate::gpu::gemm_w8a8::gemm_w8a8_fused(
                self.arch_code,
                false,
                (x.slice(..m * k), sx.slice(..m)),
                (w.slice(..), sw.slice(..)),
                y.slice_mut(..m * n),
                (m, n, k),
                stream,
            )?
        {
            return Ok(());
        }

        // Fallback: rocBLAS INT8 -> INT32 + tusk's exact dequant kernel, chunked to cap scratch.
        self.bind_stream(stream)?;
        let rows = acc_chunk_rows(n);
        let mut m0 = 0;
        while m0 < m {
            let mc = (m - m0).min(rows);
            let need = mc * n;
            let acc_addr = {
                let mut inner = self.inner.borrow_mut();
                if inner.acc_i32.as_ref().is_none_or(|b| b.len() < need) {
                    inner.acc_i32 = None;
                    inner.acc_i32 = Some(crate::gpu::alloc(stream, need)?);
                }
                dev_addr(inner.acc_i32.as_ref().unwrap())
            };
            let alpha = 1i32;
            let beta = 0i32;
            let x_chunk = x.slice(m0 * k..(m0 + mc) * k);
            rblas_check(
                unsafe {
                    rblas::rocblas_gemm_ex(
                        self.handle.0,
                        rblas::rocblas_operation__rocblas_operation_transpose,
                        rblas::rocblas_operation__rocblas_operation_none,
                        n as i32,
                        mc as i32,
                        k as i32,
                        &alpha as *const i32 as *const c_void,
                        dev_addr(&w) as *const c_void,
                        rblas::rocblas_datatype__rocblas_datatype_i8_r,
                        k as i32,
                        dev_addr(&x_chunk) as *const c_void,
                        rblas::rocblas_datatype__rocblas_datatype_i8_r,
                        k as i32,
                        &beta as *const i32 as *const c_void,
                        acc_addr as *const c_void,
                        rblas::rocblas_datatype__rocblas_datatype_i32_r,
                        n as i32,
                        acc_addr as *mut c_void,
                        rblas::rocblas_datatype__rocblas_datatype_i32_r,
                        n as i32,
                        rblas::rocblas_datatype__rocblas_datatype_i32_r,
                        rblas::rocblas_gemm_algo__rocblas_gemm_algo_standard,
                        0,
                        0,
                    )
                },
                "rocblas_gemm_ex(int8)",
            )?;
            let inner = self.inner.borrow();
            let acc = inner.acc_i32.as_ref().unwrap().slice(..need);
            crate::gpu::quant::dequant_i32_to_bf16(
                acc,
                sx.slice(m0..m0 + mc),
                sw.slice(..),
                y.slice_mut(m0 * n..(m0 + mc) * n),
                mc,
                n,
                stream,
            )?;
            m0 += rows;
        }
        Ok(())
    }
}
