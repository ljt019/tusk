//! Target-specific GPU primitives and kernel/shared-memory macros.
//!
//! Both CUDA (`cuda-oxide`, `nvptx64`) and ROCm (`rustc`, `amdgcn-amd-amdhsa`) expose the exact
//! same helper surface here so `common`, `gdn`, `mlp`, `norm`, `quant`, and `rope` compile
//! unchanged for both targets.

#[cfg(feature = "cuda")]
pub mod cuda;
#[cfg(feature = "cuda")]
pub use cuda::*;

#[cfg(feature = "rocm")]
pub mod rocm;
#[cfg(feature = "rocm")]
pub use rocm::*;

/// Declares a GPU kernel entry point with portable syntax across CUDA (`#[cuda_device::kernel]`)
/// and ROCm (`#[unsafe(no_mangle)] pub unsafe extern "gpu-kernel" fn`).
#[cfg(feature = "cuda")]
macro_rules! gpu_kernel {
    (
        $(#[$meta:meta])*
        launch_bounds($threads:expr $(, $blocks:expr)?);
        pub unsafe fn $name:ident($($params:tt)*) $body:block
    ) => {
        $(#[$meta])*
        #[::cuda_device::kernel]
        #[::cuda_device::launch_bounds($threads $(, $blocks)?)]
        pub unsafe fn $name($($params)*) $body
    };
    (
        $(#[$meta:meta])*
        pub unsafe fn $name:ident($($params:tt)*) $body:block
    ) => {
        $(#[$meta])*
        #[::cuda_device::kernel]
        pub unsafe fn $name($($params)*) $body
    };
}

#[cfg(feature = "rocm")]
macro_rules! gpu_kernel {
    (
        $(#[$meta:meta])*
        launch_bounds($threads:expr $(, $blocks:expr)?);
        pub unsafe fn $name:ident($($params:tt)*) $body:block
    ) => {
        $(#[$meta])*
        #[unsafe(no_mangle)]
        pub unsafe extern "gpu-kernel" fn $name($($params)*) $body
    };
    (
        $(#[$meta:meta])*
        pub unsafe fn $name:ident($($params:tt)*) $body:block
    ) => {
        $(#[$meta])*
        #[unsafe(no_mangle)]
        pub unsafe extern "gpu-kernel" fn $name($($params)*) $body
    };
}

/// Requests full loop unrolling on CUDA (`cuda-oxide`); LLVM `-O3` handles unrolling on AMDGCN.
#[cfg(feature = "cuda")]
macro_rules! unroll {
    () => {
        ::cuda_device::thread::__unroll_config(const { ::cuda_device::thread::__unroll_factor(0) });
    };
}

#[cfg(feature = "rocm")]
macro_rules! unroll {
    () => {};
}

/// Declares workgroup-shared memory buffers (16-byte aligned) and binds each `$var` to a `*mut $ty`.
///
/// - On CUDA: allocates `static mut SharedArray<$ty, $len, 16>`.
/// - On ROCm: carves 16-byte-aligned offsets out of launch-sized dynamic LDS
///   (`gpu_launch_sized_workgroup_mem`), and exports `__tusk_lds_<kernel>` so `build.rs`
///   automatically adds the static LDS requirement to every host launch.
#[cfg(feature = "cuda")]
macro_rules! shared_mem {
    (
        $kernel:ident;
        $( $var:ident : [$ty:ty; $len:expr] ),+ $(,)?
    ) => {
        $(
            let $var: *mut $ty = {
                static mut BUF: ::cuda_device::SharedArray<$ty, { $len }, 16> =
                    ::cuda_device::SharedArray::UNINIT;
                ::core::ptr::addr_of_mut!(BUF) as *mut $ty
            };
        )+
    };
    (
        $kernel:ident;
        $( $var:ident : [$ty:ty; $len:expr], )+
        @dynamic $dyn_var:ident : $dyn_ty:ty $(,)?
    ) => {
        $(
            let $var: *mut $ty = {
                static mut BUF: ::cuda_device::SharedArray<$ty, { $len }, 16> =
                    ::cuda_device::SharedArray::UNINIT;
                ::core::ptr::addr_of_mut!(BUF) as *mut $ty
            };
        )+
        let $dyn_var: *mut $dyn_ty = ::cuda_device::DynamicSharedArray::<$dyn_ty>::get();
    };
}

#[cfg(feature = "rocm")]
macro_rules! shared_mem {
    (
        $kernel:ident;
        $( $var:ident : [$ty:ty; $len:expr] ),+ $(,)?
    ) => {
        const __TUSK_LDS_TOTAL: u32 = {
            let mut off: usize = 0;
            $(
                let bytes = ::core::mem::size_of::<$ty>() * ($len);
                off = (off + bytes + 15) & !15;
            )+
            off as u32
        };
        #[used]
        #[unsafe(export_name = concat!("__tusk_lds_", stringify!($kernel)))]
        static __TUSK_LDS_SYM: u32 = __TUSK_LDS_TOTAL;
        let __tusk_lds_base = $crate::arch::dynamic_smem_u8();
        let mut __tusk_lds_off: usize = 0;
        $(
            #[allow(unused_assignments)]
            let $var: *mut $ty = {
                let p = __tusk_lds_base.add(__tusk_lds_off) as *mut $ty;
                let bytes = ::core::mem::size_of::<$ty>() * ($len);
                __tusk_lds_off = (__tusk_lds_off + bytes + 15) & !15;
                p
            };
        )+
        let _ = __tusk_lds_off;
    };
    (
        $kernel:ident;
        $( $var:ident : [$ty:ty; $len:expr], )+
        @dynamic $dyn_var:ident : $dyn_ty:ty $(,)?
    ) => {
        const __TUSK_LDS_TOTAL: u32 = {
            let mut off: usize = 0;
            $(
                let bytes = ::core::mem::size_of::<$ty>() * ($len);
                off = (off + bytes + 15) & !15;
            )+
            off as u32
        };
        #[used]
        #[unsafe(export_name = concat!("__tusk_lds_", stringify!($kernel)))]
        static __TUSK_LDS_SYM: u32 = __TUSK_LDS_TOTAL;
        let __tusk_lds_base = $crate::arch::dynamic_smem_u8();
        let mut __tusk_lds_off: usize = 0;
        $(
            let $var: *mut $ty = {
                let p = __tusk_lds_base.add(__tusk_lds_off) as *mut $ty;
                let bytes = ::core::mem::size_of::<$ty>() * ($len);
                __tusk_lds_off = (__tusk_lds_off + bytes + 15) & !15;
                p
            };
        )+
        let $dyn_var: *mut $dyn_ty = __tusk_lds_base.add(__tusk_lds_off) as *mut $dyn_ty;
    };
}
