//! CUDA (`cuda-oxide` / PTX) target primitives.

#![allow(dead_code)]

use cuda_device::{ptx_asm, thread, warp};

#[inline(always)]
pub fn tid() -> i32 {
    thread::threadIdx_x() as i32
}
#[inline(always)]
pub fn ntid() -> i32 {
    thread::blockDim_x() as i32
}
#[inline(always)]
pub fn bid_x() -> i32 {
    thread::blockIdx_x() as i32
}
#[inline(always)]
pub fn bid_y() -> i32 {
    thread::blockIdx_y() as i32
}
#[inline(always)]
pub fn bid_z() -> i32 {
    thread::blockIdx_z() as i32
}
#[inline(always)]
pub fn nbid_x() -> i32 {
    thread::gridDim_x() as i32
}
#[inline(always)]
pub fn nbid_y() -> i32 {
    thread::gridDim_y() as i32
}
#[inline(always)]
pub fn sync() {
    thread::sync_threads();
}

/// f32 -> bf16 bits, round to nearest even (`cvt.rn.bf16.f32`).
#[inline(always)]
pub fn to_bf(x: f32) -> u16 {
    let r: u16;
    unsafe {
        ptx_asm!("cvt.rn.bf16.f32 %0, %1;", out("=h") r, in("f") x, options(register_only));
    }
    r
}

/// Two f32 -> packed bf16x2 (`cvt.rn.bf16x2.f32`), `lo` in the low half.
#[inline(always)]
pub fn pack_bf2(lo: f32, hi: f32) -> u32 {
    let r: u32;
    unsafe {
        ptx_asm!(
            "cvt.rn.bf16x2.f32 %0, %1, %2;",
            out("=r") r,
            in("f") hi,
            in("f") lo,
            options(register_only)
        );
    }
    r
}

/// `__float2int_rn` (`cvt.rni.s32.f32`).
#[inline(always)]
pub fn f2i_rn(x: f32) -> i32 {
    let r: i32;
    unsafe {
        ptx_asm!("cvt.rni.s32.f32 %0, %1;", out("=r") r, in("f") x, options(register_only));
    }
    r
}

/// Two f32 -> two e4m3 bytes (round to nearest even, saturate to finite), `lo` in the low byte.
#[cfg(feature = "fp8")]
#[inline(always)]
pub fn to_e4m3x2(lo: f32, hi: f32) -> u16 {
    cuda_device::convert::cvt_rn_satfinite_e4m3x2_f32(lo, hi)
}
#[cfg(not(feature = "fp8"))]
#[inline(always)]
pub fn to_e4m3x2(_lo: f32, _hi: f32) -> u16 {
    unsafe { ptx_asm!("trap;") };
    0
}

#[inline(always)]
pub fn rsqrtf(x: f32) -> f32 {
    cuda_device::float::rsqrt_approx_f32(x)
}

#[inline(always)]
pub fn sqrtf(x: f32) -> f32 {
    x.sqrt()
}

#[inline(always)]
pub fn sincosf_approx(x: f32) -> (f32, f32) {
    (
        cuda_device::float::sin_approx_f32(x),
        cuda_device::float::cos_approx_f32(x),
    )
}

#[inline(always)]
pub fn expf(x: f32) -> f32 {
    x.exp()
}

#[inline(always)]
pub fn ln_1pf(x: f32) -> f32 {
    x.ln_1p()
}

#[inline(always)]
pub fn erff(x: f32) -> f32 {
    libm::erff(x)
}

#[inline(always)]
pub fn tanhf(x: f32) -> f32 {
    x.tanh()
}

#[inline(always)]
pub fn shuffle_xor_f32(v: f32, mask: u32) -> f32 {
    warp::shuffle_xor_f32(v, mask)
}
