//! Shared device helpers (the Rust counterpart of the old common.cuh).

#![allow(dead_code)]

use cuda_device::{device, ptx_asm, thread, warp};

pub const QUANT_BF16: i32 = 0;
pub const QUANT_FP8: i32 = 1;
pub const QUANT_INT8: i32 = 2;

pub const FP8_E4M3_MAX: f32 = 448.0;
pub const INT8_MAX_F: f32 = 127.0;
/// Hadamard rotation for INT8: block size along K, and the widest row staged in shared memory.
pub const HADAMARD_BLOCK: i32 = 4096;
pub const HADAMARD_MAX_K: i32 = 12288;

// ---------------------------------------------------------------------------------------------
// Thread indices as i32 (the C++ kernels did all index math in int).
// ---------------------------------------------------------------------------------------------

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

// ---------------------------------------------------------------------------------------------
// bf16 / fp8 / int8 conversions
// ---------------------------------------------------------------------------------------------

/// bf16 bits -> f32 (exact).
#[inline(always)]
pub fn bf(x: u16) -> f32 {
    f32::from_bits((x as u32) << 16)
}

/// f32 -> bf16 bits, round to nearest even (`__float2bfloat16`: `cvt.rn.bf16.f32`).
#[inline(always)]
pub fn to_bf(x: f32) -> u16 {
    let r: u16;
    unsafe {
        ptx_asm!("cvt.rn.bf16.f32 %0, %1;", out("=h") r, in("f") x, options(register_only));
    }
    r
}

/// Round-trip through bf16: `bf16_to_f32(f32_to_bf16(x))`.
#[inline(always)]
pub fn round_bf(x: f32) -> f32 {
    bf(to_bf(x))
}

/// Two f32 -> packed bf16x2 (`__floats2bfloat162_rn(lo, hi)`), `lo` in the low half.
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

/// Low / high bf16 of a packed pair, as f32 (`__bfloat1622float2`).
#[inline(always)]
pub fn lo_bf(p: u32) -> f32 {
    f32::from_bits(p << 16)
}
#[inline(always)]
pub fn hi_bf(p: u32) -> f32 {
    f32::from_bits(p & 0xffff_0000)
}

/// `__float2int_rn`.
#[inline(always)]
pub fn f2i_rn(x: f32) -> i32 {
    let r: i32;
    unsafe {
        ptx_asm!("cvt.rni.s32.f32 %0, %1;", out("=r") r, in("f") x, options(register_only));
    }
    r
}

/// Two f32 -> two e4m3 bytes (`__nv_fp8_e4m3(float)` each: round to nearest even, saturate to
/// finite), `lo` in the low byte. sm_89+ only.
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

/// Packs 8 values into 8 FP8 e4m3 or INT8 bytes (as two little-endian words) after clamping
/// `v * inv_scale` to the format's range.
#[inline(always)]
pub fn quantize_pack8(mode: i32, v: &[f32; 8], inv_scale: f32) -> (u32, u32) {
    let mut lo = 0u32;
    let mut hi = 0u32;
    if mode == QUANT_FP8 {
        let mut i = 0;
        while i < 4 {
            let q0 = clamp(v[i] * inv_scale, FP8_E4M3_MAX);
            let q1 = clamp(v[i + 1] * inv_scale, FP8_E4M3_MAX);
            let q4 = clamp(v[i + 4] * inv_scale, FP8_E4M3_MAX);
            let q5 = clamp(v[i + 5] * inv_scale, FP8_E4M3_MAX);
            lo |= (to_e4m3x2(q0, q1) as u32) << (i * 8);
            hi |= (to_e4m3x2(q4, q5) as u32) << (i * 8);
            i += 2;
        }
    } else {
        let mut i = 0;
        while i < 4 {
            let q0 = clamp(v[i] * inv_scale, INT8_MAX_F);
            let q1 = clamp(v[i + 4] * inv_scale, INT8_MAX_F);
            lo |= ((f2i_rn(q0) as i8 as u8) as u32) << (i * 8);
            hi |= ((f2i_rn(q1) as i8 as u8) as u32) << (i * 8);
            i += 1;
        }
    }
    (lo, hi)
}

/// `fminf(fmaxf(x, -m), m)`.
#[inline(always)]
pub fn clamp(x: f32, m: f32) -> f32 {
    fminf(fmaxf(x, -m), m)
}

// ---------------------------------------------------------------------------------------------
// Math matching CUDA's
// ---------------------------------------------------------------------------------------------

/// `fmaxf` / `fminf` (PTX `max.f32` / `min.f32`: NaN-ignoring, like C).
#[inline(always)]
pub fn fmaxf(a: f32, b: f32) -> f32 {
    a.max(b)
}
#[inline(always)]
pub fn fminf(a: f32, b: f32) -> f32 {
    a.min(b)
}

/// `rsqrtf` (`rsqrt.approx.f32`).
#[inline(always)]
pub fn rsqrtf(x: f32) -> f32 {
    cuda_device::float::rsqrt_approx_f32(x)
}

/// `__sincosf` (`sin.approx.f32` / `cos.approx.f32`).
#[inline(always)]
pub fn sincosf_approx(x: f32) -> (f32, f32) {
    (
        cuda_device::float::sin_approx_f32(x),
        cuda_device::float::cos_approx_f32(x),
    )
}

/// `expf` (libdevice `__nv_expf`, full precision).
#[inline(always)]
pub fn expf(x: f32) -> f32 {
    x.exp()
}

#[inline(always)]
pub fn silu(x: f32) -> f32 {
    x / (1.0 + expf(-x))
}
#[inline(always)]
pub fn sigmoid(x: f32) -> f32 {
    1.0 / (1.0 + expf(-x))
}
/// PyTorch `F.softplus(beta=1, threshold=20)`.
#[inline(always)]
pub fn softplus(x: f32) -> f32 {
    if x > 20.0 { x } else { expf(x).ln_1p() }
}

// ---------------------------------------------------------------------------------------------
// Reductions
// ---------------------------------------------------------------------------------------------

#[inline(always)]
pub fn warp_sum(mut v: f32) -> f32 {
    let mut off = 16u32;
    while off > 0 {
        v += warp::shuffle_xor_f32(v, off);
        off >>= 1;
    }
    v
}

#[inline(always)]
pub fn warp_max(mut v: f32) -> f32 {
    let mut off = 16u32;
    while off > 0 {
        v = fmaxf(v, warp::shuffle_xor_f32(v, off));
        off >>= 1;
    }
    v
}

/// Race-free two-barrier block reduction (blockDim.x a multiple of 32, at most 1024). Each warp
/// reads `smem[lane]` before the second barrier, so `smem` is free again on return.
#[device]
#[inline(always)]
pub unsafe fn block_sum(v: f32, smem: *mut f32) -> f32 {
    let lane = tid() & 31;
    let wid = tid() >> 5;
    let nwarps = ntid() >> 5;
    let v = warp_sum(v);
    if lane == 0 {
        unsafe { *smem.add(wid as usize) = v };
    }
    sync();
    let out = if lane < nwarps {
        unsafe { *smem.add(lane as usize) }
    } else {
        0.0
    };
    sync();
    warp_sum(out)
}

#[device]
#[inline(always)]
pub unsafe fn block_max(v: f32, smem: *mut f32) -> f32 {
    let lane = tid() & 31;
    let wid = tid() >> 5;
    let nwarps = ntid() >> 5;
    let v = warp_max(v);
    if lane == 0 {
        unsafe { *smem.add(wid as usize) = v };
    }
    sync();
    let out = if lane < nwarps {
        unsafe { *smem.add(lane as usize) }
    } else {
        -f32::MAX
    };
    sync();
    warp_max(out)
}

// ---------------------------------------------------------------------------------------------
// Vector memory access (uint4 / uint2 in the C++)
// ---------------------------------------------------------------------------------------------

#[repr(C, align(16))]
#[derive(Clone, Copy)]
pub struct U4(pub [u32; 4]);

#[repr(C, align(8))]
#[derive(Clone, Copy)]
pub struct U2(pub [u32; 2]);

/// 16-byte load of 8 bf16 values at `p` (16-byte aligned).
#[inline(always)]
pub unsafe fn ld4(p: *const u16) -> [u32; 4] {
    unsafe { (*(p as *const U4)).0 }
}
#[inline(always)]
pub unsafe fn st4(p: *mut u16, v: [u32; 4]) {
    unsafe { *(p as *mut U4) = U4(v) };
}
#[inline(always)]
pub unsafe fn st2(p: *mut u8, v: (u32, u32)) {
    unsafe { *(p as *mut U2) = U2([v.0, v.1]) };
}
