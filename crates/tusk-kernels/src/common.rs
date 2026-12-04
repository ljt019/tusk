//! Shared device helpers (target-agnostic across CUDA PTX and ROCm AMDGCN).

#![allow(dead_code)]

#[allow(unused_imports)]
pub use crate::arch::{
    bid_x, bid_y, bid_z, erff, expf, f2i_rn, ln_1pf, nbid_x, nbid_y, ntid, pack_bf2, rsqrtf,
    shuffle_xor_f32, sincosf_approx, sqrtf, sync, tanhf, tid, to_bf, to_e4m3x2,
};

pub const QUANT_BF16: i32 = 0;
pub const QUANT_FP8: i32 = 1;
pub const QUANT_INT8: i32 = 2;

pub const FP8_E4M3_MAX: f32 = 448.0;
pub const INT8_MAX_F: f32 = 127.0;
/// Hadamard rotation for INT8: block size along K, and the widest row staged in shared memory.
pub const HADAMARD_BLOCK: i32 = 4096;
pub const HADAMARD_MAX_K: i32 = 12288;

// ---------------------------------------------------------------------------------------------
// bf16 / fp8 / int8 conversions
// ---------------------------------------------------------------------------------------------

/// bf16 bits -> f32 (exact).
#[inline(always)]
pub fn bf(x: u16) -> f32 {
    f32::from_bits((x as u32) << 16)
}

/// Round-trip through bf16: `bf16_to_f32(f32_to_bf16(x))`.
#[inline(always)]
pub fn round_bf(x: f32) -> f32 {
    bf(to_bf(x))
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
// Math
// ---------------------------------------------------------------------------------------------

/// `fmaxf` / `fminf` (NaN-ignoring, like C).
#[inline(always)]
pub fn fmaxf(a: f32, b: f32) -> f32 {
    a.max(b)
}
#[inline(always)]
pub fn fminf(a: f32, b: f32) -> f32 {
    a.min(b)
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
    if x > 20.0 { x } else { ln_1pf(expf(x)) }
}

// ---------------------------------------------------------------------------------------------
// Reductions (wave32 on both NVIDIA and AMD RDNA 3.5)
// ---------------------------------------------------------------------------------------------

#[inline(always)]
pub fn warp_sum(mut v: f32) -> f32 {
    v += shuffle_xor_f32(v, 16);
    v += shuffle_xor_f32(v, 8);
    v += shuffle_xor_f32(v, 4);
    v += shuffle_xor_f32(v, 2);
    v += shuffle_xor_f32(v, 1);
    v
}

#[inline(always)]
pub fn warp_max(mut v: f32) -> f32 {
    v = fmaxf(v, shuffle_xor_f32(v, 16));
    v = fmaxf(v, shuffle_xor_f32(v, 8));
    v = fmaxf(v, shuffle_xor_f32(v, 4));
    v = fmaxf(v, shuffle_xor_f32(v, 2));
    v = fmaxf(v, shuffle_xor_f32(v, 1));
    v
}

/// Race-free two-barrier block reduction (blockDim.x a multiple of 32, at most 1024). Each warp
/// reads `smem[lane]` before the second barrier, so `smem` is free again on return.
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
// Vector memory access (uint4 / uint2)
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
