//! ROCm AMDGCN (`gfx1151` / RDNA 3.5 wave32) target primitives.

#![allow(dead_code)]

use core::arch::amdgpu;
use core::intrinsics::gpu::{amdgpu_dispatch_ptr, gpu_launch_sized_workgroup_mem};
use core::mem::transmute;

#[repr(simd)]
#[derive(Copy, Clone)]
struct F32x8([f32; 8]);

#[repr(simd)]
#[derive(Copy, Clone)]
struct I32x8([i32; 8]);

#[repr(simd)]
#[derive(Copy, Clone)]
struct I16x16([i16; 16]);

#[repr(simd)]
#[derive(Copy, Clone)]
struct I32x4([i32; 4]);

unsafe extern "unadjusted" {
    #[link_name = "llvm.amdgcn.wmma.f32.16x16x16.bf16.v8f32.v16i16"]
    fn llvm_wmma_f32_bf16(a: I16x16, b: I16x16, c: F32x8) -> F32x8;

    #[link_name = "llvm.amdgcn.wmma.i32.16x16x16.iu8.v8i32.v4i32"]
    fn llvm_wmma_i32_iu8(
        a_sign: bool,
        a: I32x4,
        b_sign: bool,
        b: I32x4,
        c: I32x8,
        clamp: bool,
    ) -> I32x8;

    #[link_name = "llvm.amdgcn.ds.swizzle"]
    fn llvm_ds_swizzle(src: i32, pattern: i32) -> i32;

    #[link_name = "llvm.amdgcn.rsq.f32"]
    fn llvm_rsq_f32(x: f32) -> f32;

    #[link_name = "llvm.sqrt.f32"]
    fn llvm_sqrt_f32(x: f32) -> f32;

    #[link_name = "llvm.rint.f32"]
    fn llvm_rint_f32(x: f32) -> f32;

    #[link_name = "llvm.exp2.f32"]
    fn llvm_exp2_f32(x: f32) -> f32;
}

/// HSA dispatch packet layout offsets (in bytes):
///   4: workgroup_size_x (u16), 6: workgroup_size_y (u16), 8: workgroup_size_z (u16)
///  12: grid_size_x (u32, total workitems), 16: grid_size_y (u32), 20: grid_size_z (u32)
#[inline(always)]
pub fn tid() -> i32 {
    amdgpu::workitem_id_x() as i32
}

#[inline(always)]
pub fn ntid() -> i32 {
    let dp = amdgpu_dispatch_ptr() as *const u16;
    unsafe { *dp.add(2) as i32 }
}

#[inline(always)]
pub fn bid_x() -> i32 {
    amdgpu::workgroup_id_x() as i32
}

#[inline(always)]
pub fn bid_y() -> i32 {
    amdgpu::workgroup_id_y() as i32
}

#[inline(always)]
pub fn bid_z() -> i32 {
    amdgpu::workgroup_id_z() as i32
}

#[inline(always)]
pub fn nbid_x() -> i32 {
    let dp32 = amdgpu_dispatch_ptr() as *const u32;
    let wg = ntid() as u32;
    unsafe { (*dp32.add(3) / wg) as i32 }
}

#[inline(always)]
pub fn nbid_y() -> i32 {
    let dp16 = amdgpu_dispatch_ptr() as *const u16;
    let dp32 = amdgpu_dispatch_ptr() as *const u32;
    unsafe {
        let wg_y = *dp16.add(3) as u32;
        (*dp32.add(4) / wg_y) as i32
    }
}

#[inline(always)]
pub fn sync() {
    // Wait for all prior LDS stores/loads to complete before the workgroup barrier, and prevent
    // LLVM from reordering LDS accesses across the barrier.
    unsafe {
        core::arch::asm!("s_waitcnt lgkmcnt(0)\n\ts_barrier", options(nostack));
    }
}

/// Launch-sized dynamic LDS base pointer (byte-addressed, `addrspace(3)`).
#[inline(always)]
pub fn dynamic_smem_u8() -> *mut u8 {
    gpu_launch_sized_workgroup_mem::<u8>()
}

/// Exact IEEE-754 round-to-nearest-even f32 -> bf16 bits (bit-identical to `cvt.rn.bf16.f32`).
#[inline(always)]
pub fn to_bf(x: f32) -> u16 {
    let bits = x.to_bits();
    if (bits & 0x7fff_ffff) > 0x7f80_0000 {
        return ((bits >> 16) | 0x0040) as u16;
    }
    let rounding_bias = 0x7fffu32 + ((bits >> 16) & 1);
    (bits.wrapping_add(rounding_bias) >> 16) as u16
}

/// Two f32 -> packed bf16x2, `lo` in the low half.
#[inline(always)]
pub fn pack_bf2(lo: f32, hi: f32) -> u32 {
    (to_bf(lo) as u32) | ((to_bf(hi) as u32) << 16)
}

/// Round-to-nearest-even f32 -> i32 (`v_rndne_f32`).
#[inline(always)]
pub fn f2i_rn(x: f32) -> i32 {
    unsafe { llvm_rint_f32(x) as i32 }
}

/// Exact IEEE FP8 E4M3FN round-to-nearest-even with finite saturation (`[-448, 448]`).
#[inline(always)]
fn f32_to_e4m3_byte(x: f32) -> u8 {
    let bits = x.to_bits();
    let sign = ((bits >> 24) & 0x80) as u8;
    let abs_bits = bits & 0x7fff_ffff;
    if abs_bits >= 0x43e0_0000 {
        // >= 448.0 or Inf/NaN -> saturate finite (0x7e = 448.0)
        return sign | 0x7e;
    }
    if abs_bits < 0x3b80_0000 {
        // < 2^-8 -> subnormal or zero in e4m3 (min subnormal = 2^-9)
        let scaled = f32::from_bits(abs_bits) * 512.0; // 2^9
        let m = f2i_rn(scaled).clamp(0, 7) as u8;
        return sign | m;
    }
    // Normal e4m3: bias 7 vs f32 bias 127 (shift = 120), 3 mantissa bits (20 bits truncated).
    let exp_f = (abs_bits >> 23) as i32;
    let mant_f = abs_bits & 0x007f_ffff;
    let e = exp_f - 120;
    if e <= 0 {
        let scaled = f32::from_bits(abs_bits) * 512.0;
        let m = f2i_rn(scaled).clamp(0, 8) as u8;
        return sign | m;
    }
    // Round mantissa to 3 bits (round-to-nearest-even at bit 20).
    let round_bit = (mant_f >> 20) & 1;
    let rounded = mant_f + 0x0007_ffff + round_bit;
    let m3 = rounded >> 20;
    let (e_out, m_out) = if m3 >= 8 {
        (e + 1, 0u32)
    } else {
        (e, m3)
    };
    if e_out >= 15 && m_out >= 7 {
        sign | 0x7e
    } else {
        sign | ((e_out as u8) << 3) | (m_out as u8)
    }
}

#[inline(always)]
pub fn to_e4m3x2(lo: f32, hi: f32) -> u16 {
    (f32_to_e4m3_byte(lo) as u16) | ((f32_to_e4m3_byte(hi) as u16) << 8)
}

#[inline(always)]
pub fn rsqrtf(x: f32) -> f32 {
    unsafe { llvm_rsq_f32(x) }
}

#[inline(always)]
pub fn sqrtf(x: f32) -> f32 {
    unsafe { llvm_sqrt_f32(x) }
}

#[inline(always)]
pub fn sincosf_approx(x: f32) -> (f32, f32) {
    libm::sincosf(x)
}

/// Full-precision `expf` (via `v_exp_f32`: 23-bit single-cycle hardware exp2 on RDNA 3.5).
#[inline(always)]
pub fn expf(x: f32) -> f32 {
    unsafe { llvm_exp2_f32(x * core::f32::consts::LOG2_E) }
}

#[inline(always)]
pub fn ln_1pf(x: f32) -> f32 {
    libm::log1pf(x)
}

#[inline(always)]
pub fn erff(x: f32) -> f32 {
    libm::erff(x)
}

#[inline(always)]
pub fn tanhf(x: f32) -> f32 {
    libm::tanhf(x)
}

/// Single-instruction wave32 XOR shuffle (`ds_swizzle_b32` bitmode for power-of-two masks,
/// falling back to `ds_bpermute` for arbitrary runtime masks).
#[inline(always)]
pub fn shuffle_xor_f32(v: f32, mask: u32) -> f32 {
    let bits = v.to_bits() as i32;
    let out = unsafe {
        match mask {
            1 => llvm_ds_swizzle(bits, (1 << 10) | 0x1f),
            2 => llvm_ds_swizzle(bits, (2 << 10) | 0x1f),
            4 => llvm_ds_swizzle(bits, (4 << 10) | 0x1f),
            8 => llvm_ds_swizzle(bits, (8 << 10) | 0x1f),
            16 => llvm_ds_swizzle(bits, (16 << 10) | 0x1f),
            _ => {
                let lane = amdgpu::workitem_id_x() & 31;
                amdgpu::ds_bpermute((lane ^ mask) << 2, bits as u32) as i32
            }
        }
    };
    f32::from_bits(out as u32)
}

/// Single-instruction wave32 XOR shuffle of a `u32` (for packing bf16 pairs across half-waves).
#[inline(always)]
pub fn shuffle_xor_u32(v: u32, mask: u32) -> u32 {
    let bits = v as i32;
    let out = unsafe {
        match mask {
            1 => llvm_ds_swizzle(bits, (1 << 10) | 0x1f),
            2 => llvm_ds_swizzle(bits, (2 << 10) | 0x1f),
            4 => llvm_ds_swizzle(bits, (4 << 10) | 0x1f),
            8 => llvm_ds_swizzle(bits, (8 << 10) | 0x1f),
            16 => llvm_ds_swizzle(bits, (16 << 10) | 0x1f),
            _ => {
                let lane = amdgpu::workitem_id_x() & 31;
                amdgpu::ds_bpermute((lane ^ mask) << 2, v) as i32
            }
        }
    };
    out as u32
}

/// RDNA 3.5 wave32 `v_wmma_f32_16x16x16_bf16`:
/// - `a`: lane `l` holds row `m = l & 15`, all 16 bf16 K elements
/// - `b`: lane `l` holds row `n = l & 15`, all 16 bf16 K elements
/// - `c`/`out`: lane `l` holds col `n = l & 15`, 8 rows `m = (l >> 4) + 2*i` (`i = 0..8`)
#[inline(always)]
pub unsafe fn wmma_f32_bf16(a: [u16; 16], b: [u16; 16], c: [f32; 8]) -> [f32; 8] {
    unsafe {
        transmute(llvm_wmma_f32_bf16(
            transmute::<[u16; 16], I16x16>(a),
            transmute::<[u16; 16], I16x16>(b),
            F32x8(c),
        ))
    }
}

/// RDNA 3.5 wave32 `v_wmma_i32_16x16x16_iu8` (signed int8 x signed int8 -> exact int32):
/// - `a`: lane `l` holds row `m = l & 15`, 16 i8 K elements packed as `[u32; 4]`
/// - `b`: lane `l` holds row `n = l & 15`, 16 i8 K elements packed as `[u32; 4]`
/// - `c`/`out`: lane `l` holds col `n = l & 15`, 8 rows `m = (l >> 4) + 2*i` (`i = 0..8`)
#[inline(always)]
pub unsafe fn wmma_i32_i8(a: [u32; 4], b: [u32; 4], c: [i32; 8]) -> [i32; 8] {
    unsafe {
        transmute(llvm_wmma_i32_iu8(
            true,
            transmute::<[u32; 4], I32x4>(a),
            true,
            transmute::<[u32; 4], I32x4>(b),
            I32x8(c),
            false,
        ))
    }
}
