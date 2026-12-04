//! RDNA 3.5 (`gfx1151`, wave32) fused-epilogue INT8 W8A8 GEMM using `v_wmma_i32_16x16x16_iu8`:
//!   y[m, n] = bf16(float(sum_k x_q[m, k] * w_q[n, k]) * sx[m] * sw[n])
//!
//! - Double-buffered XOR-swizzled LDS (`STAGES = 2`, 16-byte chunks) with VGPR global prefetching
//!   so global memory latency overlaps with WMMA compute.
//! - Exact int32 accumulation over K -> bit-identical across all tile configurations and batch
//!   sizes, matching the separate `rocblas_gemm_ex` + `dequant_i32_to_bf16` path bit for bit.

use crate::arch::{dynamic_smem_u8, wmma_i32_i8};
use crate::common::{U4, bid_x, bid_y, sync, tid, to_bf};

/// One tile configuration. Derived quantities are associated constants so they reach LLVM as
/// compile-time literals.
pub trait Cfg {
    const BM: u32;
    const BN: u32;
    const WM: u32;
    const WN: u32;
    /// Stage width in bytes of K (64 or 128).
    const BKS: u32;
    const WARPS_N: u32 = Self::BN / Self::WN;
    const THREADS: u32 = (Self::BM / Self::WM) * Self::WARPS_N * 32;
    const CHUNKS: u32 = Self::BKS / 16;
    const A_STAGE: u32 = Self::BM * Self::BKS;
    const B_STAGE: u32 = Self::BN * Self::BKS;
    const A_CHUNKS: u32 = Self::BM * Self::CHUNKS;
    const B_CHUNKS: u32 = Self::BN * Self::CHUNKS;
    const A_ITERS: usize = (Self::A_CHUNKS / Self::THREADS) as usize;
    const B_ITERS: usize = (Self::B_CHUNKS / Self::THREADS) as usize;
    const K_STEPS: u32 = Self::BKS / 16;
}

/// Byte offset of `(row, 16-byte chunk)` in a `[rows, BKS]` stage: XOR-swizzled so consecutive
/// 16-byte `ds_load_b128` accesses across lanes 0..15 hit peak LDS bandwidth with zero conflicts.
#[inline(always)]
fn swz<C: Cfg>(row: u32, chunk: u32) -> usize {
    if C::BKS == 64 {
        (row * 64 + ((chunk ^ ((row >> 1) & 3)) << 4)) as usize
    } else {
        (row * 128 + ((chunk ^ (row & 7)) << 4)) as usize
    }
}

#[inline(always)]
unsafe fn ld_i8x16(p: *const i8) -> [u32; 4] {
    unsafe { (*(p as *const U4)).0 }
}

#[inline(always)]
unsafe fn st_smem16(p: *mut u8, v: [u32; 4]) {
    unsafe { *(p as *mut U4) = U4(v) };
}

#[inline(always)]
unsafe fn ld_smem16(p: *const u8) -> [u32; 4] {
    unsafe { (*(p as *const U4)).0 }
}

/// Compile-time unroll over small literal counts so LLVM SROA keeps `acc` and prefetch buffers in
/// VGPRs with zero scratch stack traffic.
macro_rules! for_lit {
    ($v:ident in 0..1 => $body:block) => {{
        #[allow(non_upper_case_globals)]
        {
            {
                const $v: usize = 0;
                $body
            }
        }
    }};
    ($v:ident in 0..2 => $body:block) => {{
        #[allow(non_upper_case_globals)]
        {
            {
                const $v: usize = 0;
                $body
            }
            {
                const $v: usize = 1;
                $body
            }
        }
    }};
    ($v:ident in 0..4 => $body:block) => {{
        #[allow(non_upper_case_globals)]
        {
            {
                const $v: usize = 0;
                $body
            }
            {
                const $v: usize = 1;
                $body
            }
            {
                const $v: usize = 2;
                $body
            }
            {
                const $v: usize = 3;
                $body
            }
        }
    }};
    ($v:ident in 0..8 => $body:block) => {{
        #[allow(non_upper_case_globals)]
        {
            {
                const $v: usize = 0;
                $body
            }
            {
                const $v: usize = 1;
                $body
            }
            {
                const $v: usize = 2;
                $body
            }
            {
                const $v: usize = 3;
                $body
            }
            {
                const $v: usize = 4;
                $body
            }
            {
                const $v: usize = 5;
                $body
            }
            {
                const $v: usize = 6;
                $body
            }
            {
                const $v: usize = 7;
                $body
            }
        }
    }};
}

/// Emits one RDNA 3.5 INT8 W8A8 GEMM kernel.
/// `(name, cfg, MI, NI, AI, BI)`
macro_rules! gemm_kernel_rocm {
    ($name:ident, $cfg:ty, $mi:tt, $ni:tt, $ai:tt, $bi:tt) => {
        gpu_kernel! {
        pub unsafe fn $name(
            x: *const i8,
            sx: *const f32,
            w: *const i8,
            sw: *const f32,
            y: *mut u16,
            m: i32,
            n: i32,
            k: i32,
        ) {
            type C = $cfg;
            const MI: usize = $mi;
            const NI: usize = $ni;
            const AI: usize = $ai;
            const BI: usize = $bi;

            let t = tid() as u32;
            let lane = t & 31;
            let l16 = lane & 15;
            let half = lane >> 4;
            let warp = t >> 5;
            let wm = warp / C::WARPS_N;
            let wn = warp % C::WARPS_N;

            // M-fastest rasterization: concurrent workgroups share a weight tile in L2.
            let m0 = (bid_x() as u32) * C::BM;
            let n0 = (bid_y() as u32) * C::BN;
            let k_tiles = (k as u32) / C::BKS;
            let kk = k as isize;

            if k_tiles == 0 {
                return;
            }

            let smem = dynamic_smem_u8();
            let a_base = smem;
            let b_base = unsafe { smem.add((2 * C::A_STAGE) as usize) };

            let mut acc = [[[0i32; 8]; NI]; MI];

            // Prologue: load tile 0 into LDS stage 0.
            unsafe {
                for_lit!(r in 0..$ai => {
                    let i = t + (r as u32) * C::THREADS;
                    let row = i / C::CHUNKS;
                    let chunk = i % C::CHUNKS;
                    let gm = m0 + row;
                    let v = if (gm as i32) < m {
                        ld_i8x16(x.offset(gm as isize * kk + (chunk * 16) as isize))
                    } else {
                        [0u32; 4]
                    };
                    st_smem16(a_base.add(swz::<C>(row, chunk)), v);
                });
                for_lit!(r in 0..$bi => {
                    let i = t + (r as u32) * C::THREADS;
                    let row = i / C::CHUNKS;
                    let chunk = i % C::CHUNKS;
                    let gn = n0 + row;
                    let v = if (gn as i32) < n {
                        ld_i8x16(w.offset(gn as isize * kk + (chunk * 16) as isize))
                    } else {
                        [0u32; 4]
                    };
                    st_smem16(b_base.add(swz::<C>(row, chunk)), v);
                });
            }
            sync();

            let mut kt = 0u32;
            while kt < k_tiles {
                let cur = kt & 1;
                let a_st = unsafe { a_base.add((cur * C::A_STAGE) as usize) };
                let b_st = unsafe { b_base.add((cur * C::B_STAGE) as usize) };

                // Prefetch next global tile into VGPRs while WMMA consumes the current LDS stage.
                let mut a_pref = [[0u32; 4]; AI];
                let mut b_pref = [[0u32; 4]; BI];
                let has_next = kt + 1 < k_tiles;
                if has_next {
                    let k0 = (kt + 1) * C::BKS;
                    unsafe {
                        for_lit!(r in 0..$ai => {
                            let i = t + (r as u32) * C::THREADS;
                            let row = i / C::CHUNKS;
                            let chunk = i % C::CHUNKS;
                            let gm = m0 + row;
                            a_pref[r] = if (gm as i32) < m {
                                ld_i8x16(
                                    x.offset(gm as isize * kk + (k0 + chunk * 16) as isize),
                                )
                            } else {
                                [0u32; 4]
                            };
                        });
                        for_lit!(r in 0..$bi => {
                            let i = t + (r as u32) * C::THREADS;
                            let row = i / C::CHUNKS;
                            let chunk = i % C::CHUNKS;
                            let gn = n0 + row;
                            b_pref[r] = if (gn as i32) < n {
                                ld_i8x16(
                                    w.offset(gn as isize * kk + (k0 + chunk * 16) as isize),
                                )
                            } else {
                                [0u32; 4]
                            };
                        });
                    }
                }

                // Compute C += A @ B^T over BKS / 16 WMMA K-steps.
                let mut ks = 0u32;
                while ks < C::K_STEPS {
                    let mut b_frag = [[0u32; 4]; NI];
                    unsafe {
                        for_lit!(j in 0..$ni => {
                            let row = wn * C::WN + (j as u32) * 16 + l16;
                            b_frag[j] = ld_smem16(b_st.add(swz::<C>(row, ks)));
                        });
                        for_lit!(i in 0..$mi => {
                            let row = wm * C::WM + (i as u32) * 16 + l16;
                            let a_frag = ld_smem16(a_st.add(swz::<C>(row, ks)));
                            for_lit!(j in 0..$ni => {
                                acc[i][j] = wmma_i32_i8(a_frag, b_frag[j], acc[i][j]);
                            });
                        });
                    }
                    ks += 1;
                }

                if has_next {
                    let nxt = cur ^ 1;
                    let a_nxt = unsafe { a_base.add((nxt * C::A_STAGE) as usize) };
                    let b_nxt = unsafe { b_base.add((nxt * C::B_STAGE) as usize) };
                    unsafe {
                        for_lit!(r in 0..$ai => {
                            let i = t + (r as u32) * C::THREADS;
                            let row = i / C::CHUNKS;
                            let chunk = i % C::CHUNKS;
                            st_smem16(a_nxt.add(swz::<C>(row, chunk)), a_pref[r]);
                        });
                        for_lit!(r in 0..$bi => {
                            let i = t + (r as u32) * C::THREADS;
                            let row = i / C::CHUNKS;
                            let chunk = i % C::CHUNKS;
                            st_smem16(b_nxt.add(swz::<C>(row, chunk)), b_pref[r]);
                        });
                    }
                    sync();
                }

                kt += 1;
            }

            // Epilogue: coalesced per-row bf16 stores, exact same expression as dequant_i32_to_bf16.
            unsafe {
                for_lit!(j in 0..$ni => {
                    let col = n0 + wn * C::WN + (j as u32) * 16 + l16;
                    if (col as i32) < n {
                        let w_s = *sw.add(col as usize);
                        for_lit!(i in 0..$mi => {
                            let row_base = m0 + wm * C::WM + (i as u32) * 16 + half;
                            for_lit!(e in 0..8 => {
                                let row = row_base + (e as u32) * 2;
                                if (row as i32) < m {
                                    let s_m = *sx.add(row as usize);
                                    let val = to_bf(acc[i][j][e] as f32 * s_m * w_s);
                                    *y.offset(row as isize * n as isize + col as isize) = val;
                                }
                            });
                        });
                    }
                });
            }
        }
        }
    };
}

macro_rules! gemm_configs_rocm {
    ($( ($cfg:ident, $i8:ident, $bm:literal, $bn:literal, $wm:literal, $wn:literal,
        $bks:literal, $threads:literal, $mi:tt, $ni:tt, $ai:tt, $bi:tt) ),* $(,)?) => {
        $(
            pub enum $cfg {}
            impl Cfg for $cfg {
                const BM: u32 = $bm;
                const BN: u32 = $bn;
                const WM: u32 = $wm;
                const WN: u32 = $wn;
                const BKS: u32 = $bks;
            }
            const _: () = assert!(
                <$cfg as Cfg>::THREADS == $threads
                    && $wm / 16 == $mi
                    && $wn / 16 == $ni
                    && <$cfg as Cfg>::A_CHUNKS % $threads == 0
                    && <$cfg as Cfg>::B_CHUNKS % $threads == 0
                    && <$cfg as Cfg>::A_ITERS == $ai
                    && <$cfg as Cfg>::B_ITERS == $bi
                    && 2 * (<$cfg as Cfg>::A_STAGE + <$cfg as Cfg>::B_STAGE) <= 65536
            );
            gemm_kernel_rocm!($i8, $cfg, $mi, $ni, $ai, $bi);
        )*
    };
}

// Keep in step with ROCM_CONFIGS in src/gpu/gemm_w8a8.rs. All produce bit-identical results.
gemm_configs_rocm! {
    (C0,  gemm_w8a8_i8_c0,  64,  128, 32, 64,  64, 128, 2, 4, 2, 4),
    (C1,  gemm_w8a8_i8_c1,  128, 128, 64, 32,  64, 256, 4, 2, 2, 2),
    (C2,  gemm_w8a8_i8_c2,  128, 128, 32, 64,  64, 256, 2, 4, 2, 2),
    (C3,  gemm_w8a8_i8_c3,  128, 256, 64, 64,  64, 256, 4, 4, 2, 4),
    (C4,  gemm_w8a8_i8_c4,  128, 128, 64, 64,  64, 128, 4, 4, 4, 4),
    (C5,  gemm_w8a8_i8_c5,  64,  64,  32, 32,  64, 128, 2, 2, 2, 2),
    (C6,  gemm_w8a8_i8_c6,  32,  64,  16, 32,  64, 128, 1, 2, 1, 2),
    (C7,  gemm_w8a8_i8_c7,  64,  256, 32, 64,  64, 256, 2, 4, 1, 4),
    (C8,  gemm_w8a8_i8_c8,  32,  128, 16, 64,  64, 128, 1, 4, 1, 4),
    (C9,  gemm_w8a8_i8_c9,  64,  128, 32, 64, 128, 128, 2, 4, 4, 8),
    (C10, gemm_w8a8_i8_c10, 32,  64,  16, 32, 128, 128, 1, 2, 2, 4),
    (C11, gemm_w8a8_i8_c11, 16,  128, 16, 32, 128, 128, 1, 2, 1, 8),
    (C12, gemm_w8a8_i8_c12, 16,  64,  16, 16, 128, 128, 1, 1, 1, 4),
    (C13, gemm_w8a8_i8_c13, 128, 64,  64, 32,  64, 128, 4, 2, 4, 2),
}
