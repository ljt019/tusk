//! W8A8 GEMM with fused per-row/per-column dequantization epilogue:
//!   y[m, n] = bf16(float(sum_k x_q[m, k] * w_q[n, k]) * sx[m] * sw[n])
//!
//! - CUDA (`cuda`): Ampere/Ada `mma.sync m16n8k32` + `cp.async` + `ldmatrix` (INT8 & FP8).
//! - ROCm (`rocm`): RDNA 3.5 `v_wmma_i32_16x16x16_iu8` + double-buffered XOR-swizzled LDS (INT8).

#[cfg(feature = "cuda")]
mod cuda;
#[cfg(feature = "cuda")]
#[allow(unused_imports)]
pub use cuda::*;

#[cfg(feature = "rocm")]
mod rocm;
#[cfg(feature = "rocm")]
#[allow(unused_imports)]
pub use rocm::*;
