//! Internal GPU runtime/BLAS backend seam (`cuda` via `cudarc`, `rocm` via `rocm-rs`).
//!
//! Everything above this module (`gpu::{mod, launch, attention, gdn, gemm_w8a8, mlp, norm, quant,
//! rope}` and all engine/model callers) is backend-agnostic.

#[cfg(all(feature = "cuda", feature = "rocm"))]
compile_error!("features `cuda` and `rocm` are mutually exclusive; enable only one");

#[cfg(not(any(feature = "cuda", feature = "rocm")))]
compile_error!("enable one GPU backend feature: `cuda` (default) or `rocm`");

#[cfg(feature = "cuda")]
mod cuda;
#[cfg(feature = "cuda")]
mod cuda_blas;
#[cfg(feature = "cuda")]
pub use cuda::*;
#[cfg(feature = "cuda")]
pub use cuda_blas::BlasContext;

#[cfg(feature = "rocm")]
mod rocm;
#[cfg(feature = "rocm")]
pub use rocm::*;
