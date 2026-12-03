//! tusk's GPU kernels, compiled to PTX by cuda-oxide (`cargo oxide build`).
//!
//! Every kernel takes raw pointers and scalars only, so each Rust parameter is one PTX `.param`
//! and the host launches them with plain `cudaLaunchKernel` argument arrays (crates/tusk/src/cuda/launch.rs).
//! Kernels are non-generic, so their PTX entry names are exactly the Rust function names.
//!
//! bf16 values are carried as their `u16` bit patterns. Arithmetic matches the CUDA C++ kernels
//! these replaced: IEEE division and square root, no flush-to-zero, FMA contraction on (as
//! `nvcc --fmad=true`), and the same approximate intrinsics where the C++ used them.
//!
//! The `fp8` feature is enabled for the sm_89+ build; code that needs FP8 instructions is only
//! compiled then (on sm_86 those paths trap, and the host never selects them).

#![allow(clippy::missing_safety_doc, clippy::too_many_arguments)]

mod attention;
mod common;
mod gdn;
mod gemm_w8a8;
mod mlp;
mod norm;
mod quant;
mod rope;

fn main() {}
