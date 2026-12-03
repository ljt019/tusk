use std::env;
use std::path::{Path, PathBuf};
use std::process::Command;

fn main() {
    println!("cargo:rerun-if-changed=build.rs");
    println!("cargo:rerun-if-env-changed=TUSK_CUDA_ARCHS");
    println!("cargo:rerun-if-env-changed=CUDA_NVCC");
    println!("cargo:rerun-if-env-changed=CUDA_HOST_COMPILER");
    println!("cargo:rerun-if-env-changed=CUDA_INCLUDE_DIRS");
    println!("cargo:rerun-if-env-changed=CUDA_LIB_DIRS");

    let kernel_files = [
        "src/cuda/quant.cu",
        "src/cuda/norm.cu",
        "src/cuda/rope.cu",
        "src/cuda/gdn.cu",
        "src/cuda/attention.cu",
        "src/cuda/mlp.cu",
        "src/cuda/cublaslt.cu",
        "src/cuda/gemm_w8a8.cu",
    ];
    println!("cargo:rerun-if-changed=src/cuda/common.cuh");
    for f in &kernel_files {
        println!("cargo:rerun-if-changed={f}");
    }

    let nvcc = env::var("CUDA_NVCC").unwrap_or_else(|_| "nvcc".to_string());
    let archs_str = env::var("TUSK_CUDA_ARCHS").unwrap_or_else(|_| "86;89;120".to_string());
    let archs: Vec<String> = archs_str
        .split(|c| c == ';' || c == ',' || c == ' ')
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(|s| s.trim_start_matches("sm_").to_string())
        .collect();
    assert!(
        !archs.is_empty(),
        "TUSK_CUDA_ARCHS must specify at least one SM arch (e.g. 86;89;120)"
    );

    // Pick numeric maximum arch for forward-compatible PTX (not merely last string element)
    let max_arch = archs
        .iter()
        .max_by_key(|a| a.parse::<u32>().unwrap_or(0))
        .cloned();

    let out_dir = PathBuf::from(env::var("OUT_DIR").expect("OUT_DIR not set"));
    let include_dirs: Vec<String> = env::var("CUDA_INCLUDE_DIRS")
        .unwrap_or_else(|_| "/usr/local/cuda/include".to_string())
        .split(':')
        .filter(|s| !s.is_empty())
        .map(String::from)
        .collect();
    let lib_dirs: Vec<String> = env::var("CUDA_LIB_DIRS")
        .unwrap_or_else(|_| "/usr/local/cuda/lib64".to_string())
        .split(':')
        .filter(|s| !s.is_empty())
        .map(String::from)
        .collect();
    let host_cc = env::var("CUDA_HOST_COMPILER").ok();

    // Compile all 7 .cu files concurrently in parallel threads
    let handles: Vec<_> = kernel_files
        .iter()
        .map(|&cu_file| {
            let nvcc = nvcc.clone();
            let out_dir = out_dir.clone();
            let host_cc = host_cc.clone();
            let include_dirs = include_dirs.clone();
            let archs = archs.clone();
            let max_arch = max_arch.clone();
            std::thread::spawn(move || {
                let stem = Path::new(cu_file)
                    .file_stem()
                    .expect("valid kernel filename")
                    .to_string_lossy()
                    .into_owned();
                let obj = out_dir.join(format!("{stem}.o"));

                let mut cmd = Command::new(&nvcc);
                // Determinism contract: do NOT add --use_fast_math! Explicitly pin IEEE rounding flags.
                cmd.arg("-c")
                    .arg(cu_file)
                    .arg("-o")
                    .arg(&obj)
                    .arg("-O3")
                    .arg("--std=c++17")
                    .arg("--expt-relaxed-constexpr")
                    .arg("-lineinfo")
                    .arg("--threads")
                    .arg("0")
                    .arg("--fmad=true")
                    .arg("--ftz=false")
                    .arg("--prec-div=true")
                    .arg("--prec-sqrt=true")
                    .arg("-Xcompiler")
                    .arg("-fPIC")
                    .arg("-Isrc/cuda");

                if let Some(ref ccbin) = host_cc {
                    cmd.arg("-ccbin").arg(ccbin);
                }
                for inc in &include_dirs {
                    cmd.arg(format!("-I{inc}"));
                }
                for arch in &archs {
                    cmd.arg("-gencode")
                        .arg(format!("arch=compute_{arch},code=sm_{arch}"));
                }
                if let Some(ref hi) = max_arch {
                    cmd.arg("-gencode")
                        .arg(format!("arch=compute_{hi},code=compute_{hi}"));
                }

                let status = cmd.status().unwrap_or_else(|e| {
                    panic!("failed to invoke nvcc ({nvcc}) for {cu_file}: {e}")
                });
                assert!(status.success(), "nvcc failed compiling {cu_file}");
                obj
            })
        })
        .collect();

    let mut obj_files = Vec::with_capacity(handles.len());
    for h in handles {
        obj_files.push(h.join().expect("nvcc worker thread panicked"));
    }

    // Remove stale archive before rebuilding libtusk_kernels.a
    let lib_path = out_dir.join("libtusk_kernels.a");
    let _ = std::fs::remove_file(&lib_path);
    let mut ar = Command::new("ar");
    ar.arg("crs").arg(&lib_path);
    for obj in &obj_files {
        ar.arg(obj);
    }
    let status = ar.status().expect("failed to invoke ar");
    assert!(status.success(), "ar failed creating libtusk_kernels.a");

    println!("cargo:rustc-link-search=native={}", out_dir.display());
    for dir in &lib_dirs {
        println!("cargo:rustc-link-search=native={dir}");
    }
    println!("cargo:rustc-link-lib=static=tusk_kernels");
    println!("cargo:rustc-link-lib=dylib=cudart");
    println!("cargo:rustc-link-lib=dylib=cublasLt");
    println!("cargo:rustc-link-lib=dylib=cublas");
    println!("cargo:rustc-link-lib=dylib=stdc++");
}
