use std::env;
use std::path::{Path, PathBuf};
use std::process::Command;

// Builds tusk's GPU kernels (crates/tusk-kernels, Rust compiled to PTX by cuda-oxide) into a
// fatbin that src/cuda/launch.rs embeds.

fn main() {
    println!("cargo:rerun-if-changed=build.rs");
    println!("cargo:rerun-if-env-changed=TUSK_CUDA_ARCHS");
    // The CUDA driver, cuBLAS and cuBLASLt are loaded at run time by cudarc; nothing to link.
    build_rust_kernels();
}

/// Compiles the Rust kernel crate (crates/tusk-kernels) to PTX with cuda-oxide, then to a cubin per arch in
/// `TUSK_CUDA_ARCHS` with `ptxas`, and packs them (plus PTX for newer GPUs) into
/// `$OUT_DIR/tusk_kernels.fatbin`, which src/cuda/launch.rs embeds and loads at startup.
///
/// Two PTX builds: sm_86 for Ampere, and sm_89 with the `fp8` feature (FP8 conversions and
/// tensor-core MMAs) for Ada and newer (native sm_120 PTX measured no faster on Blackwell); the
/// newest PTX is also embedded for JIT on future GPUs.
fn build_rust_kernels() {
    let manifest_dir = PathBuf::from(env::var("CARGO_MANIFEST_DIR").unwrap());
    let kernels_dir = manifest_dir.join("../tusk-kernels");
    println!("cargo:rerun-if-changed=../tusk-kernels/src");
    println!("cargo:rerun-if-changed=../tusk-kernels/Cargo.toml");
    println!("cargo:rerun-if-changed=../tusk-kernels/Cargo.lock");
    println!("cargo:rerun-if-env-changed=CUDA_PTXAS");
    println!("cargo:rerun-if-env-changed=CUDA_FATBINARY");

    let out_dir = PathBuf::from(env::var("OUT_DIR").unwrap());
    let archs: Vec<u32> = env::var("TUSK_CUDA_ARCHS")
        .unwrap_or_else(|_| "86;89;120".to_string())
        .split([';', ',', ' '])
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(|s| {
            s.trim_start_matches("sm_")
                .parse()
                .expect("TUSK_CUDA_ARCHS: bad arch")
        })
        .collect();
    assert!(
        !archs.is_empty(),
        "TUSK_CUDA_ARCHS must name at least one arch"
    );

    // Which PTX builds are needed: sm_86 for Ampere, sm_89+fp8 for Ada and newer.
    // The PTX target used for each cubin arch.
    let ptx_target = |arch: u32| match arch {
        ..89 => 86,
        _ => 89,
    };
    let mut targets: Vec<u32> = archs.iter().map(|&a| ptx_target(a)).collect();
    targets.sort_unstable();
    targets.dedup();
    let ptx_for = |ptx_arch: u32| -> PathBuf {
        let ptx_dir = out_dir.join(format!("ptx_sm{ptx_arch}"));
        std::fs::create_dir_all(&ptx_dir).unwrap();
        let mut cmd = Command::new(env::var("CARGO_OXIDE").unwrap_or_else(|_| "cargo".into()));
        if env::var("CARGO_OXIDE").is_err() {
            cmd.arg("oxide");
        }
        cmd.arg("build").arg("--arch").arg(format!("sm_{ptx_arch}"));
        if ptx_arch >= 89 {
            cmd.arg("--features").arg("fp8");
        }
        cmd.current_dir(&kernels_dir);
        // Run the inner build as if from a shell: drop everything cargo set for this build script,
        // and rustup's RUSTUP_TOOLCHAIN so the kernel crate's own rust-toolchain.toml (the exact
        // compiler cuda-oxide's backend needs) applies instead of the host build's toolchain.
        for (k, _) in env::vars_os() {
            let k = k.to_string_lossy();
            let keep =
                k == "CARGO_HOME" || k.starts_with("CARGO_NET") || k.starts_with("CARGO_HTTP");
            let cargo_set = k.starts_with("CARGO")
                || k.starts_with("RUSTC")
                || k.starts_with("RUSTDOC")
                || k.starts_with("DEP_")
                || k == "RUSTFLAGS"
                || k == "OUT_DIR"
                || k == "TARGET"
                || k == "HOST"
                || k == "NUM_JOBS"
                || k == "OPT_LEVEL"
                || k == "DEBUG"
                || k == "PROFILE"
                || k == "RUSTUP_TOOLCHAIN";
            if cargo_set && !keep {
                cmd.env_remove(&*k);
            }
        }
        cmd.env(
            "CARGO_TARGET_DIR",
            out_dir.join(format!("kernels-target-sm{ptx_arch}")),
        );
        cmd.env("CUDA_OXIDE_PTX_DIR", &ptx_dir);
        let status = cmd.status().unwrap_or_else(|e| {
            panic!("failed to run `cargo oxide` ({e}); the Rust kernels need cuda-oxide's cargo-oxide, see flake.nix")
        });
        assert!(
            status.success(),
            "cargo oxide build failed for sm_{ptx_arch}"
        );
        let ptx = ptx_dir.join("tusk_kernels.ptx");
        assert!(ptx.exists(), "cargo oxide produced no {}", ptx.display());
        if ptx_arch >= 89 {
            // FP8 `mma.sync ... e4m3` (inline PTX in ../tusk-kernels/src/gemm_w8a8.rs) needs PTX ISA 8.4,
            // but cuda-oxide only raises the ISA floor for instructions it recognises. PTX is
            // forward compatible, so raising the declared version is safe.
            raise_ptx_version(&ptx, (8, 4));
        }
        ptx
    };
    let ptxs: std::collections::BTreeMap<u32, PathBuf> =
        targets.iter().map(|&t| (t, ptx_for(t))).collect();

    let tool = |var: &str, name: &str| -> String {
        env::var(var).unwrap_or_else(|_| {
            // In $CUDA_HOME/bin when set, else on PATH.
            env::var("CUDA_HOME")
                .ok()
                .map(|home| Path::new(&home).join("bin").join(name))
                .filter(|p| p.exists())
                .map(|p| p.to_string_lossy().into_owned())
                .unwrap_or_else(|| name.to_string())
        })
    };
    let ptxas = tool("CUDA_PTXAS", "ptxas");
    let fatbinary = tool("CUDA_FATBINARY", "fatbinary");

    let mut images = Vec::new();
    for &arch in &archs {
        let ptx = &ptxs[&ptx_target(arch)];
        let cubin = out_dir.join(format!("tusk_kernels_sm{arch}.cubin"));
        let status = Command::new(&ptxas)
            .arg(format!("-arch=sm_{arch}"))
            .arg("-O3")
            .arg(ptx)
            .arg("-o")
            .arg(&cubin)
            .status()
            .unwrap_or_else(|e| panic!("failed to run ptxas ({ptxas}): {e}"));
        assert!(status.success(), "ptxas failed for sm_{arch}");
        images.push(format!(
            "--image3=kind=elf,sm={arch},file={}",
            cubin.display()
        ));
    }
    let (ptx_arch, ptx) = ptxs.iter().next_back().unwrap();
    images.push(format!(
        "--image3=kind=ptx,sm={ptx_arch},file={}",
        ptx.display()
    ));
    let fatbin = out_dir.join("tusk_kernels.fatbin");
    let status = Command::new(&fatbinary)
        .arg("-64")
        .arg(format!("--create={}", fatbin.display()))
        .args(&images)
        .status()
        .unwrap_or_else(|e| panic!("failed to run fatbinary ({fatbinary}): {e}"));
    assert!(status.success(), "fatbinary failed");
}

/// Rewrites the `.version` directive of a PTX file to at least `min`.
fn raise_ptx_version(ptx: &Path, min: (u32, u32)) {
    let text = std::fs::read_to_string(ptx).unwrap();
    let mut out = String::with_capacity(text.len() + 8);
    let mut done = false;
    for line in text.lines() {
        if !done && let Some(v) = line.trim().strip_prefix(".version ") {
            let (maj, min_) = v.trim().split_once('.').expect("PTX .version");
            let cur = (maj.parse::<u32>().unwrap(), min_.parse::<u32>().unwrap());
            let ver = cur.max(min);
            out.push_str(&format!(".version {}.{}\n", ver.0, ver.1));
            done = true;
            continue;
        }
        out.push_str(line);
        out.push('\n');
    }
    assert!(done, "no .version directive in {}", ptx.display());
    std::fs::write(ptx, out).unwrap();
}
