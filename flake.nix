{
  description = "tusk — dedicated Rust GPU inference engine (CUDA & ROCm) for baselabs models";

  inputs = {
    nixpkgs.url = "github:NixOS/nixpkgs/nixpkgs-unstable";
    # cuda-oxide (Rust -> PTX kernels). Keep this rev in step with crates/tusk-kernels/Cargo.toml.
    cuda-rust.url = "github:NVIDIA/cuda-rust/32b93c104dc6e6445a9884f8e16f4862f2da951f?dir=cuda-oxide";
    rust-overlay.follows = "cuda-rust/rust-overlay";
  };

  outputs = { self, nixpkgs, cuda-rust, rust-overlay }:
    let
      system = "x86_64-linux";
      pkgs = import nixpkgs {
        inherit system;
        config.allowUnfree = true;
        overlays = [ (import rust-overlay) ];
      };
      cuda = pkgs.cudaPackages;
      cudaLib = "${cuda.cuda_cudart}/lib:${cuda.libcublas.lib}/lib";
      rocm = pkgs.rocmPackages;
      rocmLib = "${rocm.clr}/lib:${rocm.rocblas}/lib";
      # cuda-oxide's codegen backend links against rustc itself, so the toolchain is pinned to the
      # version it was built for and needs rustc-dev; llvm-tools provides llc / rust-lld.
      rustToolchain = pkgs.rust-bin.stable."1.99.1".default.override {
        extensions = [ "rust-src" "rustc-dev" "llvm-tools" "clippy" "rustfmt" ];
      };
      cargoOxide = cuda-rust.packages.${system}.cargo-oxide;
      # One toolkit-shaped root (bin/, include/, lib/, nvvm/libdevice) for cuda-oxide's discovery.
      cudaRoot = pkgs.symlinkJoin {
        name = "tusk-cuda-root";
        paths = [
          cuda.cuda_nvcc
          cuda.cuda_cudart
          cuda.cuda_crt
          cuda.cccl
          cuda.libnvvm
          cuda.libnvjitlink
          cuda.libcublas.lib
          cuda.libcublas.include
        ];
      };
    in
    {
      devShells.${system} = {
        default = pkgs.mkShell {
        name = "tusk-cuda-dev";

        nativeBuildInputs = [
          cuda.cuda_nvcc
          pkgs.pkg-config
          pkgs.git
          rustToolchain
          cargoOxide
        ];

        buildInputs = [
          cuda.cuda_cudart
          cuda.libcublas.lib
          pkgs.openssl
          # Needed to build cuda-oxide's codegen backend on first use.
          pkgs.libffi
          pkgs.libxml2
          pkgs.zstd
          pkgs.zlib
        ];

        CUDA_PTXAS = "${cuda.cuda_nvcc}/bin/ptxas";
        CUDA_FATBINARY = "${cuda.cuda_nvcc}/bin/fatbinary";
        CUDA_HOME = "${cudaRoot}";
        # cuda-oxide's backend uses unstable rustc internals.
        RUSTC_BOOTSTRAP = "1";
        # Default to all three target architectures; override locally with e.g. TUSK_CUDA_ARCHS=86 for fast builds.
        TUSK_CUDA_ARCHS = "86;89;120";

        shellHook = ''
          export LD_LIBRARY_PATH="/run/opengl-driver/lib:${cudaLib}:${pkgs.stdenv.cc.cc.lib}/lib''${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
          echo "tusk devShell ready | ptxas: $(ptxas --version | tail -n1) | rustc: $(rustc --version)"
        '';
        };

        rocm = pkgs.mkShell {
        name = "tusk-rocm-dev";

        nativeBuildInputs = [
          pkgs.pkg-config
          pkgs.git
          rustToolchain
          rocm.rocminfo
        ];

        buildInputs = [
          rocm.clr
          rocm.rocblas
          pkgs.openssl
          pkgs.zstd
          pkgs.zlib
        ];

        # Use rocm-rs's pre-generated bindings; tusk's build.rs links amdhip64 + rocblas directly.
        SKIP_BINDGEN = "1";
        ROCM_PATH = "${rocm.clr}";
        ROCM_LIB_DIRS = rocmLib;
        # Required by crates/tusk-kernels (`-Z build-std=core` for amdgcn-amd-amdhsa).
        RUSTC_BOOTSTRAP = "1";
        TUSK_ROCM_ARCH = "gfx1151";

        shellHook = ''
          export LD_LIBRARY_PATH="${rocmLib}:${pkgs.stdenv.cc.cc.lib}/lib''${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
          echo "tusk ROCm devShell ready | arch: $TUSK_ROCM_ARCH | rustc: $(rustc --version)"
        '';
        };
      };
    };
}
