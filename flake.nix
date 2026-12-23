{
  description = "tusk — pure Blood GPU inference engine (CUDA & ROCm) for baselabs models";

  inputs = {
    nixpkgs.url = "github:NixOS/nixpkgs/nixpkgs-unstable";
  };

  outputs = { self, nixpkgs }:
    let
      system = "x86_64-linux";
      pkgs = import nixpkgs {
        inherit system;
        config.allowUnfree = true;
      };
      llvm = pkgs.llvmPackages;
      cuda = pkgs.cudaPackages;
      cudaLib = "${cuda.cuda_cudart}/lib:${cuda.libcublas.lib}/lib";
      rocm = pkgs.rocmPackages;
      rocmLib = "${rocm.clr}/lib:${rocm.rocblas}/lib";
      cudaRoot = pkgs.symlinkJoin {
        name = "tusk-cuda-root";
        paths = [
          cuda.cuda_nvcc
          cuda.cuda_cudart
          cuda.libnvvm
          cuda.libcublas.lib
          cuda.libcublas.include
        ];
      };
    in
    {
      devShells.${system} = {
        default = pkgs.mkShell {
          name = "tusk-blood-cuda-dev";

          nativeBuildInputs = [
            llvm.clang
            llvm.llvm
            llvm.lld
            cuda.cuda_nvcc
            pkgs.pkg-config
            pkgs.git
          ];

          buildInputs = [
            cuda.cuda_cudart
            cuda.libcublas.lib
            llvm.libllvm
            pkgs.zlib
            pkgs.zstd
          ];

          BLOOD_CC = "${llvm.clang}/bin/clang";
          TUSK_OPT = "${llvm.llvm}/bin/opt";
          TUSK_LLC = "${llvm.llvm}/bin/llc";
          TUSK_LLD = "${llvm.lld}/bin/ld.lld";
          CUDA_PTXAS = "${cuda.cuda_nvcc}/bin/ptxas";
          CUDA_FATBINARY = "${cuda.cuda_nvcc}/bin/fatbinary";
          CUDA_HOME = "${cudaRoot}";
          # Default to all three target architectures; override locally with e.g. TUSK_CUDA_ARCHS=86 for fast builds.
          TUSK_CUDA_ARCHS = "86;89;120";

          shellHook = ''
            export PATH="$HOME/.blood:$HOME/.local/bin:$PATH"
            export LIBRARY_PATH="/run/opengl-driver/lib:${cudaLib}''${LIBRARY_PATH:+:$LIBRARY_PATH}"
            export NIX_LDFLAGS="-L/run/opengl-driver/lib -L${cuda.cuda_cudart}/lib -L${cuda.libcublas.lib}/lib -rpath /run/opengl-driver/lib -rpath ${cuda.cuda_cudart}/lib -rpath ${cuda.libcublas.lib}/lib ''${NIX_LDFLAGS:-}"
            export LD_LIBRARY_PATH="/run/opengl-driver/lib:${cudaLib}:${llvm.libllvm.lib}/lib:${pkgs.stdenv.cc.cc.lib}/lib''${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
            echo "tusk Blood CUDA devShell ready | blood: $(blood --version 2>/dev/null || echo 'not installed') | clang: $(clang --version | head -n1) | ptxas: $(ptxas --version | tail -n1)"
          '';
        };

        rocm = pkgs.mkShell {
          name = "tusk-blood-rocm-dev";

          nativeBuildInputs = [
            llvm.clang
            llvm.llvm
            llvm.lld
            pkgs.pkg-config
            pkgs.git
            rocm.rocminfo
          ];

          buildInputs = [
            rocm.clr
            rocm.rocblas
            llvm.libllvm
            pkgs.zlib
            pkgs.zstd
          ];

          BLOOD_CC = "${llvm.clang}/bin/clang";
          TUSK_OPT = "${llvm.llvm}/bin/opt";
          TUSK_LLC = "${llvm.llvm}/bin/llc";
          TUSK_LLD = "${llvm.lld}/bin/ld.lld";
          ROCM_PATH = "${rocm.clr}";
          ROCM_LIB_DIRS = rocmLib;
          TUSK_ROCM_ARCH = "gfx1151";

          shellHook = ''
            export PATH="$HOME/.blood:$HOME/.local/bin:$PATH"
            export LD_LIBRARY_PATH="${rocmLib}:${llvm.libllvm.lib}/lib:${pkgs.stdenv.cc.cc.lib}/lib''${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
            echo "tusk Blood ROCm devShell ready | blood: $(blood --version 2>/dev/null || echo 'not installed') | arch: $TUSK_ROCM_ARCH | clang: $(clang --version | head -n1)"
          '';
        };
      };
    };
}
