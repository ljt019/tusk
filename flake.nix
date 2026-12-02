{
  description = "tusk — dedicated Rust + CUDA inference engine for baselabs/elephant-1";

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
      cuda = pkgs.cudaPackages;
      cudaCC = cuda.backendStdenv.cc;
      cudaInclude = "${cuda.cuda_cudart}/include:${cuda.libcublas.include}/include:${cuda.cccl}/include:${cuda.cuda_nvcc}/include";
      cudaLib = "${cuda.cuda_cudart}/lib:${cuda.libcublas.lib}/lib";
    in
    {
      devShells.${system}.default = pkgs.mkShell {
        name = "tusk-cuda-dev";

        nativeBuildInputs = [
          cuda.cuda_nvcc
          cudaCC
          pkgs.pkg-config
          pkgs.git
          pkgs.rustc
          pkgs.cargo
          pkgs.rustfmt
          pkgs.clippy
        ];

        buildInputs = [
          cuda.cuda_cudart
          cuda.libcublas.include
          cuda.libcublas.lib
          cuda.cccl
          pkgs.openssl
        ];

        CUDA_NVCC = "${cuda.cuda_nvcc}/bin/nvcc";
        CUDA_HOST_COMPILER = "${cudaCC}/bin/g++";
        CUDA_INCLUDE_DIRS = cudaInclude;
        CUDA_LIB_DIRS = cudaLib;
        # Default to all three target architectures; override locally with e.g. TUSK_CUDA_ARCHS=86 for fast builds.
        TUSK_CUDA_ARCHS = "86;89;120";

        shellHook = ''
          export LD_LIBRARY_PATH="/run/opengl-driver/lib:${cudaLib}:${pkgs.stdenv.cc.cc.lib}/lib''${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
          export LIBRARY_PATH="${cudaLib}''${LIBRARY_PATH:+:$LIBRARY_PATH}"
          export CPATH="${cudaInclude}''${CPATH:+:$CPATH}"
          echo "tusk devShell ready | nvcc: $(nvcc --version | tail -n1) | rustc: $(rustc --version)"
        '';
      };
    };
}
