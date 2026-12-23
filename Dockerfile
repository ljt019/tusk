FROM nvidia/cuda:12.9.0-devel-ubuntu24.04 AS builder

ENV DEBIAN_FRONTEND=noninteractive
RUN apt-get update -qq && apt-get install -y --no-install-recommends \
    curl ca-certificates gnupg lsb-release git \
    libffi-dev libxml2-dev libzstd-dev zlib1g-dev \
    && curl -fsSL https://apt.llvm.org/llvm-snapshot.gpg.key | gpg --dearmor -o /usr/share/keyrings/llvm.gpg \
    && echo "deb [signed-by=/usr/share/keyrings/llvm.gpg] https://apt.llvm.org/noble/ llvm-toolchain-noble-21 main" \
       > /etc/apt/sources.list.d/llvm-21.list \
    && apt-get update -qq \
    && apt-get install -y --no-install-recommends clang-21 llvm-21 lld-21 \
    && rm -rf /var/lib/apt/lists/*

# Install Blood compiler (pure Blood host + zero-fork GPU kernel post-processor).
RUN curl -fsSLO https://github.com/anomalyco/blood/raw/HEAD/tools/install/install.sh \
    && sh install.sh \
    && rm -f install.sh
ENV PATH="/root/.blood:/root/.blood/bin:${PATH}"

ENV BLOOD_CC=/usr/bin/clang-21
ENV TUSK_OPT=/usr/bin/opt-21
ENV TUSK_LLC=/usr/bin/llc-21
ENV TUSK_LLVM_LINK=/usr/bin/llvm-link-21
ENV TUSK_READELF=/usr/bin/llvm-readelf-21
ENV TUSK_LLD=/usr/bin/ld.lld-21
ENV CUDA_HOME=/usr/local/cuda
ENV CUDA_PTXAS=/usr/local/cuda/bin/ptxas
ENV CUDA_FATBINARY=/usr/local/cuda/bin/fatbinary
ENV LIBRARY_PATH=/usr/local/cuda/lib64/stubs:/usr/local/cuda/lib64

WORKDIR /src
COPY workspace.blood package.lock ./
COPY pkg ./pkg

ARG TUSK_CUDA_ARCHS="86;89;120"
ENV TUSK_CUDA_ARCHS=${TUSK_CUDA_ARCHS}

RUN mkdir -p target/release \
    && blood pkg fetch \
    && blood run tusk_gpu_cc.main -- \
         --kernels-dir pkg/tusk_kernels \
         --out-dir target/tusk_gpu_cc/cuda \
         --emit-blood-dir pkg/tusk \
         --emit-namespace tusk \
         --archs "${TUSK_CUDA_ARCHS}" \
    && blood build tusk.main --release -o target/release/tusk

FROM nvidia/cuda:12.9.0-runtime-ubuntu24.04

RUN apt-get update -qq && apt-get install -y --no-install-recommends \
    ca-certificates \
    && rm -rf /var/lib/apt/lists/*

COPY --from=builder /src/target/release/tusk /usr/local/bin/tusk

EXPOSE 8000

ENTRYPOINT ["/usr/local/bin/tusk"]
CMD ["serve", "--host", "0.0.0.0", "--port", "8000"]
