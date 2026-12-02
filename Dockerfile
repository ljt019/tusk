FROM nvidia/cuda:12.9.0-devel-ubuntu24.04 AS builder

ENV DEBIAN_FRONTEND=noninteractive
RUN apt-get update -qq && apt-get install -y --no-install-recommends \
    build-essential curl ca-certificates pkg-config libssl-dev git \
    && rm -rf /var/lib/apt/lists/*

RUN curl --proto '=https' --tlsv1.2 -sSf https://sh.rustup.rs | sh -s -- -y --default-toolchain stable
ENV PATH="/root/.cargo/bin:${PATH}"

WORKDIR /src
COPY Cargo.toml Cargo.lock* build.rs ./
COPY src ./src

ARG TUSK_CUDA_ARCHS="86;89;120"
ENV TUSK_CUDA_ARCHS=${TUSK_CUDA_ARCHS}
ENV CUDA_NVCC=/usr/local/cuda/bin/nvcc
ENV CUDA_INCLUDE_DIRS=/usr/local/cuda/include
ENV CUDA_LIB_DIRS=/usr/local/cuda/lib64

RUN if [ -f Cargo.lock ]; then cargo build --release --locked; else cargo build --release; fi

FROM nvidia/cuda:12.9.0-runtime-ubuntu24.04

RUN apt-get update -qq && apt-get install -y --no-install-recommends \
    ca-certificates libcublas-12-9 \
    && rm -rf /var/lib/apt/lists/*

COPY --from=builder /src/target/release/tusk /usr/local/bin/tusk

ENV RUST_LOG=info
EXPOSE 8000

ENTRYPOINT ["/usr/local/bin/tusk"]
CMD ["serve", "--host", "0.0.0.0", "--port", "8000"]
