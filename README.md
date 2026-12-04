# Tusk

Inference engine built for Base Labs' SystemOne decision model family: **`baselabs/joey-1`** (2B), **`baselabs/elephant-1`** (9B), and **`baselabs/mammoth-1`** (27B).

## Supported models & hardware

| Model | Parameters | Quantized weight VRAM (INT8 / FP8) | Notes |
|---|---|---|---|
| `baselabs/joey-1` | 2B | 2.85 GiB | Fits with GPU embeddings & full 16k context on 12 GB GPUs |
| `baselabs/elephant-1` | 9B | 7.31 GiB (`--cpu-embed`) / 9.20 GiB | Default model |
| `baselabs/mammoth-1` | 27B | 25.95 GiB | Fits on 48 GB+ NVIDIA GPUs and 64–128 GB Strix Halo systems |

| Platform | Arch | Backend | Precisions |
|---|---|---|---|
| NVIDIA Ampere | `sm_86` | CUDA | INT8, BF16 |
| NVIDIA Ada | `sm_89` | CUDA | INT8, FP8, BF16 |
| NVIDIA Blackwell | `sm_120` | CUDA | INT8, FP8, BF16 |
| AMD Strix Halo (RDNA 3.5) | `gfx1151` | ROCm 7 | INT8, BF16 |

CUDA is the default backend. For ROCm, build with `--no-default-features --features rocm` (uses `amdhip64` and `rocblas` via [`rocm-rs`](https://crates.io/crates/rocm-rs)). No metal support is planned because I don't have access to any Mac devices at the moment.

### VRAM budgeting

Tusk pre-allocates a fixed VRAM budget at startup via `--gpu-memory-utilization` / `TUSK_GPU_MEMORY_UTILIZATION` (default `0.90` of total GPU VRAM). Weights and scratch buffers come out of that budget first, and the entire remainder becomes the prefix cache. Lower it to co-locate multiple models on one GPU (e.g. `0.45` each), or on tighter deployments pair it with `--max-branch-tokens` (e.g. `--gpu-memory-utilization 0.70 --max-branch-tokens 1728`, or `--no-vision`).

### GEMM tuning

`tusk tune-gemm` times every INT8/FP8 GEMM variant on your GPU (about 30 s) and caches the fastest
choice per shape in `~/.cache/tusk/` (or `$XDG_CACHE_HOME/tusk/`), keyed by GPU model and driver.
All variants give bit-identical results, so tuning only changes speed. The other commands use the
cached table when one matches and the built-in table otherwise (built-in tables cover `sm_86`, `sm_89`, `sm_120`, and `gfx1151`). Re-run it after a driver or tusk upgrade.

## Quick start

### NVIDIA (CUDA)

```bash
nix develop
cargo build --release
./target/release/tusk serve --host 0.0.0.0 --port 8000
```

The default build is a fatbin for `sm_86`, `sm_89`, and `sm_120`. For a faster single-arch build:

```bash
TUSK_CUDA_ARCHS=86 cargo build --release
```

### AMD (ROCm / Strix Halo)

```bash
nix develop .#rocm
cargo build --release --no-default-features --features rocm
./target/release/tusk serve --model baselabs/elephant-1 --quant int8 --gpu-memory-utilization 0.65 --host 0.0.0.0 --port 8000
```

Outside Nix, set `ROCM_PATH=/opt/rocm` (or colon-separated `ROCM_LIB_DIRS`) and `SKIP_BINDGEN=1` so `rocm-rs` uses its pre-generated bindings and `build.rs` links `amdhip64` and `rocblas` directly. Override the target GPU architecture with `TUSK_ROCM_ARCH` (defaults to `gfx1151`).

### Kernel architecture

All GPU kernels live in `crates/tusk-kernels` and share the model-level implementations (`gdn`, `mlp`, `norm`, `quant`, `rope`, and generic attention) behind a target-primitive seam (`src/arch/`), specializing only tensor-core FlashAttention-2 and fused W8A8 GEMM per hardware target:
- **CUDA:** compiled to PTX by [cuda-oxide](https://github.com/NVIDIA/cuda-rust); `crates/tusk/build.rs` runs `cargo oxide build`, compiles cubins per arch with `ptxas`, and embeds a fatbin.
- **ROCm:** compiled directly to AMDGCN HSACO (`rustc --target amdgcn-amd-amdhsa -Z build-std=core`) with native RDNA 3.5 `v_wmma_f32_16x16x16_bf16` FlashAttention-2 and `v_wmma_i32_16x16x16_iu8` fused W8A8 GEMM; `crates/tusk/build.rs` parses the emitted LLVM IR to generate typed host launch wrappers and static LDS sizing.

Both backends use Rust 1.99.1 with `rust-src`, `rustc-dev`, and `llvm-tools` (pinned in `crates/tusk-kernels/rust-toolchain.toml` and provided by `nix develop` / `nix develop .#rocm`).

### Image and video inputs

Media goes in the request's `media` list and is referenced from the state as `<image:N>` / `<video:N>`, each item once, in order:

```json
{"type": "image", "data": "data:image/png;base64,..."}
{"type": "video", "frames": ["data:image/jpeg;base64,...", {"url": "https://..."}], "fps": 2.0}
```

A video is a list of pre-extracted frames, 2 to 768 of them, all the same size. Each frame is a `data:` URI, a URL or a path, or an object with `data`, `url` or `path`. `fps` sets the timestamps the model sees and defaults to 1.0.

Limits, which apply to every image and every video frame:

- **Size:** at most 32 MiB per image (`--max-image-bytes` / `TUSK_MAX_IMAGE_BYTES`).
- **Dimensions:** at most 8192 pixels on each side.

Remote `http(s)` URLs are **off by default**. Enable them with `--allow-remote-media` (or `TUSK_ALLOW_REMOTE_MEDIA=true`). Even then, tusk only connects to public addresses. It refuses loopback, private-network, link-local and cloud-metadata addresses, checks every redirect the same way, and ignores proxy settings.

## Testing and verification

```bash
cargo test --release -- --test-threads=1                                         # CUDA unit + GPU kernel tests
cargo test --release --no-default-features --features rocm -- --test-threads=1   # ROCm unit + GPU kernel tests
./target/release/tusk verify    # end-to-end cache/batch/slot/vision verification
./target/release/tusk bench     # cold prefill, warm cache scaling, multimodal bench
```

To check parity against the reference implementation:

```bash
uv run scripts/ref_oracle.py --out oracle.json                                   # CUDA, ~19 GiB VRAM
CUDA_VISIBLE_DEVICES= uv run scripts/ref_oracle.py --device cpu --out oracle.json  # or CPU, ~20 GB RAM

tusk verify --oracle oracle.json
```

## Docker deployment

Example `compose.yml` for an RTX 6000 Ada:

```yaml
services:
  elephant-tusk:
    build:
      context: .
      args:
        TUSK_CUDA_ARCHS: "89;120"
    ports:
      - "8000:8000"
    volumes:
      - /path/to/hf-cache:/root/.cache/huggingface:ro
      - /path/to/tusk-cache:/root/.cache/tusk  # GEMM tuning table from `tusk tune-gemm`
    environment:
      - TUSK_MODEL=baselabs/elephant-1
      - TUSK_QUANT=int8
      - TUSK_GPU_MEMORY_UTILIZATION=0.90
      # - TUSK_ALLOW_REMOTE_MEDIA=true  # accept http(s) image URLs (see "Image and video inputs")
      - RUST_LOG=info
    deploy:
      resources:
        reservations:
          devices:
            - driver: nvidia
              device_ids: ["<your-gpu-uuid>"]
              capabilities: [gpu]
```

Tune the GEMMs once into the mounted cache before (or after) starting the service:

```bash
docker compose run --rm elephant-tusk tune-gemm
```
