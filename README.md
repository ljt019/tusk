# Tusk

100% pure [Blood](https://github.com/anomalyco/blood) GPU inference engine — host runtime, CUDA/cuBLASLt driver, zero-fork GPU kernel compiler, and all 92 CUDA + 68 ROCm GPU kernels — built for Base Labs' SystemOne decision model family: **`baselabs/joey-1`** (2B), **`baselabs/elephant-1`** (9B), and **`baselabs/mammoth-1`** (27B).

Zero C/C++ shims, zero `std.Unsafe`, zero Blood compiler fork, and bit-exact (`0.000e+00`) determinism across prefix caching, ragged multi-branch suffix batching, ragged multi-prefix prefill, and multimodal ViT vision inputs.

## Supported models & hardware

| Model | Parameters | Quantized weight VRAM (INT8 / FP8) | Notes |
|---|---|---|---|
| `baselabs/joey-1` | 2B | 2.85 GiB | Fits with GPU embeddings & full 16k context on 12 GB GPUs |
| `baselabs/elephant-1` | 9B | 7.31 GiB (`--cpu-embed`) / 9.20 GiB | Default model |
| `baselabs/mammoth-1` | 27B | 25.95 GiB | Fits on 48 GB+ NVIDIA GPUs and 64–128 GB Strix Halo systems |

| Platform | Arch | Kernel target | Precisions |
|---|---|---|---|
| NVIDIA Ampere | `sm_86` | CUDA fatbin (PTX 7.8) | INT8, BF16 |
| NVIDIA Ada | `sm_89` | CUDA fatbin (PTX 8.4) | INT8, FP8, BF16 |
| NVIDIA Blackwell | `sm_120` | CUDA fatbin (PTX 8.4) | INT8, FP8, BF16 |
| AMD Strix Halo (RDNA 3.5) | `gfx1151` | AMDGCN HSACO (ROCm 7) | INT8, BF16 |

## Pure-Blood architecture

The workspace consists of four packages under `pkg/`:

- **`pkg/tusk_gpu`**: Pure-Blood CUDA, cuBLAS, and cuBLASLt host driver via `extern service CudaSys` (direct FFI to `libcuda`, `libcublas`, `libcublasLt` — no C wrapper code, no `std.Unsafe`). Manages device contexts, streams, sealed VRAM budgets, pinned host DMA buffers, pointer tables, and deterministic cuBLASLt GEMM plans.
- **`pkg/tusk_gpu_cc`**: Zero-fork pure-Blood GPU compiler. Invokes `blood build tusk_kernels.main --emit ir`, rewrites Blood's LLVM IR shards to `nvptx64-nvidia-cuda` or `amdgcn-amd-amdhsa` (lowering `GpuDev` ops, per-kernel `addrspace(3)` shared memory, `launch_bounds`, `unroll()`, and `libdevice.10.bc`), runs LLVM 21 `opt`/`llc` (with `-fp-contract=fast`) + `ptxas`/`fatbinary` (CUDA) or `ld.lld` (ROCm), verifies 0 register spills, and emits typed host launchers (`pkg/tusk/kernels_gen.blood`) + embedded fatbin (`pkg/tusk/fatbin_data.blood`).
- **`pkg/tusk_kernels`**: All 92 CUDA (`sm_86`, `sm_89`, `sm_120`) and 68 ROCm (`gfx1151`) GPU kernels written in pure Blood — Gated DeltaNet (GDN) recurrence & causal conv1d, Tensor Core (`mma.sync` / `v_wmma`) FlashAttention-2 and ViT bidirectional attention, fused W8A8 INT8/FP8 GEMM (36 CUDA + 14 ROCm tile configs), zero-centered RMSNorm, fused Hadamard + dynamic quantization, 3D M-RoPE, SwiGLU, and FP32 slot readout — all compiling with **0 register spills** across every target.
- **`pkg/tusk`**: Inference engine (`ElephantEngine`), safetensors weight loader with parallel CPU `lm_head` allowed-token mass, prefix slab pool with pin-safe LRU eviction, byte-level BPE tokenizer, image/video media processor (with SSRF-protected remote fetching), continuous-batching scheduler (`BatchScheduler`), multithreaded HTTP server (`/v1/systemone`, `/v1/models`, `/health`, `/metrics`), built-in `verify` / `bench` / `tune-gemm` suites, and CLI.

## Quick start

### Prerequisites

- [Blood](https://github.com/anomalyco/blood) (`0.0.19`) on `PATH`
- Nix with flakes (`nix develop` provides LLVM 21 `clang`/`opt`/`llc`/`ld.lld` and CUDA `ptxas`/`fatbinary`/`libdevice`/`libcublas`), or equivalent system LLVM 21 + CUDA toolkit

### Build & run (NVIDIA CUDA)

```bash
nix develop
blood pkg fetch
mkdir -p target/release
blood build tusk.main --release -o target/release/tusk
./target/release/tusk serve --host 0.0.0.0 --port 8000
```

To recompile the GPU kernels (defaults to `sm_86;89;120`; pass `--archs 89` for a single-arch build, or `--target rocm --arch gfx1151` for Strix Halo):

```bash
blood run tusk_gpu_cc.main -- \
  --kernels-dir pkg/tusk_kernels \
  --out-dir target/tusk_gpu_cc/cuda \
  --emit-blood-dir pkg/tusk \
  --emit-namespace tusk \
  --archs "86;89;120"
```

### VRAM budgeting

Tusk pre-allocates a fixed VRAM budget at startup via `--gpu-memory-utilization` / `TUSK_GPU_MEMORY_UTILIZATION` (default `0.90` of total GPU VRAM) and seals the GPU runtime afterward so serving requests never allocate VRAM. Weights and scratch buffers come out of that budget first, and the remainder becomes the prefix cache slab. Lower it to co-locate multiple models on one GPU (e.g. `0.45` each), or on desktop GPUs sharing VRAM with a compositor pair it with `--max-branch-tokens` (e.g. `--gpu-memory-utilization 0.76 --max-branch-tokens 4096`).

### GEMM tuning

`tusk tune-gemm` times every INT8/FP8 GEMM variant on your GPU and caches the fastest choice per shape in `~/.cache/tusk/` (or `$XDG_CACHE_HOME/tusk/`), keyed by GPU model, SM architecture, driver version, and tusk version. All variants compute bit-identical results, so tuning changes only throughput. Other commands load a matching cached table automatically and fall back to the built-in table otherwise.

### Image and video inputs

Media goes in the request's `media` list and is referenced from `state` as `<image:N>` / `<video:N>`, each item once, in order:

```json
{"type": "image", "data": "data:image/png;base64,..."}
{"type": "video", "frames": ["data:image/jpeg;base64,...", {"url": "https://..."}], "fps": 2.0}
```

A video is 2 to 768 pre-extracted frames of identical dimensions (`fps` defaults to `1.0`). Limits per image/frame: at most 32 MiB (`--max-image-bytes` / `TUSK_MAX_IMAGE_BYTES`) and 8192 px per side. Remote `http(s)` URLs are **off by default** (`--allow-remote-media` / `TUSK_ALLOW_REMOTE_MEDIA=true`) and refuse loopback, private, link-local, and cloud-metadata addresses (including across redirects).

## Testing, verification & benchmarks

```bash
# Workspace typecheck, lint, GPU compiler tests (verifies 0 spills on sm_86/89/120 & gfx1151), and full test suite
blood check
blood test pkg/tusk_gpu_cc
blood test pkg/tusk_gpu
blood test pkg/tusk --release

# End-to-end correctness & benchmarks against baselabs/elephant-1
./target/release/tusk verify
./target/release/tusk bench
```

To check parity against the PyTorch reference oracle:

```bash
uv run scripts/ref_oracle.py --out oracle.json
./target/release/tusk verify --oracle oracle.json
```

### Measured RTX 3060 (`sm_86`, 28 SMs) results on `baselabs/elephant-1` (INT8 W8A8)

- **Model load**: ~3.7 s (`7.310 GiB` weights, 200 quantized decoder linears + 27-block ViT)
- **Determinism (`tusk verify`)**: `0.000e+00` max `|Δlogit|` across cold vs. warm prefix cache, packed (`B=3`) vs. solo (`B=1`) ragged suffix branches, ragged multi-prefix (`3`) vs. solo (`1`) prefill, and multimodal `224×224` ViT + 3D M-RoPE (`4/4` checks passed)
- **Cold prefill + 1 question (`tusk bench`)**: `178+63 tok` → `102.05 ms` (`2,362 tok/s`), `629+63 tok` → `253.56 ms` (`2,729 tok/s`), `2105+63 tok` → `811.63 ms` (`2,671 tok/s`)
- **Warm prefix cache (`629 tok` HIT) ragged multi-question scaling**: `1Q` `35.19 ms` (`28.4 Q/s`), `4Q` `92.00 ms` (`43.5 Q/s`), `8Q` `162.08 ms` (`49.4 Q/s`), `16Q` `309.89 ms` (`51.6 Q/s`)
- **Multimodal (`512×512` PNG, `329` prefix tok)**: `206.96 ms` cold, `33.90 ms` warm-cache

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
