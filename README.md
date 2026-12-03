# Tusk

Inference engine built for a single model: **`baselabs/elephant-1`**.

## Supported hardware

| GPU | Quantization | Resident VRAM |
|---|---|---|
| RTX 3060 (12 GB) | INT8 | 7.31 GiB |
| RTX 6000 Ada (48 GB) | INT8 or FP8 | ~9.21 GiB |
| RTX PRO 6000 Blackwell (96 GB) | INT8 or FP8 | TBD |

No other platforms are supported yet. Strix Halo support is planned.

### GEMM tuning

`tusk tune-gemm` times every INT8/FP8 GEMM variant on your GPU (about 30 s) and caches the fastest
choice per shape in `~/.cache/tusk/` (or `$XDG_CACHE_HOME/tusk/`), keyed by GPU model and driver.
All variants give bit-identical results, so tuning only changes speed. The other commands use the
cached table when one matches and the built-in table otherwise. Re-run it after a driver or tusk
upgrade.

## Quick start

```bash
nix develop
cargo build --release
./target/release/tusk serve --host 0.0.0.0 --port 8000
```

The default build is a fatbin for `sm_86`, `sm_89`, and `sm_120`. For a faster single-arch build:

```bash
TUSK_CUDA_ARCHS=86 cargo build --release
```

The GPU kernels are written in Rust too. They live in `crates/tusk-kernels` and are compiled to PTX by [cuda-oxide](https://github.com/NVIDIA/cuda-rust); `crates/tusk/build.rs` runs `cargo oxide build`, turns the PTX into a cubin per arch with `ptxas`, and embeds the fatbin. The kernels need Rust 1.99.1 with `rustc-dev` and `llvm-tools` (pinned in `crates/tusk-kernels/rust-toolchain.toml`; the server crate itself builds on any recent stable) and `cargo-oxide`; `nix develop` provides all of it. Without Nix:

```bash
cargo install --locked --git https://github.com/NVIDIA/cuda-rust.git \
  --rev 32b93c104dc6e6445a9884f8e16f4862f2da951f cargo-oxide
export RUSTC_BOOTSTRAP=1 CUDA_HOME=/usr/local/cuda   # toolkit with ptxas, fatbinary, libdevice
```

The first build also compiles cuda-oxide's codegen backend (a few minutes, cached in `~/.cargo/cuda-oxide`).

### Image and video inputs

Media goes in the request's `media` list and is referenced from the state as `<image:N>` / `<video:N>`, each item once, in order:

```json
{"type": "image", "data": "data:image/png;base64,..."}
{"type": "video", "frames": ["data:image/jpeg;base64,...", {"url": "https://..."}], "fps": 2.0}
```

A video is a list of pre-extracted frames, 2 to 768 of them, all the same size. Each frame is a `data:` URI, a URL or a path, or an object with `data`, `url` or `path`. `fps` sets the timestamps the model sees and defaults to 1.0. Frames and images are processed exactly as transformers' Qwen3-VL processors do: the same resize and pixel values, the same per-frame token budget, and the same `<t seconds>` timestamps.

Limits, which apply to every image and every video frame:

- **Size:** at most 32 MiB per image (`--max-image-bytes` / `TUSK_MAX_IMAGE_BYTES`).
- **Dimensions:** at most 8192 pixels on each side.

Remote `http(s)` URLs are **off by default**. Enable them with `--allow-remote-media` (or `TUSK_ALLOW_REMOTE_MEDIA=true`). Even then, tusk only connects to public addresses. It refuses loopback, private-network, link-local and cloud-metadata addresses, checks every redirect the same way, and ignores proxy settings.

## Testing and verification

```bash
cargo test                      # unit + CUDA GPU kernel tests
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
      - TUSK_PREFIX_CACHE_MB=8192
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
