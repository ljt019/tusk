# Tusk

Inference engine built for a single model: **`baselabs/elephant-1`**.

## Supported hardware

| GPU | Quantization | Resident VRAM |
|---|---|---|
| RTX 3060 (12 GB) | INT8 | 7.31 GiB |
| RTX 6000 Ada (48 GB) | FP8 | ~9.21 GiB |
| RTX PRO 6000 Blackwell (96 GB) | FP8 | TBD |

No other platforms are supported yet. Strix Halo support is planned.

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

### Image inputs

Images can be sent as base64 (`data`) or a `data:` URI. Limits:

- **Size:** at most 32 MiB per image (`--max-image-bytes` / `TUSK_MAX_IMAGE_BYTES`).
- **Dimensions:** at most 8192 pixels on each side.

Remote `http(s)` image URLs are **off by default**. Enable them with `--allow-remote-media` (or `TUSK_ALLOW_REMOTE_MEDIA=true`). Even then, tusk only connects to public addresses. It refuses loopback, private-network, link-local and cloud-metadata addresses, checks every redirect the same way, and ignores proxy settings.

## Testing and verification

```bash
cargo test                      # 16 unit + CUDA GPU kernel tests
./target/release/tusk verify    # end-to-end cache/batch/slot/vision verification
./target/release/tusk bench     # cold prefill, warm cache scaling, multimodal bench
```

To check parity against the reference implementation (qev's text engine, unquantized, with the block-bidirectional attention the checkpoint was trained with):

```bash
uv run scripts/ref_oracle.py --out oracle.json                                   # CUDA, ~19 GiB VRAM
CUDA_VISIBLE_DEVICES= uv run scripts/ref_oracle.py --device cpu --out oracle.json  # or CPU, ~20 GB RAM

tusk verify --oracle oracle.json
```

The oracle is text-only and unquantized. qev's multimodal engine, which is also its only FP8 path, uses a plain causal mask, so it is not a valid reference. tusk's quantized modes are checked against the unquantized truth within tolerance.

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
    environment:
      - TUSK_MODEL=baselabs/elephant-1
      - TUSK_QUANT=auto   
      - TUSK_PREFIX_CACHE_MB=8192
      # - TUSK_ALLOW_REMOTE_MEDIA=true  # accept http(s) image URLs (see "Image inputs")
      - RUST_LOG=info
    deploy:
      resources:
        reservations:
          devices:
            - driver: nvidia
              device_ids: ["<your-gpu-uuid>"]
              capabilities: [gpu]
```
