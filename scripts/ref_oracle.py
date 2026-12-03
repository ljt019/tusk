# /// script
# requires-python = ">=3.10,<3.14"
# # Versions pinned to elephant-1's constraints.txt (torch follows its reference image,
# # pytorch/pytorch:2.8.0-cuda12.8). qev itself is not on PyPI; see ensure_qev() below.
# dependencies = [
#   "torch==2.8.0",
#   "torchvision==0.23.0",
#   "transformers==5.19.0",
#   "accelerate==1.15.0",
#   "safetensors==0.8.0",
#   "huggingface_hub==2.2.0",
#   "flash-linear-attention==0.5.2",
#   "pillow==11.0.0",
#   "pydantic==2.14.1",
#   "jinja2>=3.1",
# ]
# ///
"""
Ground-truth oracle generator for `tusk verify --oracle <out.json>`.

Runs elephant-1 through qev's text engine (`qev.engine.DecisionEngine`) unquantized, with the
block-bidirectional full-attention mask the checkpoint declares and was trained with, and an
fp32 LM-head slot readout. Writes `expected_slot_logits` and `expected_answers` per case.

Two things this deliberately avoids, because both silently produce a *causal* reference:
- `qev.mm_engine.MMDecisionEngine` (qev's multimodal/production engine) builds its own plain causal
  mask; the model's serve.patch only taught `DecisionEngine` the block mask. So the oracle is
  text-only: no qev engine applies the trained mask to image requests.
- `DecisionEngine` given a Hub ID instead of a local path ignores the checkpoint's attention
  setting and falls back to causal. The script resolves the model to a local snapshot and
  aborts unless block-bidirectional attention is active.
qev's FP8 mode exists only in MMDecisionEngine, so there is no quantized oracle: compare tusk's
quantized modes against this unquantized truth with a tolerance.

Usage (needs `uv` and `git`):
    uv run scripts/ref_oracle.py --out oracle.json                 # CUDA GPU (~19 GiB VRAM)
    CUDA_VISIBLE_DEVICES= uv run scripts/ref_oracle.py --device cpu --out oracle.json
                                                                   # CPU (~20 GB RAM)
    uv run scripts/ref_oracle.py --cases corpus.json --out oracle.json
                                                                   # requests from a file

`qev` is the serving runtime elephant-1 was evaluated with: OneJev at a pinned commit with the
model's `serve.patch` applied (what the model's `setup.sh` installs). On first run the script
clones and patches it into ~/.cache/tusk/. Set QEV_SRC to use an existing checkout instead.
"""

import argparse
import base64
import hashlib
import io
import json
import os
import subprocess
import sys
from pathlib import Path
from typing import Any

import torch
from PIL import Image


def make_solid_png_uri(w: int, h: int, rgb: tuple[int, int, int]) -> str:
    img = Image.new("RGB", (w, h), rgb)
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode("ascii")


def default_cases(include_vision: bool = True) -> list[dict[str, Any]]:
    cases: list[dict[str, Any]] = [
        {
            "name": "text_mixed_3q",
            "debias": 1,
            "request": {
                "model": "elephant-1",
                "state": {
                    "channel": "support_chat",
                    "customer_message": (
                        "Hi, my card was charged twice for invoice #4821 this morning ($199 x 2). "
                        "Please refund the duplicate charge right away!"
                    ),
                },
                "questions": {
                    "refund_needed": {
                        "type": "noul",
                        "instructions": "Does the customer explicitly ask for a refund?",
                        "criteria": {
                            "true": "The customer asks for their money back or a refund.",
                            "false": "The customer is not asking for a refund.",
                        },
                    },
                    "route": {
                        "type": "choice",
                        "instructions": "Which support team should handle this ticket?",
                        "criteria": {
                            "billing": "Charges, invoices, refunds, or payment methods",
                            "technical": "Bugs, crashes, login failures, or API errors",
                            "shipping": "Delivery delays, tracking, or damaged packages",
                            "other": "General inquiry not covered above",
                        },
                    },
                    "urgency": {
                        "type": "score",
                        "instructions": "How urgent is the customer's issue?",
                        "criteria": [
                            "Low urgency, casual question",
                            "Moderate urgency, normal support timeline",
                            "High urgency, customer blocked or frustrated about money",
                        ],
                    },
                },
            },
        },
        {
            "name": "text_debias_2",
            "debias": 2,
            "request": {
                "model": "elephant-1",
                "state": "The API keeps returning HTTP 502 Bad Gateway every time we POST /v2/orders.",
                "questions": {
                    "route": {
                        "type": "choice",
                        "instructions": "Route this incident.",
                        "criteria": {
                            "billing": "Billing and invoicing",
                            "infra": "Infrastructure, outages, or 5xx gateway errors",
                            "sales": "Pricing and enterprise contracts",
                        },
                    }
                },
            },
        },
        {
            "name": "choice_30_two_letter",
            "debias": 1,
            "request": {
                "model": "elephant-1",
                "state": "My credit card was billed twice for the same subscription and I need the duplicate charge refunded.",
                "questions": {
                    "fine_route": {
                        "type": "choice",
                        "instructions": "Pick the single best ticket category.",
                        "criteria": {
                            (
                                "duplicate_charge_refund" if i == 27 else f"category_{i:02d}"
                            ): (
                                "Customer was billed twice and wants a refund for the duplicate charge"
                                if i == 27
                                else f"Unrelated internal workflow category number {i}"
                            )
                            for i in range(30)
                        },
                    }
                },
            },
        },
    ]

    if include_vision:
        cases.append(
            {
                "name": "vision_red_square",
                "debias": 1,
                "request": {
                    "model": "elephant-1",
                    "state": {"prompt": "Look at <image:1> and identify its color."},
                    "media": [{"type": "image", "data": make_solid_png_uri(224, 224, (235, 25, 25))}],
                    "questions": {
                        "color": {
                            "type": "choice",
                            "instructions": "What color is the solid square shown in the image?",
                            "criteria": {
                                "red": "The image is predominantly bright red",
                                "blue": "The image is predominantly bright blue",
                                "green": "The image is predominantly bright green",
                            },
                        }
                    },
                },
            }
        )
    return cases


# Pinned in elephant-1's setup.sh.
ONEJEV_REPO = "https://github.com/OmniJev/OneJev.git"
ONEJEV_COMMIT = "81ce62f1597c91e46767d4d02d6ac2e18534fe94"


def ensure_qev(model: str) -> Path:
    """Return a directory containing the patched `qev` package, building it on first use."""
    if os.environ.get("QEV_SRC"):
        return Path(os.environ["QEV_SRC"]).resolve()

    if Path(model).is_dir():
        patch = Path(model).resolve() / "serve.patch"
    else:
        from huggingface_hub import hf_hub_download

        patch = Path(hf_hub_download(model, "serve.patch"))
    patch_sha = hashlib.sha256(patch.read_bytes()).hexdigest()[:12]

    cache = Path(os.environ.get("XDG_CACHE_HOME", Path.home() / ".cache")) / "tusk"
    src = cache / f"onejev-{ONEJEV_COMMIT[:12]}-{patch_sha}"
    if (src / ".patched").exists():
        return src

    print(f"Setting up qev: OneJev@{ONEJEV_COMMIT[:12]} + serve.patch -> {src}", file=sys.stderr)
    tmp = src.with_name(src.name + ".tmp")
    subprocess.run(["rm", "-rf", str(tmp)], check=True)
    cache.mkdir(parents=True, exist_ok=True)
    git = ["git", "-c", "advice.detachedHead=false"]
    subprocess.run([*git, "clone", "-q", ONEJEV_REPO, str(tmp)], check=True)
    subprocess.run([*git, "-C", str(tmp), "checkout", "-q", ONEJEV_COMMIT], check=True)
    subprocess.run([*git, "-C", str(tmp), "apply", str(patch)], check=True)
    (tmp / ".patched").touch()
    tmp.rename(src)
    return src


def use_reference_kernels() -> None:
    """Swap transformers' hub-kernel wrappers for their pure-PyTorch reference implementations.

    transformers 5.19 wraps these Qwen3.5 functions so they dispatch to CUDA-only kernels
    (causal-conv1d, flash-linear-attention) when installed, even for CPU tensors; the reference
    implementation is kept on `__wrapped__`. Must run before qev imports the model code."""
    import transformers.models.qwen3_5.modeling_qwen3_5 as m

    for name in ("causal_conv1d_fn", "causal_conv1d_update",
                 "torch_chunk_gated_delta_rule", "torch_recurrent_gated_delta_rule"):
        fn = getattr(m, name, None)
        if fn is not None and hasattr(fn, "__wrapped__"):
            setattr(m, name, fn.__wrapped__)


def local_model_dir(model: str) -> str:
    """A local directory for `model`: qev only honours the checkpoint's attention setting for local paths."""
    if Path(model).is_dir():
        return str(Path(model).resolve())
    from huggingface_hub import snapshot_download

    return snapshot_download(model)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", default="baselabs/elephant-1", help="Hub ID or local checkpoint directory")
    ap.add_argument("--out", required=True)
    ap.add_argument("--device", default="cuda", choices=["cuda", "cpu"])
    ap.add_argument("--dtype", default="bfloat16", choices=["bfloat16", "float32"])
    ap.add_argument("--cases", help="JSON list of {name, request, debias} (e.g. an existing oracle) to "
                                    "use instead of the built-in text cases")
    ap.add_argument("--threads", type=int, default=0, help="CPU threads (default: all physical cores)")
    args = ap.parse_args()

    if args.device == "cpu":
        torch.set_num_threads(args.threads or max(1, (os.cpu_count() or 2) // 2))
    elif not torch.cuda.is_available():
        sys.exit("--device cuda requested but no CUDA device is visible; use --device cpu")

    model_dir = local_model_dir(args.model)
    sys.path.insert(0, str(ensure_qev(model_dir)))
    use_reference_kernels()
    from qev.engine import DecisionEngine
    from qev.schema import SystemOneRequest

    engine = DecisionEngine(model_dir, device=args.device, dtype=args.dtype, head_dtype="float32")
    attention = engine.readout.config.attention
    if not engine.readout.config.noncausal:
        sys.exit(f"qev loaded {model_dir} with attention={attention!r}, not block-bidirectional "
                 "('noncausal'); refusing to write a causal oracle")

    if args.cases:
        cases = [{"name": c["name"], "request": c["request"], "debias": c.get("debias", 1)}
                 for c in json.loads(Path(args.cases).read_text())]
    else:
        cases = default_cases(include_vision=False)
    media_cases = [c["name"] for c in cases if c["request"].get("media")]
    if media_cases:
        sys.exit(f"cases with media are not supported (no qev engine applies the block mask to images): "
                 f"{media_cases}")

    out_cases = []
    for c in cases:
        req = SystemOneRequest.model_validate(c["request"])
        resp, meta = engine.decide(req, debias=c["debias"], debug=True)
        # Slot logits in tusk verify's order: questions in request order, then each question's branches.
        slot_logits: list[list[float]] = []
        diag = meta.get("diagnostics", {})
        for qid in c["request"]["questions"]:
            for row in diag[qid]["slot_logits"]:
                slot_logits.append([float(x) for x in row])

        out_cases.append(
            {
                "name": c["name"],
                "request": c["request"],
                "debias": c["debias"],
                "expected_slot_logits": slot_logits,
                "expected_answers": resp.model_dump()["answers"],
                "meta": {
                    "engine": "qev.engine.DecisionEngine",
                    "attention": attention,
                    "dtype": args.dtype,
                    "device": args.device,
                    "prompt_sha256": meta.get("prompt_sha256"),
                },
            }
        )
        print(f"Generated oracle case: {c['name']} ({len(slot_logits)} branch(es))", flush=True)

    Path(args.out).write_text(json.dumps(out_cases, indent=1))
    print(f"Wrote {len(out_cases)} oracle cases to {args.out}")


if __name__ == "__main__":
    main()
