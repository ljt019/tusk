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
Reference PyTorch / transformers oracle generator for `tusk verify --oracle <out.json>`.

Runs `baselabs/elephant-1` (or any Qwen3.5 decision model) with exact block-bidirectional
attention (`block_sequence_ids`: block 0 = prefix, block 1 = suffix) and fp32 LM-head slot
readout, writing ground-truth `expected_slot_logits` and `expected_answers` JSON that
`tusk verify --oracle` compares against bit-for-bit / within quantization tolerance.

Usage (needs a CUDA GPU, `uv` and `git`):
    uv run scripts/ref_oracle.py --model baselabs/elephant-1 --out oracle.json
    uv run scripts/ref_oracle.py --model baselabs/elephant-1 --quantize fp8 --out oracle_fp8.json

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


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="baselabs/elephant-1")
    ap.add_argument("--out", required=True)
    ap.add_argument("--quantize", default="none", choices=["none", "fp8"])
    ap.add_argument("--dtype", default="bfloat16", choices=["bfloat16", "float16", "float32"])
    ap.add_argument("--no-vision", action="store_true")
    ap.add_argument("--device", default="cuda")
    args = ap.parse_args()

    sys.path.insert(0, str(ensure_qev(args.model)))
    from qev.mm_engine import MMDecisionEngine
    from qev.schema import SystemOneRequest

    engine = MMDecisionEngine(
        model_path=args.model,
        device=args.device,
        dtype=args.dtype,
        head_dtype="float32",
        # qev treats any truthy value as a quantization kind and rejects "none".
        quantize=None if args.quantize == "none" else args.quantize,
    )

    out_cases = []
    for c in default_cases(include_vision=not args.no_vision):
        req = SystemOneRequest.model_validate(c["request"])
        resp, meta = engine.decide(req, debias=c["debias"], debug=True)
        attn_mode = meta.get("attention")
        if attn_mode != "block_bidirectional":
            print(
                f"WARNING: qev reported attention={attn_mode!r} (not 'block_bidirectional')! "
                "Verify your qev/mm_engine.py passes block_sequence_ids."
            )
        # Flatten slot logits in rendered branch order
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
                    "attention": meta.get("attention"),
                    "prompt_sha256": meta.get("prompt_sha256"),
                    "quantize": args.quantize,
                },
            }
        )
        print(f"Generated oracle case: {c['name']} ({len(slot_logits)} branch(es))")

    Path(args.out).write_text(json.dumps(out_cases, indent=2))
    print(f"Wrote {len(out_cases)} oracle cases to {args.out}")


if __name__ == "__main__":
    main()
