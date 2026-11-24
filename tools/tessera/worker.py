#!/usr/bin/env python
"""Tessera sprite worker for Dream Studio.

A long-lived sidecar: the model is loaded once, then requests arrive as JSON
lines on stdin and results leave as JSON lines on stdout. Keeping the process
alive is what makes generation fast after the first prompt — imports, the
checkpoint and the frozen CLIP tower are the expensive part.

Protocol (one JSON object per line):

    -> {"type": "generate", "id": 7, "prompt": "...", "count": 2, "seed": 123}
    -> {"type": "quit"}
    <- {"type": "loading", "stage": "model", "message": "..."}
    <- {"type": "ready", "model": "...", "device": "cuda", "dtype": "fp16", ...}
    <- {"type": "progress", "id": 7, "step": 3, "total": 16}
    <- {"type": "result", "id": 7, "seed": 123, "width": 16, "height": 16,
        "sprites": [{"rgba": "<2048 hex chars>"}]}
    <- {"type": "error", "id": 7, "code": "...", "message": "..."}

Run with --stub for a dependency-free deterministic preview (development and
UI tests only). Model weights and inference code are CC BY-NC 4.0.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time

# The checkpoint the editor expects. Kept here so the Rust side owns no model details.
MODEL_REPO = "thejagstudio/tessera-small"
MODEL_FILE = "tessera-small-fp16.pt"
GRID = 16
# The author's recommended sampler settings, fixed by design: no UI knobs.
STEPS = 16
CFG_SCALE = 3.0
MAX_BATCH = 4


def emit(payload: dict) -> None:
    sys.stdout.write(json.dumps(payload, separators=(",", ":")) + "\n")
    sys.stdout.flush()


def log(message: str) -> None:
    # stderr is diagnostics only; the UI reads structured events from stdout.
    sys.stderr.write(f"[tessera] {message}\n")
    sys.stderr.flush()


def resolve_checkpoint() -> str:
    explicit = os.environ.get("DREAM_TESSERA_CHECKPOINT") or os.environ.get("TESSERA_CHECKPOINT")
    if explicit:
        return explicit
    emit({"type": "loading", "stage": "checkpoint", "message": "Locating Tessera-small (downloads about 95 MB on first run)..."})
    from huggingface_hub import hf_hub_download

    return hf_hub_download(MODEL_REPO, MODEL_FILE)


class StubGenerator:
    """Deterministic 16x16 preview sprites, no torch or model required."""

    def __init__(self) -> None:
        self.device = "stub"
        self.dtype = "u8"

    def generate(self, prompt: str, count: int, seed: int, progress) -> list[bytes]:
        import hashlib
        import random

        sprites: list[bytes] = []
        total = STEPS
        for step in range(1, total + 1):
            progress(step, total)
            time.sleep(0.03)
        for index in range(count):
            digest = hashlib.sha256(f"{prompt}|{seed}|{index}".encode("utf-8")).digest()
            rng = random.Random(digest)
            transparent = (0, 0, 0, 0)
            table = [
                (32, 28, 48, 255),
                (255, 255, 255, 255),
                (240, 190, 60, 255),
                (225, 70, 70, 255),
                (80, 190, 120, 255),
                (80, 140, 240, 255),
                (180, 100, 220, 255),
            ]
            body = table[2 + digest[0] % (len(table) - 2)]
            outline = table[0]
            highlight = table[1]
            pixels = [transparent] * (GRID * GRID)
            # A symmetric blob with a darker outline and one highlight texel.
            half = GRID // 2
            for y in range(3, 13):
                for x in range(3, 13):
                    if abs(x - 7.5) + abs(y - 7.5) * 0.85 < 6.0 - rng.random() * 1.4:
                        edge = (
                            abs(x - 7.5) + abs(y - 7.5) * 0.85 > 4.6
                            or x in (3, 12)
                            or y in (3, 12)
                        )
                        pixels[y * GRID + x] = outline if edge else body
            pixels[(half - 2) * GRID + half - 2] = highlight
            pixels[(half - 1) * GRID + half - 2] = highlight
            sprites.append(bytes(channel for px in pixels for channel in px))
        return sprites


def load_pipeline():
    emit({"type": "loading", "stage": "import", "message": "Loading PyTorch and CLIP..."})
    import torch
    from tessera.pipeline import TesseraPipeline
    from tessera.utils import enable_fast_math, resolve_device

    enable_fast_math()
    path = resolve_checkpoint()
    device = os.environ.get("DREAM_TESSERA_DEVICE") or os.environ.get("TESSERA_DEVICE") or "auto"
    emit({"type": "loading", "stage": "model", "message": "Loading Tessera-small weights..."})
    pipe = TesseraPipeline.from_checkpoint(path, device=device, dtype=os.environ.get("DREAM_TESSERA_DTYPE", "fp16"))
    emit(
        {
            "type": "ready",
            "model": MODEL_FILE,
            "device": pipe.device.type,
            "dtype": "fp16" if pipe.amp_dtype == torch.float16 else "bf16" if pipe.amp_dtype == torch.bfloat16 else "fp32",
            "steps": STEPS,
            "cfg": CFG_SCALE,
            "grid": pipe.model.cfg.grid_size,
            "params": int(pipe.model.num_params(trainable_only=False)),
            "checkpoint_step": getattr(pipe, "step", None),
        }
    )
    return pipe


def serve(pipe) -> None:
    for line in sys.stdin:
        line = line.strip()
        if not line:
            continue
        try:
            request = json.loads(line)
        except json.JSONDecodeError as exc:
            emit({"type": "error", "id": None, "code": "bad_request", "message": f"invalid JSON: {exc}"})
            continue
        kind = request.get("type")
        if kind == "quit":
            return
        if kind != "generate":
            emit({"type": "error", "id": request.get("id"), "code": "bad_request", "message": f"unknown request {kind!r}"})
            continue

        request_id = request.get("id")
        prompt = str(request.get("prompt") or "").strip()
        count = max(1, min(MAX_BATCH, int(request.get("count") or 1)))
        seed = int(request.get("seed") or 0)
        if not prompt:
            emit({"type": "error", "id": request_id, "code": "empty_prompt", "message": "Write a short prompt first."})
            continue

        try:
            if isinstance(pipe, StubGenerator):
                sprites = pipe.generate(prompt, count, seed, lambda s, t: emit(
                    {"type": "progress", "id": request_id, "step": s, "total": t}))
            else:
                import torch

                def on_step(step: int, total: int) -> None:
                    emit({"type": "progress", "id": request_id, "step": step, "total": total})

                with torch.inference_mode():
                    sprites = pipe.generate_rgba([prompt] * count, steps=STEPS, cfg_scale=CFG_SCALE,
                                                 seed=seed, progress=on_step)
            emit(
                {
                    "type": "result",
                    "id": request_id,
                    "seed": seed,
                    "width": GRID,
                    "height": GRID,
                    "sprites": [{"rgba": sprite.hex()} for sprite in sprites],
                }
            )
        except Exception as exc:  # pragma: no cover - surfaced to the editor verbatim
            import traceback

            traceback.print_exc(file=sys.stderr)
            emit({"type": "error", "id": request_id, "code": "generation_failed", "message": str(exc)})


def main() -> int:
    parser = argparse.ArgumentParser(description="Tessera sprite worker for Dream Studio")
    parser.add_argument("--stub", action="store_true", help="run a deterministic dependency-free generator")
    args = parser.parse_args()

    try:
        if args.stub or os.environ.get("DREAM_TESSERA_STUB") == "1":
            emit(
                {
                    "type": "ready",
                    "model": "tessera-small (stub)",
                    "device": "stub",
                    "dtype": "u8",
                    "steps": STEPS,
                    "cfg": CFG_SCALE,
                    "grid": GRID,
                    "params": 0,
                    "checkpoint_step": None,
                }
            )
            serve(StubGenerator())
            return 0
        pipe = load_pipeline()
        serve(pipe)
        return 0
    except ModuleNotFoundError as exc:
        emit(
            {
                "type": "error",
                "id": None,
                "code": "missing_dependencies",
                "message": (
                    f"Python dependency missing: {exc.name}. "
                    "Run tools\\tessera\\setup.ps1 once, then try again."
                ),
            }
        )
        return 2
    except Exception as exc:  # pragma: no cover
        import traceback

        traceback.print_exc(file=sys.stderr)
        emit(
            {
                "type": "error",
                "id": None,
                "code": "worker_start_failed",
                "message": f"Tessera failed to start: {exc}",
            }
        )
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
