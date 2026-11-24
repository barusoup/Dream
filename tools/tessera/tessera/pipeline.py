"""High-level inference: load a Tessera checkpoint and turn prompts into RGBA sprites.

Adapted from the Tessera Pixel Studio Space pipeline for Dream Studio: the model
and sampler are unchanged, while generation streams per-step progress so the
editor can show a live status line.

Tessera by Jagrat Patel (TheJagStudio), CC BY-NC 4.0.
"""

from __future__ import annotations

from typing import Callable, List, Optional, Sequence

import torch

from .config import ModelConfig
from .model import Tessera
from .palette import Palette
from .sampler import sample_iter
from .text_encoder import FrozenTextEncoder
from .utils import resolve_device, resolve_dtype


def load_model_from_checkpoint(path: str, device="cpu", use_ema: bool = True):
    ckpt = torch.load(path, map_location="cpu", weights_only=False)
    mcfg = ModelConfig.from_dict(ckpt["model_config"])
    palette = Palette.from_dict(ckpt["palette"])
    model = Tessera(mcfg, torch.from_numpy(palette.lab), torch.from_numpy(palette.colors))
    key = "ema" if (use_ema and "ema" in ckpt) else "model"
    sd = {k: v.float() if v.is_floating_point() else v for k, v in ckpt[key].items()}
    model.load_state_dict(sd)
    model.to(device).eval().requires_grad_(False)
    return model, palette, ckpt


class TesseraPipeline:
    def __init__(self, model: Tessera, text_encoder: FrozenTextEncoder, palette: Palette,
                 device, amp_dtype: torch.dtype = torch.float32):
        self.model = model
        self.text_encoder = text_encoder
        self.palette = palette
        self.device = torch.device(device)
        self.amp_dtype = amp_dtype

    @classmethod
    def from_checkpoint(cls, path: str, device: str = "auto", use_ema: bool = True,
                        dtype: str = "fp16") -> "TesseraPipeline":
        dev = resolve_device(device)
        # fp16/bf16 on CUDA (the checkpoint is fp16); CPU and Metal stay fp32.
        amp = resolve_dtype(dtype, dev) if dev.type == "cuda" else torch.float32
        model, palette, ckpt = load_model_from_checkpoint(path, dev, use_ema)
        te = FrozenTextEncoder(ckpt.get("text_encoder", "openai/clip-vit-base-patch32"),
                               model.cfg.text_len, dev, amp)
        pipe = cls(model, te, palette, dev, amp)
        pipe.step = ckpt.get("step")
        return pipe

    @torch.no_grad()
    def generate_tokens(self, prompts: Sequence[str], steps: int = 16, cfg_scale: float = 3.0,
                        seed: Optional[int] = None,
                        progress: Optional[Callable[[int, int], None]] = None) -> torch.Tensor:
        """Generate one 16x16 token canvas per prompt.

        The sampler settings are the model author's recommended defaults and are
        deliberately not exposed as knobs: 16 confidence-ordered steps, CFG 3.0,
        temperature 1.0, spatial NMS on, self-conditioning on.
        """
        if not prompts:
            raise ValueError("at least one prompt is required")
        generator = None
        if seed is not None:
            generator = torch.Generator(device=self.device).manual_seed(int(seed))
        states, pooled = self.text_encoder.encode(list(prompts))
        final = None
        for step in sample_iter(
            self.model,
            states,
            pooled,
            steps=steps,
            cfg_scale=cfg_scale,
            generator=generator,
            amp_dtype=self.amp_dtype,
            self_cond=True,
            spatial_nms=True,
        ):
            final = step.tokens
            if progress is not None:
                progress(step.index + 1, step.total)
        if final is None:
            raise RuntimeError("sampler produced no canvas")
        return final.cpu()

    @torch.no_grad()
    def generate_rgba(self, prompts: Sequence[str], steps: int = 16, cfg_scale: float = 3.0,
                      seed: Optional[int] = None,
                      progress: Optional[Callable[[int, int], None]] = None) -> List[bytes]:
        """Return one native 16x16 RGBA byte buffer per prompt."""
        tokens = self.generate_tokens(prompts, steps=steps, cfg_scale=cfg_scale, seed=seed, progress=progress)
        grid = self.model.cfg.grid_size
        rgba = self.palette.tokens_to_rgba(tokens.numpy())
        return [a.reshape(grid, grid, 4).tobytes() for a in rgba]
