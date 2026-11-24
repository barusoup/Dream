"""Configuration dataclasses for the Tessera denoiser.

Trimmed from the Tessera Pixel Studio Space to the inference-only surface.
Tessera by Jagrat Patel (TheJagStudio), CC BY-NC 4.0.
"""

from __future__ import annotations

import dataclasses
from dataclasses import asdict, dataclass
from typing import Any, Dict


@dataclass
class ModelConfig:
    """Architecture hyper-parameters for the Tessera denoiser."""

    vocab_size: int = 512
    grid_size: int = 16
    dim: int = 512
    n_heads: int = 8
    depth_in: int = 2
    depth_core: int = 8
    depth_out: int = 2
    patch: int = 2
    mlp_ratio: float = 3.0
    n_registers: int = 4
    text_dim: int = 512
    text_len: int = 24
    rope_theta: float = 100.0
    conv_ffn: bool = True
    color_freqs: int = 6
    self_cond: bool = True

    @property
    def mask_id(self) -> int:
        return self.vocab_size

    @property
    def num_tokens(self) -> int:
        return self.grid_size * self.grid_size

    @property
    def hourglass(self) -> bool:
        return self.patch > 1 and self.depth_core > 0

    @property
    def head_dim(self) -> int:
        return self.dim // self.n_heads

    @property
    def mlp_hidden(self) -> int:
        h = int(self.dim * self.mlp_ratio)
        return max(64, (h + 63) // 64 * 64)

    def validate(self) -> None:
        assert self.dim % self.n_heads == 0, "dim must be divisible by n_heads"
        assert self.head_dim % 4 == 0, "head_dim must be divisible by 4 for 2D axial RoPE"
        if self.hourglass:
            assert self.grid_size % self.patch == 0, "grid_size must be divisible by patch"

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: Dict[str, Any]) -> "ModelConfig":
        names = {f.name for f in dataclasses.fields(cls)}
        return cls(**{k: v for k, v in d.items() if k in names})


PRESETS: Dict[str, Dict[str, Any]] = {
    "nano": dict(dim=256, n_heads=4, depth_in=1, depth_core=4, depth_out=1),
    "tiny": dict(dim=384, n_heads=6, depth_in=2, depth_core=6, depth_out=2),
    "small": dict(dim=512, n_heads=8, depth_in=2, depth_core=8, depth_out=2),
    "base": dict(dim=768, n_heads=12, depth_in=3, depth_core=12, depth_out=3),
}


def model_config_from_preset(preset: str, **overrides: Any) -> ModelConfig:
    if preset not in PRESETS:
        raise ValueError(f"unknown preset {preset!r}; choose from {list(PRESETS)}")
    kw = dict(PRESETS[preset])
    kw.update(overrides)
    cfg = ModelConfig(**kw)
    cfg.validate()
    return cfg
