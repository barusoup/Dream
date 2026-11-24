"""Palette construction and RGBA <-> token conversion.

Trimmed from the Tessera Pixel Studio Space to the inference surface: token 0 is
transparent, tokens 1..K-1 are opaque sRGB colours carried by the checkpoint.
Tessera by Jagrat Patel (TheJagStudio), CC BY-NC 4.0.
"""

from __future__ import annotations

import math

import numpy as np
import torch

TRANSPARENT = 0


# --------------------------------------------------------------------------------------
# OKLab conversions (Björn Ottosson, 2020). Work on numpy or torch, values in [0, 255].
# --------------------------------------------------------------------------------------

def _srgb_to_linear(c):
    if isinstance(c, torch.Tensor):
        return torch.where(c <= 0.04045, c / 12.92, ((c + 0.055) / 1.055) ** 2.4)
    return np.where(c <= 0.04045, c / 12.92, ((c + 0.055) / 1.055) ** 2.4)


def _linear_to_srgb(c):
    if isinstance(c, torch.Tensor):
        c = c.clamp(0, 1)
        return torch.where(c <= 0.0031308, 12.92 * c, 1.055 * c.clamp(min=1e-12) ** (1 / 2.4) - 0.055)
    c = np.clip(c, 0, 1)
    return np.where(c <= 0.0031308, 12.92 * c, 1.055 * np.maximum(c, 1e-12) ** (1 / 2.4) - 0.055)


def srgb_to_oklab(rgb):
    """rgb: (..., 3) in [0, 255] (uint8 or float). Returns float32 (..., 3) OKLab."""
    is_t = isinstance(rgb, torch.Tensor)
    x = rgb.float() / 255.0 if is_t else np.asarray(rgb, dtype=np.float64) / 255.0
    lin = _srgb_to_linear(x)
    r, g, b = lin[..., 0], lin[..., 1], lin[..., 2]
    l = 0.4122214708 * r + 0.5363325363 * g + 0.0514459929 * b
    m = 0.2119034982 * r + 0.6806995451 * g + 0.1073969566 * b
    s = 0.0883024619 * r + 0.2817188376 * g + 0.6299787005 * b
    if is_t:
        l_, m_, s_ = torch.pow(l.clamp(min=0), 1 / 3), torch.pow(m.clamp(min=0), 1 / 3), torch.pow(s.clamp(min=0), 1 / 3)
    else:
        l_, m_, s_ = np.cbrt(l), np.cbrt(m), np.cbrt(s)
    L = 0.2104542553 * l_ + 0.7936177850 * m_ - 0.0040720468 * s_
    A = 1.9779984951 * l_ - 2.4285922050 * m_ + 0.4505937099 * s_
    B = 0.0259040371 * l_ + 0.7827717662 * m_ - 0.8086757660 * s_
    if is_t:
        return torch.stack([L, A, B], -1).float()
    return np.stack([L, A, B], -1).astype(np.float32)


def oklab_to_srgb(lab):
    """lab: (..., 3) OKLab. Returns float sRGB in [0, 255]."""
    is_t = isinstance(lab, torch.Tensor)
    L, A, B = lab[..., 0], lab[..., 1], lab[..., 2]
    l_ = L + 0.3963377774 * A + 0.2158037573 * B
    m_ = L - 0.1055613458 * A - 0.0638541728 * B
    s_ = L - 0.0894841775 * A - 1.2914855480 * B
    l, m, s = l_ ** 3, m_ ** 3, s_ ** 3
    r = 4.0767416621 * l - 3.3077115913 * m + 0.2309699292 * s
    g = -1.2684380046 * l + 2.6097574011 * m - 0.3413193965 * s
    b = -0.0041960863 * l - 0.7034186147 * m + 1.7076147010 * s
    out = torch.stack([r, g, b], -1) if is_t else np.stack([r, g, b], -1)
    return _linear_to_srgb(out) * 255.0


# --------------------------------------------------------------------------------------
# Palette
# --------------------------------------------------------------------------------------

class Palette:
    """A fixed list of colors. Index 0 is transparent; 1..K-1 are opaque sRGB colors."""

    def __init__(self, colors: np.ndarray, name: str = "custom"):
        colors = np.asarray(colors, dtype=np.uint8).reshape(-1, 3).copy()
        colors[TRANSPARENT] = 0
        self.colors = colors
        self.name = name
        lab = srgb_to_oklab(colors).astype(np.float32)
        lab[TRANSPARENT] = 0.0
        self.lab = lab

    # ---- basic properties ----
    @property
    def size(self) -> int:
        return int(self.colors.shape[0])

    def __len__(self) -> int:
        return self.size

    def rgba_table(self) -> np.ndarray:
        t = np.concatenate([self.colors, np.full((self.size, 1), 255, np.uint8)], 1)
        t[TRANSPARENT] = 0
        return t

    # ---- conversion ----
    def tokens_to_rgba(self, tokens) -> np.ndarray:
        """tokens: int array (..., ) -> uint8 RGBA (..., 4). Out-of-range ids (MASK) render magenta."""
        if isinstance(tokens, torch.Tensor):
            tokens = tokens.detach().cpu().numpy()
        tokens = np.asarray(tokens).astype(np.int64)
        table = np.concatenate([self.rgba_table(), np.array([[255, 0, 255, 255]], np.uint8)], 0)
        return table[np.clip(tokens, 0, self.size)]

    # ---- persistence ----
    def to_dict(self) -> dict:
        return {"name": self.name, "colors": self.colors.tolist()}

    @classmethod
    def from_dict(cls, d: dict) -> "Palette":
        return cls(np.array(d["colors"], dtype=np.uint8), name=d.get("name", "custom"))

    @classmethod
    def load(cls, path: str) -> "Palette":
        import json

        with open(path) as f:
            return cls.from_dict(json.load(f))

    def preview(self, cell: int = 12, cols: int = 32):
        """PIL image of the palette swatches (transparent shown as a checkerboard)."""
        from PIL import Image
        rows = math.ceil(self.size / cols)
        img = np.full((rows * cell, cols * cell, 3), 255, np.uint8)
        for i in range(self.size):
            r, c = divmod(i, cols)
            if i == TRANSPARENT:
                yy, xx = np.mgrid[0:cell, 0:cell]
                img[r * cell:(r + 1) * cell, c * cell:(c + 1) * cell] = np.where(
                    (((yy // 3) + (xx // 3)) % 2 == 0)[..., None], 200, 140)
            else:
                img[r * cell:(r + 1) * cell, c * cell:(c + 1) * cell] = self.colors[i]
        return Image.fromarray(img)
