"""Turning palette tokens into images.

Trimmed from the Tessera Pixel Studio Space. Tessera by Jagrat Patel
(TheJagStudio), CC BY-NC 4.0.
"""

from __future__ import annotations

from typing import List

import numpy as np
import torch
from PIL import Image

from .palette import Palette


def tokens_to_images(tokens, palette: Palette, grid: int = 16) -> List[Image.Image]:
    if isinstance(tokens, torch.Tensor):
        tokens = tokens.detach().cpu().numpy()
    tokens = np.asarray(tokens).reshape(-1, grid, grid)
    rgba = palette.tokens_to_rgba(tokens)
    return [Image.fromarray(a, "RGBA") for a in rgba]
