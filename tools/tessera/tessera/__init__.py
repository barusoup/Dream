"""Tessera: a tiny masked-diffusion language model that paints 16x16 pixel art from text.

Vendored from the Tessera Pixel Studio Space (thejagstudio/tessera-pixel-studio),
trimmed to the inference path Dream Studio needs. See ../LICENSE.

Tessera by Jagrat Patel (TheJagStudio), CC BY-NC 4.0.
"""

from .config import ModelConfig, PRESETS, model_config_from_preset
from .model import Tessera
from .palette import Palette

__all__ = ["ModelConfig", "PRESETS", "model_config_from_preset", "Palette", "Tessera"]
__version__ = "1.0.0"
