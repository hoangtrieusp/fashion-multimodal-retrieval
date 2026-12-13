"""Production image preprocessing for wise_ft_a50 (384px) and moda (224px) ONNX encoders."""

from __future__ import annotations

from pathlib import Path

import numpy as np
from PIL import Image, ImageOps

STUDIO_BG_RGB = (232, 231, 230)

# Exact OpenAI CLIP normalization used by HopitAI/moda-fashion-distilled
_MODA_MEAN = np.array([0.48145466, 0.4578275, 0.40821073], dtype=np.float32)[:, None, None]
_MODA_STD = np.array([0.26862954, 0.26130258, 0.27577711], dtype=np.float32)[:, None, None]


def load_rgb(image: str | Path | Image.Image) -> Image.Image:
    if isinstance(image, Image.Image):
        return ImageOps.exif_transpose(image).convert("RGB")
    return ImageOps.exif_transpose(Image.open(image)).convert("RGB")


def studio_pad_square(img: Image.Image) -> Image.Image:
    """Pad image to 1:1 with neutral studio background RGB(232, 231, 230) preserving 3:4 garment ratio."""
    w, h = img.size
    side = max(w, h)
    canvas = Image.new("RGB", (side, side), STUDIO_BG_RGB)
    canvas.paste(img, ((side - w) // 2, (side - h) // 2))
    return canvas


def to_wise50_pixel_values(image: str | Path | Image.Image, hflip: bool = False) -> np.ndarray:
    """Convert image -> (1, 3, 384, 384) float32 tensor matching SiglipImageProcessor exactly."""
    im = studio_pad_square(load_rgb(image))
    if hflip:
        im = ImageOps.mirror(im)
    im = im.resize((384, 384), Image.Resampling.BILINEAR)
    arr = np.asarray(im, dtype=np.float32) * (1.0 / 255.0)
    arr = (arr - 0.5) / 0.5
    return np.transpose(arr, (2, 0, 1))[None, ...]


def to_moda_pixel_values(image: str | Path | Image.Image, hflip: bool = False) -> np.ndarray:
    """Convert image -> (1, 3, 224, 224) float32 tensor matching open_clip moda preprocessing."""
    im = studio_pad_square(load_rgb(image))
    if hflip:
        im = ImageOps.mirror(im)
    im = im.resize((224, 224), Image.Resampling.BICUBIC)
    arr = np.asarray(im, dtype=np.float32) * (1.0 / 255.0)
    chw = np.transpose(arr, (2, 0, 1))
    return ((chw - _MODA_MEAN) / _MODA_STD)[None, ...]
