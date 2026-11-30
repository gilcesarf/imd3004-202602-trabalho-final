"""Composicion FG sobre fondo blanco y letterbox."""

from __future__ import annotations

import numpy as np
from PIL import Image


def compose_on_white(rgb: Image.Image, mask: np.ndarray) -> Image.Image:
    """Compone el primer plano sobre blanco puro. mask: HxW bool/uint8."""
    arr = np.asarray(rgb, dtype=np.uint8)
    m = mask.astype(bool)
    if m.ndim != 2:
        raise ValueError("mask debe ser 2D")
    if m.shape != arr.shape[:2]:
        raise ValueError(f"mask {m.shape} != imagen {arr.shape[:2]}")
    out = np.full_like(arr, 255)
    out[m] = arr[m]
    return Image.fromarray(out, mode="RGB")


def letterbox_white(img: Image.Image, size: int) -> Image.Image:
    """Redimensiona preservando aspecto y rellena con blanco hasta size x size."""
    w, h = img.size
    scale = size / max(w, h)
    nw = max(1, int(round(w * scale)))
    nh = max(1, int(round(h * scale)))
    resized = img.resize((nw, nh), Image.Resampling.BILINEAR)
    canvas = Image.new("RGB", (size, size), (255, 255, 255))
    left = (size - nw) // 2
    top = (size - nh) // 2
    canvas.paste(resized, (left, top))
    return canvas


def letterbox_mask(mask: np.ndarray, size: int) -> np.ndarray:
    """Aplica la misma geometria de letterbox a una mascara binaria."""
    h, w = mask.shape
    scale = size / max(w, h)
    nw = max(1, int(round(w * scale)))
    nh = max(1, int(round(h * scale)))
    m_img = Image.fromarray((mask.astype(np.uint8) * 255), mode="L")
    m_img = m_img.resize((nw, nh), Image.Resampling.NEAREST)
    canvas = Image.new("L", (size, size), 0)
    left = (size - nw) // 2
    top = (size - nh) // 2
    canvas.paste(m_img, (left, top))
    return (np.asarray(canvas) > 127)
