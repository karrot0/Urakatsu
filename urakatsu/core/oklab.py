"""Dependency-free sRGB <-> OKLab colour space conversions (only ``numpy`` required)."""

from __future__ import annotations

import numpy as np

STYLES_TUPLE: tuple[str, ...] = (
    "antique",
    "mincho",
    "fangsong",
    "gothic",
    "rounded",
    "kaisho",
    "gyokai",
    "gyosho",
    "sosho",
    "reisho",
    "tensho",
    "kointai",
    "weibei",
    "textbook",
    "brush",
    "handwriting",
    "pop",
    "design",
    "decorative",
)


def srgb_to_oklab(rgb: np.ndarray) -> np.ndarray:
    """Converts uint8 or float ``[..., 3]`` sRGB (0..255 or 0..1) to OKLab ``[..., 3]`` float32."""
    arr = np.asarray(rgb, dtype=np.float32)
    if arr.max(initial=0.0) > 1.0 or np.issubdtype(np.asarray(rgb).dtype, np.integer):
        arr = arr / 255.0
    arr = np.clip(arr, 0.0, 1.0)
    linear = np.where(arr <= 0.04045, arr / 12.92, ((arr + 0.055) / 1.055) ** 2.4)
    r, g, b = linear[..., 0], linear[..., 1], linear[..., 2]
    l_ = np.cbrt(0.4122214708 * r + 0.5363325363 * g + 0.0514459929 * b)
    m_ = np.cbrt(0.2119034982 * r + 0.6806995451 * g + 0.1073969566 * b)
    s_ = np.cbrt(0.0883024619 * r + 0.2817188376 * g + 0.6299787005 * b)
    L = 0.2104542553 * l_ + 0.7936177850 * m_ - 0.0040720468 * s_
    a = 1.9779984951 * l_ - 2.4285922050 * m_ + 0.4505937099 * s_
    b_out = 0.0259040371 * l_ + 0.7827717662 * m_ - 0.8086757660 * s_
    return np.stack((L, a, b_out), axis=-1).astype(np.float32)


def oklab_to_srgb_u8(lab: np.ndarray) -> np.ndarray:
    """Converts OKLab ``[..., 3]`` float32 back to uint8 sRGB ``[..., 3]``."""
    lab = np.asarray(lab, dtype=np.float32)
    L, a, b = lab[..., 0], lab[..., 1], lab[..., 2]
    l_ = (L + 0.3963377774 * a + 0.2158037573 * b) ** 3
    m_ = (L - 0.1055613458 * a - 0.0638541728 * b) ** 3
    s_ = (L - 0.0894841775 * a - 1.2914855480 * b) ** 3
    r = +4.0767416621 * l_ - 3.3077115913 * m_ + 0.2309699292 * s_
    g = -1.2684380046 * l_ + 2.6097574011 * m_ - 0.3413193965 * s_
    bl = -0.0041960863 * l_ - 0.7034186147 * m_ + 1.7076147010 * s_
    linear = np.clip(np.stack((r, g, bl), axis=-1), 0.0, 1.0)
    srgb = np.where(linear <= 0.0031308, 12.92 * linear, 1.055 * np.power(linear, 1.0 / 2.4) - 0.055)
    return np.clip(np.round(srgb * 255.0), 0, 255).astype(np.uint8)
