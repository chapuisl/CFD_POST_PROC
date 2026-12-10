"""Image reading (tif stacks, colour images)."""
from __future__ import annotations

import os

import cv2
import numpy as np
import tifffile

from .los_average import fail


# Description : Read an image (.tif stack averaged, colour -> luminance or one channel).
#@input  : path (str) : image file (.tif, .tiff, .png, .jpg, .bmp)
#@input  : channel (str) : 'lum', 'r', 'g' or 'b' (colour images only)
#@return: tuple (img np.ndarray (H, W) float64, n_frames int)
def read_image(path: str, channel: str = "lum"):
    if not os.path.isfile(path):
        fail(f"image not found: {path}")
    if path.lower().endswith((".tif", ".tiff")):
        a = np.asarray(tifffile.imread(path), dtype=np.float64)
        rgb_last = a.ndim >= 3 and a.shape[-1] in (3, 4)
    else:
        a = cv2.imread(path, cv2.IMREAD_UNCHANGED)
        if a is None:
            fail(f"cannot read {path}")
        a = a.astype(np.float64)
        if a.ndim == 3:
            a = a[..., [2, 1, 0] + ([3] if a.shape[2] == 4 else [])]   # BGR -> RGB
        rgb_last = a.ndim == 3
    if rgb_last:
        r, g, b = a[..., 0], a[..., 1], a[..., 2]
        a = {"lum": 0.2126 * r + 0.7152 * g + 0.0722 * b, "r": r, "g": g, "b": b}[channel]
    n_frames = 1
    if a.ndim == 3:                                         # stack of frames
        n_frames = a.shape[0]
        a = a.mean(axis=0)
    if a.ndim != 2:
        fail(f"{path}: unsupported image shape {a.shape}")
    return a, n_frames


# Description : 8-bit contrast-stretched copy of an image (for detection and display).
#@input  : a (np.ndarray) : image
#@return: np.ndarray uint8 : stretched image
def to_uint8(a: np.ndarray) -> np.ndarray:
    lo, hi = np.percentile(a, [0.5, 99.5])
    return (np.clip((a - lo) / max(hi - lo, 1e-12), 0, 1) * 255).astype(np.uint8)
