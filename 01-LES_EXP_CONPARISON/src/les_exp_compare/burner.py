"""Drawing of the burner shown below z = 0 (as in the experimental papers).

The drawing (default: burner_hylon.png shipped with the package) is placed with lengths taken
from the LES:
    z = 0        burner.z0_row: image row of the chamber back plane; "auto" = first row where
                 the outer parts of the drawing (plates) start; parts of the burner above it
                 (injector lip) are drawn above z = 0, the white background is transparent
    axis y = 0   centre of the injector body (the part of the drawing whose grey level differs
                 from the plates)
    scale        width of that body = burner.injector_width_mm, or "auto": the width of the
                 injector passage of the LES just below the back plane (cut x = 0)
The drawing is extended (edge pixels repeated) to cover the whole figure below z = 0.
"""
from __future__ import annotations

import os
from importlib import resources

import cv2
import numpy as np
from scipy.ndimage import binary_closing

from .los_average import fail

DEFAULT_DRAWING = "burner_hylon.png"


# Description : Path of the burner drawing (paths.burner or the drawing of the package).
#@input  : cfg (dict) : parameters
#@return: str : path
def drawing_path(cfg: dict) -> str:
    if cfg["paths"]["burner"]:
        return cfg["paths"]["burner"]
    return str(resources.files(__package__).joinpath(DEFAULT_DRAWING))


# Description : Width of the injector passage of the LES just below the back plane: below z = 0
#               all the fluid of the cut x = 0 is in the injector, so the width is the span of
#               the fluid, median over z in [-2, -0.3] mm.
#@input  : cut (tuple) : (ys, zs, val, frac) of the cut, z = 0 at the back plane
#@return: tuple (width [mm], centre y [mm]) or (None, None)
def les_injector_width(cut):
    ys, zs, _, frac = cut
    widths, centres = [], []
    for k in np.flatnonzero((zs >= -2.0) & (zs <= -0.3)):
        yf = ys[frac[k] > 0.5]
        if yf.size:
            widths.append(yf.max() - yf.min())
            centres.append(0.5 * (yf.max() + yf.min()))
    if not widths:
        return None, None
    return float(np.median(widths)), float(np.median(centres))


# Description : Read the drawing, find z = 0 and the injector body, place the drawing in mm.
#@input  : cfg (dict) : parameters
#@input  : width_mm (float) : physical width of the injector body [mm]
#@input  : rmax (float) : half width of the figure [mm]
#@input  : zmin (float) : bottom of the figure [mm]
#@input  : y_c (float) : y of the injector axis in the figure [mm]
#@return: tuple (rgba (H, W, 4) float, extent [y0, y1, z0, z1] mm, info dict)
def load_drawing(cfg: dict, width_mm: float, rmax: float, zmin: float, y_c: float = 0.0):
    path = drawing_path(cfg)
    if not os.path.isfile(path):
        fail(f"burner drawing not found: {path}")
    a = cv2.imread(path, cv2.IMREAD_COLOR)
    if a is None:
        fail(f"cannot read the burner drawing {path}")
    gray = cv2.cvtColor(a, cv2.COLOR_BGR2GRAY)
    H, W = gray.shape
    outer = np.r_[np.arange(0, W // 10), np.arange(W - W // 10, W)]

    z0 = cfg["burner"]["z0_row"]
    if z0 == "auto":                                    # first row of the plates
        rows = np.flatnonzero((gray[:, outer] < 200).mean(axis=1) > 0.5)
        z0 = int(rows[0]) if rows.size else 0
    z0 = int(z0)
    if not 0 <= z0 < H - 2:
        fail(f"burner.z0_row = {z0} is outside the drawing ({H} rows)")

    # injector body: columns whose grey level (lower part of the drawing) differs from the plates
    g = cv2.blur(gray, (9, 9)).astype(float)
    col = np.median(g[z0 + (H - z0) // 3:], axis=0)
    plate = np.median(col[outer])
    body = np.abs(col - plate) > 25
    gap = max(3, W // 40)                               # outline strokes inside the body
    body = binary_closing(np.pad(body, gap), np.ones(2 * gap + 1, bool))[gap:-gap]
    c = W // 2
    if not body[c]:
        cols = np.flatnonzero(body)
        if cols.size == 0:
            fail(f"injector body not found in {path}")
        c = cols[np.argmin(np.abs(cols - W / 2))]
    lo = hi = c
    while lo > 0 and body[lo - 1]:
        lo -= 1
    while hi < W - 1 and body[hi + 1]:
        hi += 1
    width_px = hi - lo + 1
    axis_px = 0.5 * (lo + hi + 1)
    s = width_px / width_mm                             # px / mm

    rgba = np.dstack([a[:, :, ::-1].astype(float) / 255.0, np.ones((H, W))])
    white = (a.min(axis=2) > 235)
    white[z0:] = False
    rgba[white, 3] = 0.0                                # background above z = 0: transparent
    # extend (edge pixels) so that the drawing covers [-rmax, rmax] x [zmin, 0]
    left = max(0, int(np.ceil((rmax + y_c - axis_px / s) * s)) + 1)
    right = max(0, int(np.ceil((rmax - y_c - (W - axis_px) / s) * s)) + 1)
    down = max(0, int(np.ceil((-zmin - (H - z0) / s) * s)) + 1)
    rgba = np.pad(rgba, ((0, down), (left, right), (0, 0)), mode="edge")
    axis_px += left
    Hn, Wn = rgba.shape[:2]
    extent = [y_c - axis_px / s, y_c + (Wn - axis_px) / s, -(Hn - z0) / s, z0 / s]
    opaque = np.flatnonzero((rgba[..., 3] > 0).any(axis=1))
    top_mm = (z0 - opaque[0]) / s if opaque.size else 0.0      # top of the burner (lip)
    return rgba, extent, dict(path=path, width_px=width_px, scale_px_mm=s, width_mm=width_mm,
                              z0_row=z0, top_mm=float(top_mm))
