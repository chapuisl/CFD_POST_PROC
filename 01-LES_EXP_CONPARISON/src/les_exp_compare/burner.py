"""Drawing of the burner below z = 0.

The drawing is a cut of the fluid domain (e.g. a ParaView screenshot): the chamber at the top,
the injector below it. Pixels darker than burner.threshold are fluid (burner.dark_is = "fluid")
or solid (burner.dark_is = "solid"). Only the solid parts below z = 0 are drawn (opaque); the
fluid parts get burner.fluid_color ("" = transparent).

Placement (automatic):
    z = 0        last row where the fluid is wider than 80 % of its maximum width (chamber
                 back plane)
    axis y = 0   centre of the injector (fluid span just below z = 0)
    scale        burner.injector_width_mm (fluid span of the injector) or
                 burner.chamber_width_mm  (fluid span of the chamber), isotropic
or explicit: burner.extent_mm = [y_min, y_max, z_min, z_max] of the whole drawing.
With burner.extend = true the last row is repeated down to domain.z_min.
"""
from __future__ import annotations

import os

import cv2
import matplotlib.colors as mcolors
import numpy as np

from .los_average import fail


# Description : First and last column of a boolean row (or of the union of several rows).
#@input  : m (np.ndarray bool) : row(s)
#@return: tuple (first, last) or None
def _span(m: np.ndarray):
    cols = np.flatnonzero(m.any(axis=0) if m.ndim == 2 else m)
    return (cols[0], cols[-1]) if cols.size else None


# Description : Read the burner drawing and place it in physical coordinates.
#@input  : cfg (dict) : parameters
#@return: tuple (rgba (H, W, 4) float, extent [y0, y1, z0, z1] mm, info dict) or None
def load_burner(cfg: dict):
    path, bc = cfg["paths"]["burner"], cfg["burner"]
    if not path or bc["draw_on"] == "none":
        return None
    if not os.path.isfile(path):
        fail(f"paths.burner not found: {path}")
    a = cv2.imread(path, cv2.IMREAD_UNCHANGED)
    if a is None:
        fail(f"cannot read the burner drawing {path}")
    if a.dtype != np.uint8:
        a = cv2.normalize(a, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)
    if a.ndim == 2:
        a = cv2.cvtColor(a, cv2.COLOR_GRAY2BGRA)
    elif a.shape[2] == 3:
        a = cv2.cvtColor(a, cv2.COLOR_BGR2BGRA)
    gray = cv2.cvtColor(a[..., :3], cv2.COLOR_BGR2GRAY)
    dark = (gray < bc["threshold"]) & (a[..., 3] > 127)
    fluid = dark if bc["dark_is"] == "fluid" else ~dark
    if not fluid.any() or fluid.all():
        fail(f"cannot separate fluid and solid in {path} (burner.threshold = {bc['threshold']})")
    H, W = fluid.shape
    width = fluid.sum(axis=1)

    info = {}
    if bc["extent_mm"] is not None:
        extent = [float(v) for v in bc["extent_mm"]]
        z0_row = int(round(extent[3] / (extent[3] - extent[2]) * H))
        info["mode"] = "burner.extent_mm"
    else:
        wide = np.flatnonzero(width > 0.8 * width.max())
        z0_row = wide[-1] + 1                                     # first row below the chamber
        if z0_row >= H - 2:
            fail(f"no injector below the chamber in {path}")
        # injector: median span of the rows between 5 % and 40 % of the depth below z = 0
        d = H - z0_row
        spans = [_span(fluid[r]) for r in range(z0_row + max(1, d // 20), z0_row + max(2, 2 * d // 5))]
        spans = np.array([sp for sp in spans if sp is not None], dtype=float)
        if spans.size == 0:
            fail(f"no injector found below z = 0 in {path}")
        inj_w = float(np.median(spans[:, 1] - spans[:, 0] + 1))
        axis_px = float(np.median(0.5 * (spans[:, 0] + spans[:, 1] + 1)))
        cham = _span(fluid[wide[0]:wide[-1] + 1])
        if bc["injector_width_mm"]:
            s = inj_w / float(bc["injector_width_mm"])
            ref = "burner.injector_width_mm"
        elif bc["chamber_width_mm"]:
            s = (cham[1] - cham[0] + 1) / float(bc["chamber_width_mm"])
            ref = "burner.chamber_width_mm"
        else:
            fail("scale of the burner drawing: set burner.injector_width_mm, "
                 "burner.chamber_width_mm or burner.extent_mm")
        extent = [-axis_px / s, (W - axis_px) / s, -(H - z0_row) / s, z0_row / s]
        info.update(mode=ref, scale_px_mm=s, z0_row=int(z0_row), axis_px=axis_px,
                    injector_px=inj_w, chamber_px=int(cham[1] - cham[0] + 1))

    # extension of the bottom rows down to domain.z_min (straight injector walls)
    z_min = cfg["domain"]["z_min"]
    if bc["extend"] and z_min < extent[2]:
        s_z = H / (extent[3] - extent[2])                          # px / mm along z
        n_add = int(np.ceil((extent[2] - z_min) * s_z)) + 1
        fluid = np.vstack([fluid, np.repeat(fluid[-1:], n_add, axis=0)])
        extent[2] -= n_add / s_z
        H += n_add
        info["extended_mm"] = n_add / s_z
    rgba = np.zeros((H, W, 4))
    below = np.arange(H)[:, None] >= z0_row                       # nothing drawn above z = 0
    rgba[(~fluid) & below] = (*mcolors.to_rgb(bc["solid_color"]), 1.0)
    if bc["fluid_color"]:
        rgba[fluid & below] = (*mcolors.to_rgb(bc["fluid_color"]), 1.0)
    return rgba, extent, info
