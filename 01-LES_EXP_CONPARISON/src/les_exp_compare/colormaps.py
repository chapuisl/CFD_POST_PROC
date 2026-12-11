"""ParaView colour maps (the 132 continuous presets of ParaView 6) for matplotlib.

The presets are read from paraview_colormaps.json (ParaView Remoting/Views/ColorMaps.json):
control points (x, r, g, b) and the interpolation space of ParaView:
    RGB         linear in RGB
    Lab, CIELAB linear in CIE L*a*b*
    HSV         linear in HSV (shortest hue path)
    Diverging   Moreland's Msh interpolation (e.g. "Cool to Warm")
    Step        constant between control points
Any matplotlib colour map name is accepted as well; "_r" at the end reverses a map.
"""
from __future__ import annotations

import colorsys
import json
from functools import lru_cache
from importlib import resources

import matplotlib
import numpy as np
from matplotlib.colors import Colormap, ListedColormap

N_SAMPLES = 512
_WHITE = np.array([0.95047, 1.0, 1.08883])                  # D65


# Description : ParaView presets {name: {"space", "points"}} (read once).
#@return: dict
@lru_cache(maxsize=1)
def presets() -> dict:
    txt = resources.files(__package__).joinpath("paraview_colormaps.json").read_text("utf-8")
    return json.loads(txt)


# Description : Names of the ParaView colour maps, in the ParaView order.
#@return: list[str]
def paraview_names() -> list[str]:
    return list(presets())


# ---------------------------------------------------------------------------------------
# colour spaces
# ---------------------------------------------------------------------------------------
# Description : sRGB [0, 1] -> CIE L*a*b* (D65).
#@input  : rgb (np.ndarray (..., 3))
#@return: np.ndarray (..., 3)
def rgb_to_lab(rgb: np.ndarray) -> np.ndarray:
    c = np.where(rgb > 0.04045, ((rgb + 0.055) / 1.055) ** 2.4, rgb / 12.92)
    M = np.array([[0.4124, 0.3576, 0.1805], [0.2126, 0.7152, 0.0722],
                  [0.0193, 0.1192, 0.9505]])
    xyz = c @ M.T / _WHITE
    f = np.where(xyz > 0.008856, np.cbrt(xyz), 7.787 * xyz + 16 / 116)
    return np.stack([116 * f[..., 1] - 16, 500 * (f[..., 0] - f[..., 1]),
                     200 * (f[..., 1] - f[..., 2])], axis=-1)


# Description : CIE L*a*b* (D65) -> sRGB [0, 1] (clipped).
#@input  : lab (np.ndarray (..., 3))
#@return: np.ndarray (..., 3)
def lab_to_rgb(lab: np.ndarray) -> np.ndarray:
    fy = (lab[..., 0] + 16) / 116
    f = np.stack([fy + lab[..., 1] / 500, fy, fy - lab[..., 2] / 200], axis=-1)
    xyz = np.where(f ** 3 > 0.008856, f ** 3, (f - 16 / 116) / 7.787) * _WHITE
    Mi = np.array([[3.2406, -1.5372, -0.4986], [-0.9689, 1.8758, 0.0415],
                   [0.0557, -0.2040, 1.0570]])
    c = xyz @ Mi.T
    c = np.where(c > 0.0031308, 1.055 * np.abs(c) ** (1 / 2.4) - 0.055, 12.92 * c)
    return np.clip(c, 0.0, 1.0)


# Description : Moreland's diverging interpolation in Msh between two colours.
#@input  : c1, c2 (np.ndarray (3,)) : RGB end colours
#@input  : t (np.ndarray) : positions in [0, 1]
#@return: np.ndarray (len(t), 3) : RGB
def _msh_interp(c1, c2, t):
    def to_msh(rgb):
        L, a, b = rgb_to_lab(rgb)
        M = np.sqrt(L * L + a * a + b * b)
        s = np.arccos(np.clip(L / M, -1, 1)) if M > 0 else 0.0
        h = np.arctan2(b, a)
        return np.array([M, s, h])

    def to_rgb(msh):
        M, s, h = msh[..., 0], msh[..., 1], msh[..., 2]
        lab = np.stack([M * np.cos(s), M * np.sin(s) * np.cos(h),
                        M * np.sin(s) * np.sin(h)], axis=-1)
        return lab_to_rgb(lab)

    def adjust_hue(msh, m_unsat):
        M, s, h = msh
        if M >= m_unsat - 0.1:
            return h
        spin = s * np.sqrt(m_unsat ** 2 - M ** 2) / (M * np.sin(s))
        return h + spin if h > -np.pi / 3 else h - spin

    m1, m2 = to_msh(np.asarray(c1, float)), to_msh(np.asarray(c2, float))
    out = np.empty((len(t), 3))
    for k, tk in enumerate(t):
        a_, b_, x = m1.copy(), m2.copy(), tk
        if a_[1] > 0.05 and b_[1] > 0.05 and abs(a_[2] - b_[2]) > np.pi / 3:
            mid = max(a_[0], b_[0], 88.0)
            if x < 0.5:
                b_, x = np.array([mid, 0.0, 0.0]), 2 * x
            else:
                a_, x = np.array([mid, 0.0, 0.0]), 2 * x - 1
        if a_[1] < 0.05 < b_[1]:
            a_[2] = adjust_hue(b_, a_[0])
        elif b_[1] < 0.05 < a_[1]:
            b_[2] = adjust_hue(a_, b_[0])
        out[k] = to_rgb((1 - x) * a_ + x * b_)
    return out


# Description : Sample a ParaView preset on N_SAMPLES colours.
#@input  : name (str) : preset name
#@return: np.ndarray (N_SAMPLES, 3) : RGB
def sample_preset(name: str) -> np.ndarray:
    p = presets()[name]
    pts = np.asarray(p["points"], float).reshape(-1, 4)
    x = (pts[:, 0] - pts[0, 0]) / max(pts[-1, 0] - pts[0, 0], 1e-30)
    rgb = pts[:, 1:]
    t = np.linspace(0, 1, N_SAMPLES)
    space = p["space"]
    if len(x) == 1:
        return np.repeat(rgb, N_SAMPLES, axis=0)
    seg = np.clip(np.searchsorted(x, t, side="right") - 1, 0, len(x) - 2)
    if space == "Step":
        return rgb[seg]
    w = ((t - x[seg]) / np.maximum(x[seg + 1] - x[seg], 1e-30)).clip(0, 1)[:, None]
    if space in ("Lab", "CIELAB"):
        lab = rgb_to_lab(rgb)
        return lab_to_rgb((1 - w) * lab[seg] + w * lab[seg + 1])
    if space == "HSV":
        hsv = np.array([colorsys.rgb_to_hsv(*c) for c in rgb])
        h0, h1 = hsv[seg, 0], hsv[seg + 1, 0]
        dh = (h1 - h0 + 0.5) % 1.0 - 0.5                       # shortest hue path
        hh = (h0 + w[:, 0] * dh) % 1.0
        ss = (1 - w[:, 0]) * hsv[seg, 1] + w[:, 0] * hsv[seg + 1, 1]
        vv = (1 - w[:, 0]) * hsv[seg, 2] + w[:, 0] * hsv[seg + 1, 2]
        return np.array([colorsys.hsv_to_rgb(*c) for c in zip(hh, ss, vv)])
    if space == "Diverging":
        out = np.empty((N_SAMPLES, 3))
        for s_ in range(len(x) - 1):
            m = seg == s_
            if m.any():
                out[m] = _msh_interp(rgb[s_], rgb[s_ + 1], w[m, 0])
        return out
    return (1 - w) * rgb[seg] + w * rgb[seg + 1]               # RGB


# Description : Matplotlib colour map from a ParaView or matplotlib name ("_r" = reversed).
#               ParaView names are matched first exactly, then without case.
#@input  : name (str) : colour map name
#@return: matplotlib.colors.Colormap | None (None if unknown)
def get_cmap(name: str) -> Colormap | None:
    rev = name.endswith("_r") and name not in presets() and name not in matplotlib.colormaps
    base = name[:-2] if rev else name
    pv = presets()
    key = base if base in pv else next((k for k in pv if k.lower() == base.lower()), None)
    if key is not None and not (base in matplotlib.colormaps and base not in pv):
        cm = ListedColormap(sample_preset(key), name=key)
        return cm.reversed() if rev else cm
    if base in matplotlib.colormaps:
        cm = matplotlib.colormaps[base]
        return cm.reversed() if rev else cm
    return None


# Description : Text block listing the ParaView colour maps (for the terminal / templates).
#@input  : prefix (str) : prefix of each line
#@input  : width (int) : maximum line length
#@return: str
def names_block(prefix: str = "#   ", width: int = 96) -> str:
    lines, cur = [], prefix
    for n in paraview_names():
        item = f'"{n}"'
        if len(cur) + len(item) + 2 > width and cur != prefix:
            lines.append(cur.rstrip(", "))
            cur = prefix
        cur += item + ", "
    lines.append(cur.rstrip(", "))
    return "\n".join(lines)
