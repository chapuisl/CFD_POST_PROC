"""Colour map choice and the half/half figure."""
from __future__ import annotations

import copy
import sys

import matplotlib.colors as mcolors
import numpy as np
from matplotlib import patheffects
from matplotlib import pyplot as plt
from matplotlib.patches import Rectangle

from .colormaps import get_cmap, paraview_names
from .los_average import fail, paint


# Description : Colour map of figure.cmap (ParaView preset or matplotlib name), asked in the
#               terminal when it is empty.
#@input  : name (str) : figure.cmap
#@return: str : colour map name
def choose_cmap(name: str) -> str:
    if not name:
        if not sys.stdin.isatty():
            fail("figure.cmap is empty and there is no terminal to ask it: set figure.cmap")
        names = paraview_names()
        print()
        print(paint("  ParaView colour maps (any matplotlib name works too, '_r' = reversed):",
                    "bold"))
        w = max(len(n) for n in names) + 6
        per = max(1, 110 // w)
        for i in range(0, len(names), per):
            print("    " + "".join(f"{k + 1:3d}. {names[k]:<{w - 5}}"
                                   for k in range(i, min(i + per, len(names)))))
        ans = input(paint("      number or name [Cool to Warm]: ", "cyan")).strip()
        if ans == "":
            name = "Cool to Warm"
        elif ans.isdigit() and 1 <= int(ans) <= len(names):
            name = names[int(ans) - 1]
        else:
            name = ans
    if get_cmap(name) is None:
        fail(f"unknown colour map '{name}' (les-exp-compare --list-cmaps shows the ParaView "
             "ones; matplotlib names work too)")
    return name


# Description : Threshold of the figure: figure.threshold_min / threshold_max of the job (one
#               value per figure after cli.build_jobs), else figure.threshold (all figures).
#@input  : fg (dict) : figure parameters
#@return: tuple (lo, hi) : bounds (None = no bound), normalised values
def threshold_bounds(fg: dict):
    lo = fg["threshold_min"] if fg["threshold_min"] != "" else None
    hi = fg["threshold_max"] if fg["threshold_max"] != "" else None
    if lo is None and hi is None and fg["threshold"] != "":
        thr = fg["threshold"]
        lo, hi = (thr, None) if not isinstance(thr, list) else (thr[0], thr[1])
    return lo, hi


# Description : White or black for the axis line: mean luminance of the colours displayed
#               in the columns around the axis (data through the colour map, NaN in nan_color,
#               hidden values in threshold_color); black on light colours, white on dark ones.
#@input  : comp (np.ndarray (nz, ny)) : displayed map (NaN where no data / hidden)
#@input  : cmap, norm : colour map and normalisation of the figure
#@input  : fg (dict) : figure parameters
#@input  : hidden (np.ndarray bool | None) : values hidden by the threshold
#@return: str : "w" or "k"
def axis_color(comp, cmap, norm, fg, hidden) -> str:
    c = comp.shape[1] // 2
    band = slice(max(0, c - 3), c + 4)
    v = comp[:, band]
    rgb = np.asarray(cmap(norm(np.ma.masked_invalid(v))))[..., :3]
    rgb[np.isnan(v)] = mcolors.to_rgb(fg["nan_color"])
    if hidden is not None:
        rgb[hidden[:, band]] = mcolors.to_rgb(fg["threshold_color"] or fg["nan_color"])
    lum = (0.2126 * rgb[..., 0] + 0.7152 * rgb[..., 1] + 0.0722 * rgb[..., 2]).mean()
    return "k" if lum > 0.5 else "w"


# Description : Half / half figure: LES on the left, experiment on the right. Below z_cut the
#               experimental half shows the LES geometry (mirrored): fluid in
#               geometry.fluid_color, walls in figure.nan_color.
#@input  : cfg (dict) : parameters
#@input  : les, exp (np.ndarray (nz, nr)) : normalised half maps (NaN = no data)
#@input  : r, zg (np.ndarray) : axes [mm]
#@input  : below (np.ndarray bool (nz,)) : rows below geometry.z_cut
#@input  : geom (np.ndarray bool (nz_below, nr) | None) : fluid mask of the LES below z_cut
#@input  : labels (dict) : 'les', 'exp', 'cbar'
#@input  : drawing (tuple | None) : (rgba, extent, top [mm]) of the burner drawing (below z = 0, and
#                                  the parts of the burner above it)
#@return: list[str] : written files
def plot_comparison(cfg: dict, les, exp, r, zg, below, geom, labels: dict,
                    drawing=None) -> list[str]:
    fg = cfg["figure"]
    comp = np.concatenate([les[:, :0:-1], exp], axis=1)
    res = r[1] - r[0]
    ext = [-r[-1] - res / 2, r[-1] + res / 2, zg[0] - res / 2, zg[-1] + res / 2]
    w = fg["width_in"]
    fig, ax = plt.subplots(figsize=(w, w * (ext[3] - ext[2]) / (ext[1] - ext[0]) + 0.9))
    cmap = copy.copy(get_cmap(fg["cmap"]))
    cmap.set_bad(fg["nan_color"])
    ax.set_facecolor(fg["nan_color"])
    # threshold (normalised values): outside [lo, hi] -> threshold_color (as a ParaView
    # threshold, which removes the cells and shows the background)
    hidden = None
    lo, hi = threshold_bounds(fg)
    if lo is not None or hi is not None:
        hidden = np.zeros(comp.shape, bool)
        if lo is not None:
            hidden |= np.isfinite(comp) & (comp < lo)
        if hi is not None:
            hidden |= np.isfinite(comp) & (comp > hi)
        comp = np.where(hidden, np.nan, comp)
    if fg["log"]:
        # log scale: values below log_min are shown at log_min (only NaN = nan_color)
        comp = np.where(np.isnan(comp), np.nan, np.maximum(comp, fg["log_min"]))
        norm = mcolors.LogNorm(vmin=fg["log_min"], vmax=fg["vmax"])
    else:
        norm = mcolors.Normalize(vmin=0.0, vmax=fg["vmax"])
    im = ax.imshow(np.ma.masked_invalid(comp), origin="lower", extent=ext, cmap=cmap,
                   norm=norm, interpolation="bilinear", aspect="equal", zorder=1)
    if hidden is not None and hidden.any():
        tc = mcolors.to_rgb(fg["threshold_color"] or fg["nan_color"])
        ov = np.zeros(hidden.shape + (4,))
        ov[hidden] = (*tc, 1.0)
        ax.imshow(ov, origin="lower", extent=ext, interpolation="nearest", aspect="equal",
                  zorder=1.5)
    if geom is not None and below.any():
        rgba = np.zeros((zg.size, r.size, 4))
        rgba[below] = np.where(geom[..., None],
                               (*mcolors.to_rgb(cfg["geometry"]["fluid_color"]), 1.0), 0.0)
        ax.imshow(rgba, origin="lower", extent=[-res / 2, ext[1], ext[2], ext[3]],
                  interpolation="nearest", aspect="equal", zorder=2)
    if drawing is not None and ext[2] < 0:
        rgb, dext, _ = drawing
        dim = ax.imshow(rgb, origin="upper", extent=dext, interpolation="bilinear",
                        aspect="equal", zorder=3)
        top = min(dext[3], ext[3])                      # parts above z = 0 (injector lip)
        dim.set_clip_path(Rectangle((ext[0], ext[2]), ext[1] - ext[0], top - ext[2],
                                    transform=ax.transData))
    ax.set_xlim(ext[0], ext[1])
    ax.set_ylim(ext[2], ext[3])

    # axis: simple dashed line over the whole height (burner included), white or black
    # depending on the colours shown along the axis (colour map, nan / threshold colour)
    ax.plot([0, 0], [ext[2], ext[3]], color=axis_color(comp, cmap, norm, fg, hidden),
            lw=1.0, ls="--", zorder=6)
    kw = dict(transform=ax.transAxes, color="w", fontsize=11, va="top", fontweight="bold",
              path_effects=[patheffects.withStroke(linewidth=2.0, foreground="k")])
    ax.text(0.03, 0.97, labels["les"], ha="left", **kw)
    ax.text(0.97, 0.97, labels["exp"], ha="right", **kw)
    ax.set_xlabel(fg["xlabel"])
    ax.set_ylabel("z [mm]")
    if fg["title"]:
        ax.set_title(fg["title"])
    cb = fig.colorbar(im, ax=ax, shrink=0.85, pad=0.02)
    cb.set_label(labels["cbar"])
    fig.tight_layout()
    out = cfg["paths"]["output"]
    files = []
    for fmt in fg["formats"]:
        fig.savefig(f"{out}.{fmt}", dpi=fg["dpi"], bbox_inches="tight")
        files.append(f"{out}.{fmt}")
    plt.close(fig)
    return files
