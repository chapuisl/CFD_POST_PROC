"""Colour map choice and the half/half figure."""
from __future__ import annotations

import copy
import sys

import matplotlib
import numpy as np
from matplotlib import pyplot as plt
from matplotlib.patches import Rectangle

from .los_average import fail, paint

CMAPS = ["inferno", "magma", "viridis", "plasma", "hot", "jet", "turbo", "gray", "cividis",
         "Spectral_r"]


# Description : Colour map of figure.cmap, asked in the terminal when it is empty.
#@input  : name (str) : figure.cmap
#@return: str : colour map name
def choose_cmap(name: str) -> str:
    if not name:
        if not sys.stdin.isatty():
            fail("figure.cmap is empty and there is no terminal to ask it: set figure.cmap")
        print()
        print(paint("  Colour map of the figure:", "bold"))
        for i, c in enumerate(CMAPS, 1):
            print(f"      {i:2d}. {c}")
        ans = input(paint("      number or any matplotlib name [1]: ", "cyan")).strip()
        if ans == "":
            name = CMAPS[0]
        elif ans.isdigit() and 1 <= int(ans) <= len(CMAPS):
            name = CMAPS[int(ans) - 1]
        else:
            name = ans
    if name not in matplotlib.colormaps:
        fail(f"unknown colour map '{name}'")
    return name


# Description : Half / half figure: LES on the left, experiment on the right, burner drawing
#               below z = 0 on the half(s) chosen by burner.draw_on.
#@input  : cfg (dict) : parameters
#@input  : les, exp (np.ndarray (nz, nr)) : normalised half maps (NaN = no data)
#@input  : r, zg (np.ndarray) : axes [mm]
#@input  : burner (tuple | None) : (rgba, extent, info) of burner.load_burner
#@input  : labels (dict) : 'les', 'exp', 'cbar'
#@return: list[str] : written files
def plot_comparison(cfg: dict, les, exp, r, zg, burner, labels: dict) -> list[str]:
    fg = cfg["figure"]
    comp = np.concatenate([les[:, :0:-1], exp], axis=1)
    res = r[1] - r[0]
    ext = [-r[-1] - res / 2, r[-1] + res / 2, zg[0] - res / 2, zg[-1] + res / 2]
    w = fg["width_in"]
    fig, ax = plt.subplots(figsize=(w, w * (ext[3] - ext[2]) / (ext[1] - ext[0]) + 0.9))
    cmap = copy.copy(matplotlib.colormaps[fg["cmap"]])
    cmap.set_bad(fg["nan_color"])
    ax.set_facecolor(fg["nan_color"])
    im = ax.imshow(np.ma.masked_invalid(comp), origin="lower", extent=ext, cmap=cmap,
                   vmin=0.0, vmax=fg["vmax"], interpolation="bilinear", aspect="equal")

    if burner is not None and zg[0] < 0:
        rgba, bext, _ = burner
        where = cfg["burner"]["draw_on"]
        x0 = {"exp": 0.0, "les": ext[0], "both": ext[0]}[where]
        x1 = {"exp": ext[1], "les": 0.0, "both": ext[1]}[where]
        bim = ax.imshow(rgba, extent=bext, origin="upper", interpolation="bilinear",
                        zorder=3)
        clip = Rectangle((x0, ext[2]), x1 - x0, 0.0 - ext[2], transform=ax.transData)
        bim.set_clip_path(clip)
        ax.axhline(0.0, color="0.5", lw=0.5, zorder=4)
    ax.set_xlim(ext[0], ext[1])
    ax.set_ylim(ext[2], ext[3])

    z_axis = max(cfg["experiment"]["z_min"], ext[2])
    ax.plot([0, 0], [z_axis, ext[3]], color="w", lw=0.8, ls="--", alpha=0.8, zorder=5)
    kw = dict(transform=ax.transAxes, color="w", fontsize=11, va="top", fontweight="bold")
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
