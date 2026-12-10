"""Command line: les-exp-compare parameters.toml"""
from __future__ import annotations

import argparse
import json
import os
import time

import h5py
import numpy as np
from scipy.ndimage import gaussian_filter

from . import __version__, config
from . import los_average as los
from .burner import load_burner
from .calibration import apply_h, calibrate, plot_calibration
from .figure import choose_cmap, plot_comparison
from .images import read_image
from .los_average import banner, done, fail, info, paint, warn
from .processing import (abel_invert, compute_los, half, normalise, read_los_file,
                         resample_exp, symmetry_axis, to_grid)

N_STEPS = 5


# Description : Parse the command-line arguments.
#@input  : argv (list[str] | None) : arguments
#@return: argparse.Namespace
def parse_arguments(argv=None) -> argparse.Namespace:
    p = argparse.ArgumentParser(
        prog="les-exp-compare",
        description="Half/half comparison image: LES (left) vs experiment (right). "
                    "All the settings are in a TOML parameter file.")
    p.add_argument("params", nargs="?", default="parameters.toml",
                   help="parameter file (default: ./parameters.toml)")
    p.add_argument("--init", action="store_true",
                   help="write a commented parameter template to PARAMS and exit")
    p.add_argument("--calib-only", action="store_true",
                   help="only the calibration (check <output>_calib.png)")
    p.add_argument("--version", action="version", version=f"%(prog)s {__version__}")
    return p.parse_args(argv)


# Description : Extent of an experimental image in physical coordinates.
#@input  : shape (tuple) : image shape (H, W)
#@input  : cal (dict) : calibration
#@return: tuple (half width [mm], (z_min, z_max) [mm])
def image_extent(shape, cal: dict):
    H_, W_ = shape
    corners = np.array([[0, 0], [W_, 0], [0, H_], [W_, H_]], np.float64)
    inv = np.linalg.inv(np.asarray(cal["H"]))
    d = (apply_h(inv, corners) - np.asarray(cal["centre_mm"])) @ np.asarray(cal["R"])
    return min(-d[:, 0].min(), d[:, 0].max()), (d[:, 1].min() + cal["zc_mm"],
                                                 d[:, 1].max() + cal["zc_mm"])


# Description : Program entry point.
#@input  : argv (list[str] | None) : command-line arguments
#@return: int : exit status
def main(argv=None) -> int:
    args = parse_arguments(argv)
    if args.init:
        config.write_template(args.params)
        print(paint(f"✔ template written: {args.params}", "green"))
        return 0
    cfg = config.load(args.params)
    P, dom, ex, le, pr = (cfg[k] for k in ("paths", "domain", "experiment", "les", "processing"))
    los.N_STEPS = 1 if args.calib_only else N_STEPS
    t_total = time.perf_counter()
    banner(f"les-exp-compare {__version__}  ·  LES / experiment comparison")
    info("Parameters", cfg["file"])
    out_dir = os.path.dirname(P["output"])
    if out_dir:
        os.makedirs(out_dir, exist_ok=True)

    if not args.calib_only:
        config.check_run(cfg)
        cfg["figure"]["cmap"] = choose_cmap(cfg["figure"]["cmap"])
        info("Mode", {"los": "line of sight (LES integrated along x)",
                      "abel": f"Abel inversion of both maps (reg = {pr['abel_reg']:g})"}
             [pr["mode"]])
        info("Colour map", cfg["figure"]["cmap"])

    # 1. calibration --------------------------------------------------------------------
    t = los.step(1, "Calibration")
    cal, target = calibrate(cfg)
    if target is not None:
        plot_calibration(P["output"] + "_calib.png", target, cal)
        info("Check figure", P["output"] + "_calib.png")
    done("Calibration ready", t)
    if args.calib_only:
        return 0

    # 2. experimental image -------------------------------------------------------------
    t = los.step(2, "Experimental image")
    img, nf = read_image(P["experiment"], ex["channel"])
    info("Image", f"{os.path.basename(P['experiment'])}  {img.shape[1]} x {img.shape[0]} px, "
                  f"{nf} frame(s) averaged")
    if list(img.shape) != list(cal["image_shape"]):
        warn(f"image size {img.shape} differs from the target {tuple(cal['image_shape'])}: "
             "is it the same camera?")
    if P["background"]:
        bg, _ = read_image(P["background"], ex["channel"])
        img = img - bg
        info("Background", os.path.basename(P["background"]))
    if not ex["keep_negative"]:
        info("Negative pixels", f"{100 * (img < 0).mean():.1f} % set to 0")
        img = np.maximum(img, 0.0)
    exp_r, exp_z = image_extent(img.shape, cal)
    info("Image extent", f"|y| <= {exp_r:.1f} mm, z = [{exp_z[0]:.1f}, {exp_z[1]:.1f}] mm")
    done("Image loaded", t)

    # 3. LES ----------------------------------------------------------------------------
    t = los.step(3, f"LES line-of-sight map of '{le['field']}'")
    if P["los_file"]:
        ys, zs, lv = read_los_file(P["los_file"], le["field"])
        info("LOS file", P["los_file"])
    else:
        z_hi = dom["z_max"] if dom["z_max"] is not None else exp_z[1]
        ys, zs, lv, path = compute_los(cfg, dom["z_min"] - 1.0, z_hi + 1.0)
        info("LOS file written", f"{path}  (reuse it: paths.los_file)")
    if le["mirror"]:
        ys, lv = -ys[::-1], lv[:, ::-1]
    info("LES extent", f"y = [{ys[0]:.1f}, {ys[-1]:.1f}] mm, z = [{zs[0]:.1f}, {zs[-1]:.1f}] mm")
    if zs[0] > dom["z_min"] + 1e-6:
        warn(f"the LES map starts at z = {zs[0]:.1f} mm > domain.z_min = {dom['z_min']} mm "
             "(recompute the LOS file with a lower window)")
    done("LES map ready", t)

    # 4. common grid + processing ------------------------------------------------------
    t = los.step(4, "Common grid and processing")
    res = dom["res_mm"]
    rmax = dom["r_max"] if dom["r_max"] is not None else min(exp_r, -ys[0], ys[-1])
    zmax = dom["z_max"] if dom["z_max"] is not None else min(exp_z[1], zs[-1])
    if rmax <= 0 or zmax <= dom["z_min"]:
        fail(f"empty domain (r_max = {rmax:.2f}, z = [{dom['z_min']}, {zmax:.2f}] mm)")
    nr = int(np.floor(rmax / res)) + 1
    r = np.arange(nr) * res
    yg = np.concatenate([-r[:0:-1], r])
    zg = dom["z_min"] + np.arange(int(np.floor((zmax - dom["z_min"]) / res + 1e-9)) + 1) * res
    info("Grid", f"|y| <= {r[-1]:.2f} mm, z = [{zg[0]:.2f}, {zg[-1]:.2f}] mm, "
                 f"{yg.size} x {zg.size} points ({res} mm)")

    E = resample_exp(img, cal, yg, zg)
    if ex["mirror"]:
        E = E[:, ::-1]
    no_exp = zg < ex["z_min"]
    E[no_exp] = np.nan
    s = symmetry_axis(E, yg)
    info("Exp. symmetry axis", f"y = {s:+.2f} mm from the target centre"
                               + ("  -> applied" if ex["recenter"] else ""))
    if ex["recenter"] and s != 0.0:
        E = np.array([np.interp(yg + s, yg, row, left=np.nan, right=np.nan) for row in E])
    L = to_grid(ys, zs, lv, yg, zg)
    if pr["smooth_mm"] > 0:
        sig = pr["smooth_mm"] / res
        E = np.where(np.isnan(E), np.nan, gaussian_filter(np.nan_to_num(E), sig))
        L = np.where(np.isnan(L), np.nan, gaussian_filter(np.nan_to_num(L), sig))
        info("Smoothing", f"{pr['smooth_mm']} mm on both maps")

    Eh = half(E, nr, ex["side"])
    Lh = half(L, nr, le["side"])
    info("Halves", f"LES: {le['side']}, experiment: {ex['side']}")
    if pr["mode"] == "abel":
        nanE, nanL = np.isnan(Eh), np.isnan(Lh)
        Eh = np.maximum(abel_invert(Eh, res, pr["abel_reg"]), 0.0)
        Lh = np.maximum(abel_invert(Lh, res, pr["abel_reg"]), 0.0)
        Eh[nanE], Lh[nanL] = np.nan, np.nan
        info("Abel inversion", f"{nr} radii, Tikhonov reg = {pr['abel_reg']:g} (both maps)")
    En, fe = normalise(Eh, pr["norm"], pr["percentile"])
    Ln, fl = normalise(Lh, pr["norm"], pr["percentile"])
    info("Normalisation", f"{pr['norm']}: LES / {fl:.4g}, exp. / {fe:.4g}")

    burner = load_burner(cfg) if zg[0] < 0 else None
    if burner is not None:
        _, bext, binfo = burner
        info("Burner drawing", f"{os.path.basename(P['burner'])}: y = [{bext[0]:.1f}, "
                               f"{bext[1]:.1f}] mm, z = [{bext[2]:.1f}, {bext[3]:.1f}] mm "
                               f"({binfo['mode']}), drawn on: {cfg['burner']['draw_on']}")
    done("Maps ready", t)

    # 5. outputs ------------------------------------------------------------------------
    t = los.step(5, "Figure and data")
    labels = dict(les=le["label"] or f"LES ({le['field']})", exp=ex["label"],
                  cbar=cfg["figure"]["cbar_label"] or (
                      "normalised radial field [-]" if pr["mode"] == "abel"
                      else "normalised line-of-sight intensity [-]"))
    files = plot_comparison(cfg, Ln, En, r, zg, burner, labels)
    with h5py.File(P["output"] + "_data.h5", "w") as f:
        f["r_mm"], f["z_mm"], f["y_mm"] = r, zg, yg
        f["les_half"], f["exp_half"] = Ln, En
        f["les_map_los"], f["exp_map_los"] = L, E
        f.attrs.update(mode=pr["mode"], field=le["field"], experiment=P["experiment"],
                       norm=pr["norm"], les_factor=fl, exp_factor=fe, abel_reg=pr["abel_reg"],
                       calib=json.dumps(cal), parameters=json.dumps(cfg, default=str))
    files.append(P["output"] + "_data.h5")
    for fn in files:
        info("Written", fn)
    done("Outputs written", t)

    print()
    print(paint("─" * 72, "cyan"))
    print(paint("  ✔ Completed", "bold", "green")
          + paint(f" in {time.perf_counter() - t_total:.1f} s", "green"))
    print(paint("─" * 72, "cyan"))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
