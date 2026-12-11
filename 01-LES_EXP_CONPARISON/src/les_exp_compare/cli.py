"""Command line: les-exp-compare parameters.toml"""
from __future__ import annotations

import argparse
import copy
import json
import os
import time

import h5py
import numpy as np
from scipy.ndimage import gaussian_filter

from . import __version__, config
from . import los_average as los
from .burner import les_injector_width, load_drawing
from .calibration import apply_h, calibrate, plot_calibration
from .figure import choose_cmap, plot_comparison
from .images import read_image
from .los_average import banner, done, fail, info, paint, warn
from .processing import (abel_invert, compute_les, detect_backplane, half, has_field,
                         normalise, read_map_file, resample_exp, symmetry_axis, to_grid,
                         to_mole_name)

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
    p.add_argument("--init", action="store_const", const="simple", dest="init",
                   help="write the SIMPLE parameter template (essential settings) to PARAMS")
    p.add_argument("--init-full", action="store_const", const="full", dest="init",
                   help="write the FULL parameter template (every setting) to PARAMS")
    p.add_argument("--list-cmaps", action="store_true",
                   help="list the ParaView colour maps and exit")
    p.add_argument("--recalibrate", action="store_true",
                   help="place z = 0 and the axis again (ignores the saved calibration)")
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
    y = d[:, 0] - cal.get("y0_mm", 0.0)
    return min(-y.min(), y.max()), (d[:, 1].min() + cal["zc_mm"], d[:, 1].max() + cal["zc_mm"])


# Description : Largest r where the experimental image covers the half(s) used, on every row
#               where it covers the axis (so that the image fills the figure up to its edges).
#@input  : E (np.ndarray (nz, 2*nr-1)) : experimental map on the symmetric grid
#@input  : nr (int) : number of radii
#@input  : side (str) : 'right', 'left' or 'mean'
#@return: int : number of radii fully covered (0 if none)
def exp_coverage(E: np.ndarray, nr: int, side: str) -> int:
    n_ok = nr
    for sd in (("right", "left") if side == "mean" else (side,)):
        Hm = half(E, nr, sd)
        rows = np.isfinite(Hm[:, 0])
        if not rows.any():
            return 0
        bad = ~np.isfinite(Hm[rows])
        first_bad = np.where(bad.any(axis=1), bad.argmax(axis=1), nr)
        n_ok = min(n_ok, int(first_bad.min()))
    return n_ok


# Description : CUT file to reuse: paths.cut_file, else CUT_<name>.h5 next to the LOS file or
#               in paths.los_out_dir.
#@input  : cfg (dict) : parameters
#@return: str : path ('' if none contains the field)
def find_cut_file(cfg: dict) -> str:
    P, field = cfg["paths"], cfg["les"]["field"]
    cands = [P["cut_file"]]
    if P["los_file"]:
        d, b = os.path.split(P["los_file"])
        cands.append(os.path.join(d, "CUT_" + b[4:] if b.startswith("LOS_") else "CUT_" + b))
    if P["solution"]:
        name = os.path.splitext(os.path.basename(P["solution"]))[0]
        cands.append(os.path.join(P["los_out_dir"], f"CUT_{name}.h5"))
    for c in cands:
        if c and os.path.isfile(c) and has_field(c, field):
            return c
    if P["cut_file"]:
        fail(f"paths.cut_file does not contain '{field}': {P['cut_file']}")
    return ""


# Description : LES maps: line of sight (all z) and plane x = 0 (below geometry.z_cut).
#@input  : cfg (dict) : parameters
#@return: tuple (los (ys, zs, val, frac), cut (ys, zs, val, frac) or None)
def les_maps(cfg: dict):
    P, dom, le, geo = cfg["paths"], cfg["domain"], cfg["les"], cfg["geometry"]
    z_cut = geo["z_cut"]
    want_cut = dom["z_min"] is None or dom["z_min"] < z_cut
    los_map = cut_map = None
    if P["los_file"]:
        if has_field(P["los_file"], le["field"]) or not (P["mesh"] and P["solution"]):
            los_map = read_map_file(P["los_file"], le["field"])[:4]
            info("LOS file", P["los_file"])
            cfg["_los_used"] = P["los_file"]
        else:
            info("LOS file", f"{P['los_file']} has no '{le['field']}': recomputed with all "
                             "the fields")
    cut_path = find_cut_file(cfg) if want_cut else ""
    if cut_path:
        cut_map = read_map_file(cut_path, le["field"])[:4]
        top = dom["z_max"] if dom["z_max"] is not None else (
            los_map[1][-1] if los_map is not None else cut_map[1][-1])
        if cut_map[1][-1] < top - 1.0 and P["mesh"] and P["solution"]:
            info("Cut file (x = 0)", f"{cut_path} stops at z = {cut_map[1][-1]:.1f} mm "
                                     f"< {top:.1f} mm: recomputed on the whole height")
            cut_map = None
        else:
            info("Cut file (x = 0)", cut_path)
    need_los, need_cut = los_map is None, want_cut and cut_map is None
    if need_cut and not need_los and not (P["mesh"] and P["solution"]):
        warn("no CUT file and no mesh/solution: the line of sight is shown below z_cut "
             "(the injector is not reconstructed)")
        need_cut = False
    if need_los or need_cut:
        what = " + ".join(n for n, f in (("line of sight", need_los),
                                         ("plane x = 0", need_cut)) if f)
        info("Computed", what)
        res = compute_les(cfg, need_los, need_cut, dom["z_min"], dom["z_max"], z_cut)
        if "los" in res:
            los_map = res["los"][:4]
            cfg["_los_used"] = res["los"][4]
            info("LOS file written", f"{res['los'][4]}  (reuse it: paths.los_file)")
        if "cut" in res:
            cut_map = res["cut"][:4]
            info("Cut file written", res["cut"][4])
    if cut_map is not None and cut_map[1][0] > (dom["z_min"] if dom["z_min"] is not None
                                                else los_map[1][0]) + 1e-6:
        warn(f"the cut file starts at z = {cut_map[1][0]:.1f} mm: delete it to recompute it "
             "down to domain.z_min")
    return los_map, cut_map


# Description : One comparison figure (steps 2 to 5) for one experimental image and one field.
#@input  : cfg (dict) : parameters of the job (paths.experiment, paths.output, les.field and
#                       figure.cmap set)
#@input  : cal (dict) : calibration
#@return: None
def run_job(cfg: dict, cal: dict) -> None:
    P, dom, ex, le, pr, geo = (cfg[k] for k in ("paths", "domain", "experiment", "les",
                                                 "processing", "geometry"))
    os.makedirs(os.path.dirname(P["output"]) or ".", exist_ok=True)
    # 2. experimental image -------------------------------------------------------------
    t = los.step(2, "Experimental image")
    img, nf = read_image(P["experiment"], ex["channel"])
    info("Image", f"{os.path.basename(P['experiment'])}  {img.shape[1]} x {img.shape[0]} px, "
                  f"{nf} frame(s) averaged")
    if list(img.shape) != list(cal["image_shape"]):
        fail(f"the experimental image is {img.shape[1]} x {img.shape[0]} px but the calibration "
             f"target ({os.path.basename(cal['target'])}) is {cal['image_shape'][1]} x "
             f"{cal['image_shape'][0]} px: not the same camera. Use the target of this camera "
             "in paths.target and its own file in paths.calibration")
    if P["background"]:
        bg, _ = read_image(P["background"], ex["channel"])
        img = img - bg
        info("Background", os.path.basename(P["background"]))
    if not ex["keep_negative"]:
        info("Negative pixels", f"{100 * (img < 0).mean():.1f} % set to 0")
        img = np.maximum(img, 0.0)
    exp_r, exp_z = image_extent(img.shape, cal)
    info("Image extent", f"|y| <= {exp_r:.1f} mm, z = [{exp_z[0]:.1f}, {exp_z[1]:.1f}] mm")
    if exp_r <= 0 or exp_z[1] <= ex["z_min"]:
        fail("the axis or z = 0 is outside the experimental image: check the calibration "
             f"({cfg['_calib_png']}) and calibration.zc_mm")
    done("Image loaded", t)

    # 3. LES ----------------------------------------------------------------------------
    t = los.step(3, f"LES maps of '{le['field']}'")
    (ys, zs, lv, _), cut = les_maps(cfg)
    # z = 0 of the figure = chamber back plane, taken on the LES (same reference as the
    # experiment, where z = 0 is the chamber back plane too)
    z0 = geo["les_z0"]
    if z0 == "auto":
        z0 = detect_backplane(cut[0], cut[1], cut[3]) if cut is not None else None
        if z0 is None:
            warn("chamber back plane not found in the LES cut: no shift (set geometry.les_z0)")
            z0 = 0.0
        else:
            info("LES back plane", f"detected at z = {z0:+.2f} mm in the LES coordinates")
    if z0 != 0.0:
        zs = zs - z0
        if cut is not None:
            cut = (cut[0], cut[1] - z0, cut[2], cut[3])
        info("LES shift", f"z_LES - ({z0:+.2f}) mm: z = 0 is the chamber back plane")
    if le["mirror"]:
        ys, lv = -ys[::-1], lv[:, ::-1]
        if cut is not None:
            cut = (-cut[0][::-1], cut[1], cut[2][:, ::-1], cut[3][:, ::-1])
    info("LES extent", f"y = [{ys[0]:.1f}, {ys[-1]:.1f}] mm, z = [{zs[0]:.1f}, {zs[-1]:.1f}] mm")
    done("LES maps ready", t)

    # 4. common grid (lengths from the LES) + processing ---------------------------------
    t = los.step(4, "Common grid and processing")
    res = dom["res_mm"]
    if dom["r_max"] is not None:
        rmax = dom["r_max"]
    else:                                          # LES half width, within the camera field
        rmax = min(-ys[0], ys[-1], exp_r)
        info("r_max", f"{rmax:.2f} mm (LES: {min(-ys[0], ys[-1]):.2f} mm, "
                      f"experimental image: {exp_r:.2f} mm)")
    zmin = dom["z_min"] if dom["z_min"] is not None else zs[0]
    zmax = dom["z_max"] if dom["z_max"] is not None else zs[-1]
    if rmax <= 0 or zmax <= zmin:
        fail(f"empty domain (r_max = {rmax:.2f}, z = [{zmin:.2f}, {zmax:.2f}] mm)")
    nr = int(np.floor(rmax / res)) + 1
    r = np.arange(nr) * res
    yg = np.concatenate([-r[:0:-1], r])
    zg = zmin + np.arange(int(np.floor((zmax - zmin) / res + 1e-9)) + 1) * res
    info("Grid", f"|y| <= {r[-1]:.2f} mm, z = [{zg[0]:.2f}, {zg[-1]:.2f}] mm, "
                 f"{yg.size} x {zg.size} points ({res} mm)  (lengths of the LES)")
    drawing_mode = geo["below"] == "drawing"
    if drawing_mode:
        below = np.zeros(zg.size, bool)              # no LES / exp. data below z = 0
    else:
        below = zg < geo["z_cut"] if cut is not None else np.zeros(zg.size, bool)

    E = resample_exp(img, cal, yg, zg)
    if ex["mirror"]:
        E = E[:, ::-1]
    E[zg < max(ex["z_min"], 0.0 if geo["below"] == "drawing" else ex["z_min"])] = np.nan
    n_ok = exp_coverage(E, nr, ex["side"])
    if n_ok < nr:
        if dom["r_max"] is None and n_ok > 1:                     # crop to the image
            c = nr - 1
            E = E[:, c - n_ok + 1:c + n_ok]
            nr, r = n_ok, r[:n_ok]
            yg = np.concatenate([-r[:0:-1], r])
            info("r_max", f"{r[-1]:.2f} mm: cropped to the part fully covered by the "
                          "experimental image")
        else:
            warn(f"the experimental image covers |y| <= {r[max(n_ok - 1, 0)]:.2f} mm only on "
                 "some rows: beyond, nan_color")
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
    Eh[below] = np.nan
    if drawing_mode:
        Lh[zg < 0.0] = np.nan
        # first rows above the back plane can fall in the wall (cell size, shift of z = 0):
        # filled with the first fluid value above, over 1 mm at most
        rows = np.flatnonzero((zg >= 0.0) & (zg < 1.0))
        for k in rows[::-1]:
            if k + 1 < zg.size:
                Lh[k] = np.where(np.isnan(Lh[k]), Lh[k + 1], Lh[k])
    En, fe = normalise(Eh, pr["norm"], pr["percentile"])
    Ln, fl = normalise(np.where(below[:, None], np.nan, Lh), pr["norm"], pr["percentile"])

    fluid_half = None
    Ch = np.full_like(Ln, np.nan)
    if below.any():
        # fluid / solid from the plane x = 0; the field keeps all its values, only the walls
        # are blanked (NaN -> nan_color)
        Fm = to_grid(cut[0], cut[1], cut[3], yg, zg[below]) > 0.5
        if geo["les_below"] == "cut":
            C = to_grid(cut[0], cut[1], cut[2], yg, zg[below])
        else:
            C = L[below].copy()
        C[~Fm] = np.nan                                               # walls only
        Ch[below] = half(C, nr, le["side"])
        if geo["below_norm"] == "own":                                # own maximum below
            src = Ch[below]
        elif geo["les_below"] == "cut":                               # max of the cut x = 0
            Call = to_grid(cut[0], cut[1], cut[2], yg, zg)            # on the whole height
            src = half(Call, nr, le["side"])
        else:
            src = None                                                # LOS: same factor
        if src is None:
            ref_below = fl
        else:
            cmax = np.nanmax(src) if np.isfinite(src).any() else 0.0
            ref_below = cmax if cmax > 0 else 1.0
        Ch[below] /= ref_below
        Ln[below] = Ch[below]
        fluid_half = half(np.where(Fm, 1.0, 0.0), nr, le["side"]) > 0.5
        sat = 100 * np.mean(Ch[below][np.isfinite(Ch[below])] > cfg["figure"]["vmax"]) \
            if np.isfinite(Ch[below]).any() else 0.0
        info("Below z_cut", f"z < {geo['z_cut']} mm: LES {geo['les_below']} "
                            f"({'plane x = 0' if geo['les_below'] == 'cut' else 'line of sight'}),"
                            f" walls blanked, scale: {geo['below_norm']}"
                            f" (reference {ref_below:.4g})"
                            + (f" ({sat:.1f} % above vmax)" if sat > 0 else ""))
        if geo["exp_mirror"]:
            info("Exp. below z_cut", "mirrored LES geometry (fluid in "
                                     f"{geo['fluid_color']})")
    drawing = None
    if drawing_mode and zg[0] < 0:
        w_les, c_les = les_injector_width(cut) if cut is not None else (None, None)
        if le["mirror"] and c_les is not None:
            c_les = -c_les
        w = cfg["burner"]["injector_width_mm"]
        if w == "auto":
            if w_les is None:
                fail('injector width not found in the LES cut: set burner.injector_width_mm')
            w = w_les
            src_w = "LES injector passage at the back plane"
        else:
            src_w = "burner.injector_width_mm"
        y_c = cfg["burner"]["center"]
        if y_c == "auto":
            y_c = c_les if c_les is not None else 0.0
        info("Injector axis", f"y = {y_c:+.3f} mm (burner.center = "
                              f"{cfg['burner']['center']!r}; LES injector centre "
                              + (f"{c_les:+.3f} mm)" if c_les is not None else "not found)"))
        rgb, dext, dinf = load_drawing(cfg, float(w), r[-1] + res, zg[0], float(y_c))
        drawing = (rgb, dext, dinf["top_mm"])
        info("Burner drawing", f"{os.path.basename(dinf['path'])}: z = 0 at row "
                               f"{dinf['z0_row']}, injector body {dinf['width_px']} px = "
                               f"{w:.2f} mm ({src_w}), {dinf['scale_px_mm']:.2f} px/mm, "
                               f"z down to {zg[0]:.1f} mm")
    info("Normalisation", f"{pr['norm']}: LES / {fl:.4g}, exp. / {fe:.4g}")
    done("Maps ready", t)

    # 5. outputs ------------------------------------------------------------------------
    t = los.step(5, "Figure and data")
    labels = dict(les=le["label"] or f"LES ({le['field']})", exp=ex["label"],
                  cbar=cfg["figure"]["cbar_label"] or (
                      "normalised radial field [-]" if pr["mode"] == "abel"
                      else "normalised line-of-sight intensity [-]"))
    geom = fluid_half if (fluid_half is not None and geo["exp_mirror"]) else None
    files = plot_comparison(cfg, Ln, En, r, zg, below, geom, labels, drawing)
    with h5py.File(P["output"] + "_data.h5", "w") as f:
        f["r_mm"], f["z_mm"], f["y_mm"] = r, zg, yg
        f["les_half"], f["exp_half"] = Ln, En
        f["les_map_los"], f["exp_map"] = L, E
        if fluid_half is not None:
            f["z_cut_mm"] = zg[below]
            f["les_cut_half"] = Ch[below]
            f["fluid_half"] = fluid_half.astype(np.uint8)
        f.attrs.update(mode=pr["mode"], field=le["field"], experiment=P["experiment"],
                       norm=pr["norm"], les_factor=fl, exp_factor=fe, abel_reg=pr["abel_reg"],
                       calib=json.dumps(cal), parameters=json.dumps(cfg, default=str))
    files.append(P["output"] + "_data.h5")
    for fn in files:
        info("Written", fn)
    done("Outputs written", t)


# Description : List of the jobs of a run: experiment_file, les.field, figure.cmap and
#               figure.threshold_min / threshold_max are each a value or a list; lists are
#               paired by position (a single value is used for every
#               job). Fields are shown as mole fractions (Y... -> X...) when les.fraction = "X".
#@input  : cfg (dict) : parameters
#@return: list[dict] : jobs (experiment path, field, cmap, output prefix)
def build_jobs(cfg: dict) -> list[dict]:
    P, le, fg = cfg["paths"], cfg["les"], cfg["figure"]
    files = P["experiment_file"] if isinstance(P["experiment_file"], list) else [P["experiment_file"]]
    if P["experiment"] and files == [""]:
        files = [P["experiment"]]
    files = [f if os.path.isabs(f) else os.path.normpath(os.path.join(P["experiment_folder"], f))
             for f in files]
    fields = le["field"] if isinstance(le["field"], list) else [le["field"]]
    cmaps = fg["cmap"] if isinstance(fg["cmap"], list) else [fg["cmap"]]
    tmin = fg["threshold_min"] if isinstance(fg["threshold_min"], list) else [fg["threshold_min"]]
    tmax = fg["threshold_max"] if isinstance(fg["threshold_max"], list) else [fg["threshold_max"]]
    n = max(len(files), len(fields), len(cmaps), len(tmin), len(tmax))
    for name, lst in (("paths.experiment_file", files), ("les.field", fields),
                      ("figure.cmap", cmaps), ("figure.threshold_min", tmin),
                      ("figure.threshold_max", tmax)):
        if len(lst) not in (1, n):
            fail(f"{name} has {len(lst)} values: give 1 value or {n} (lists are paired "
                 "by position)")
    jobs = []
    for k in range(n):
        f = files[k if len(files) > 1 else 0]
        field = fields[k if len(fields) > 1 else 0]
        if not f or not field:
            fail("paths.experiment_file and les.field must not be empty")
        shown = to_mole_name(field) if le["fraction"] == "X" else field
        stem = os.path.splitext(os.path.basename(f))[0]
        suffix = ("_abel" if cfg["processing"]["mode"] == "abel" else "") + \
                 ("_log" if fg["log"] else "")
        out = P["output"] if (P["output"] and n == 1) else \
            os.path.join(P["output_folder"], f"{stem}_{shown}{suffix}")
        jobs.append(dict(experiment=f, field=shown, cmap=cmaps[k if len(cmaps) > 1 else 0],
                         threshold_min=tmin[k if len(tmin) > 1 else 0],
                         threshold_max=tmax[k if len(tmax) > 1 else 0], output=out))
    return jobs


# Description : Program entry point: calibration once, then one figure per job.
#@input  : argv (list[str] | None) : command-line arguments
#@return: int : exit status
def main(argv=None) -> int:
    args = parse_arguments(argv)
    if args.list_cmaps:
        from .colormaps import names_block
        print(paint("ParaView colour maps (figure.cmap); any matplotlib name works too, "
                    "'_r' = reversed:", "bold"))
        print(names_block("  "))
        return 0
    if args.init:
        config.write_template(args.params, args.init)
        print(paint(f"✔ {args.init} template written: {args.params}", "green"))
        return 0
    cfg = config.load(args.params)
    cfg["_recalibrate"] = args.recalibrate
    P, pr = cfg["paths"], cfg["processing"]
    los.N_STEPS = N_STEPS
    t_total = time.perf_counter()
    banner(f"les-exp-compare {__version__}  ·  LES / experiment comparison")
    info("Parameters", cfg["file"])
    os.makedirs(P["output_folder"], exist_ok=True)

    jobs = []
    if not args.calib_only:
        config.check_run(cfg)
        jobs = build_jobs(cfg)
        asked = {}
        for j in jobs:                                   # each empty cmap asked once per field
            if not j["cmap"]:
                j["cmap"] = asked.setdefault(j["field"], choose_cmap(""))
            else:
                j["cmap"] = choose_cmap(j["cmap"])
        info("Mode", {"los": "line of sight (LES integrated along x)",
                      "abel": f"Abel inversion of both maps (reg = {pr['abel_reg']:g})"}
             [pr["mode"]])
        info("Fraction", "mole fraction X (from the mass fractions Y of Average/)"
             if cfg["les"]["fraction"] == "X" else "as in the solution")
        info("Jobs", f"{len(jobs)}")
        for k, j in enumerate(jobs, 1):
            thr = ", ".join(f"{n_} {j[n_]}" for n_ in ("threshold_min", "threshold_max")
                            if j[n_] != "")
            info(f"  {k}", f"{os.path.basename(j['experiment'])}  vs  {j['field']}  "
                           f"[{j['cmap']}{'; ' + thr if thr else ''}]  -> {j['output']}")

    # 1. calibration (once) --------------------------------------------------------------
    t = los.step(1, "Calibration")
    cal, target = calibrate(cfg)
    stem = os.path.splitext(os.path.basename(cal["target"]))[0]
    cfg["_calib_png"] = os.path.join(P["output_folder"], f"calib_{stem}.png")
    if target is not None:
        plot_calibration(cfg["_calib_png"], target, cal)
        info("Check figure", cfg["_calib_png"])
    done("Calibration ready", t)
    if args.calib_only:
        return 0

    for k, j in enumerate(jobs, 1):
        print()
        print(paint(f"══ Job {k}/{len(jobs)}: {os.path.basename(j['experiment'])} vs "
                    f"{j['field']} ", "bold", "cyan") + paint("═" * 20, "cyan"))
        jc = copy.deepcopy(cfg)
        jc["paths"]["experiment"] = j["experiment"]
        jc["paths"]["output"] = j["output"]
        jc["les"]["field"] = j["field"]
        jc["figure"]["cmap"] = j["cmap"]
        jc["figure"]["threshold_min"] = j["threshold_min"]
        jc["figure"]["threshold_max"] = j["threshold_max"]
        run_job(jc, cal)
        if not P["los_file"] and jc.get("_los_used"):  # later jobs reuse the LOS file
            P["los_file"] = jc["_los_used"]

    print()
    print(paint("─" * 72, "cyan"))
    print(paint("  ✔ Completed", "bold", "green")
          + paint(f" in {time.perf_counter() - t_total:.1f} s", "green"))
    print(paint("─" * 72, "cyan"))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
