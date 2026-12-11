"""Resampling on the common grid, LES line of sight, halves, Abel inversion, normalisation."""
from __future__ import annotations

import os
import re

import cv2
import h5py
import numpy as np
from scipy.interpolate import RegularGridInterpolator

from . import los_average as los
from .calibration import phys_to_px
from .los_average import fail, warn

ABEL_SUB = 8             # quadrature sub-samples per grid cell (projection matrix)


# Description : Resample an experimental image on the physical (y, z) grid.
#@input  : img (np.ndarray (H, W)) : image
#@input  : cal (dict) : calibration
#@input  : yg, zg (np.ndarray) : grid axes [mm]
#@return: np.ndarray (nz, ny) float64 : image on the grid (NaN outside the image)
def resample_exp(img: np.ndarray, cal: dict, yg: np.ndarray, zg: np.ndarray) -> np.ndarray:
    Y, Z = np.meshgrid(yg, zg)
    p = phys_to_px(cal, Y, Z).astype(np.float32)
    # light anti-aliasing when the grid is coarser than the pixels
    sigma = 0.4 * cal["scale_px_mm"] * (yg[1] - yg[0])
    src = img.astype(np.float32)
    if sigma > 0.6:
        src = cv2.GaussianBlur(src, (0, 0), sigma)
    return cv2.remap(src, p[..., 0], p[..., 1], cv2.INTER_LINEAR,
                     borderMode=cv2.BORDER_CONSTANT, borderValue=np.nan).astype(np.float64)


# Description : Read a map written by los_average.write_h5_xmf (LOS or cut file).
#@input  : path (str) : LOS_*.h5 or CUT_*.h5 file
#@input  : field (str) : field name
#@return: tuple (yg [mm], zg [mm], val (nz, ny), fluid fraction (nz, ny))
def read_map_file(path: str, field: str):
    if not os.path.isfile(path):
        fail(f"file not found: {path}")
    with h5py.File(path, "r") as f:
        if "Fields" not in f or field not in f["Fields"]:
            have = sorted(f["Fields"].keys()) if "Fields" in f else []
            fail(f"field '{field}' not in {path} (available: {have})")
        yg = f["Coordinates/y"][()] / los.MM
        zg = f["Coordinates/z"][()] / los.MM
        val = f[f"Fields/{field}"][()].reshape(zg.size, yg.size)
        frac = (f["Fields/fluid_fraction"][()].reshape(zg.size, yg.size)
                if "fluid_fraction" in f["Fields"] else np.isfinite(val).astype(float))
    return yg, zg, val, frac


# Description : True if a map file exists and contains the field.
#@input  : path (str) : map file
#@input  : field (str) : field name
#@return: bool
def has_field(path: str, field: str) -> bool:
    try:
        with h5py.File(path, "r") as f:
            return "Fields" in f and field in f["Fields"]
    except OSError:
        return False


ATOMIC_MASS = {"AR": 39.948, "HE": 4.0026, "H": 1.008, "C": 12.011, "N": 14.007,
               "O": 15.999}                                      # g/mol


# Description : Name of the mole fraction of a mass fraction field (YOH -> XOH).
#@input  : name (str) : field name
#@return: str : mole fraction name (unchanged if not a species mass fraction)
def to_mole_name(name: str) -> str:
    return "X" + name[1:] if is_species(name) else name


# Description : True for a species mass fraction field of Average/ (Y + formula, not the second
#               moments Y2...).
#@input  : name (str) : field name
#@return: bool
def is_species(name: str) -> bool:
    return bool(re.fullmatch(r"Y[A-Z][A-Za-z0-9]*", name))


# Description : Molar mass of a species from its formula (NH2, H2O, N2O, AR ...).
#@input  : formula (str) : species formula as in the field name (without the leading Y / X)
#@input  : table (dict) : user molar masses [g/mol] (les.molar_masses), used first
#@return: float : molar mass [g/mol]
def molar_mass(formula: str, table: dict) -> float:
    if formula in table:
        return float(table[formula])
    m, i, f = 0.0, 0, formula.upper()
    while i < len(f):
        el = next((e for e in ("AR", "HE") if f.startswith(e, i)), None) or f[i]
        if el not in ATOMIC_MASS:
            fail(f"molar mass of '{formula}' unknown: add it to les.molar_masses "
                 f'(e.g. molar_masses = {{ {formula} = 30.0 }})')
        i += len(el)
        num = re.match(r"\d+", f[i:])
        n = int(num.group()) if num else 1
        i += len(num.group()) if num else 0
        m += n * ATOMIC_MASS[el]
    return m


# Description : Mole fractions at the nodes from the mean mass fractions of every species:
#               X_k = (Y_k / W_k) / sum_j (Y_j / W_j).
#@input  : path (str) : averaged solution
#@input  : species (list[str]) : mass fraction fields (Y...)
#@input  : wanted (list[str]) : mole fraction fields to return (X...)
#@input  : used (np.ndarray) : window nodes, nnode (int) : number of mesh nodes
#@input  : table (dict) : user molar masses
#@return: np.ndarray (len(wanted), len(used))
def mole_fractions(path, species, wanted, used, nnode, table):
    Y = los.read_fields(path, species, species, {}, used, nnode)
    W = np.array([molar_mass(s[1:], table) for s in species])
    n = Y / W[:, None]
    tot = n.sum(axis=0)
    tot[tot <= 0] = np.nan
    idx = [species.index("Y" + w[1:]) for w in wanted]
    return n[idx] / tot


# Description : LES maps of every field (les.los_fields, default all the fields of Average/)
#               from the mesh and the averaged solution, with one mesh reading:
#                 LOS : mean along x (line of sight, like the camera), z in [z_lo, z_hi]
#                 CUT : field on the plane x = 0 (true geometry: NaN in the walls),
#                       z in [z_lo, z_hi] (its maximum is the colour reference below z_cut)
#               Both are written in paths.los_out_dir (LOS_<solution>.h5, CUT_<solution>.h5).
#@input  : cfg (dict) : parameters
#@input  : need_los, need_cut (bool) : maps to compute
#@input  : z_lo, z_hi (float | None) : z bounds [mm] (None = mesh extent)
#@input  : z_cut (float) : geometry.z_cut [mm] (unused, kept for the call signature)
#@return: dict : 'los' and/or 'cut' -> (yg, zg, val of les.field, frac, path)
def compute_les(cfg: dict, need_los: bool, need_cut: bool, z_lo, z_hi, z_cut) -> dict:
    p, le = cfg["paths"], cfg["les"]
    for k in ("mesh", "solution"):
        if not p[k] or not os.path.isfile(p[k]):
            fail(f"paths.{k} not found: {p[k] or '(empty)'}")
    top = z_hi
    # 5 mm margin: the LES may be shifted afterwards so that z = 0 is the chamber back plane
    w_lo = -1e9 if z_lo is None else z_lo - 5.0
    w_hi = 1e9 if top is None else top + 5.0
    los.Z_BOT, los.Z_TOP = w_lo, w_hi
    los.INTEGRAL = False
    # every field of Average/ (or les.los_fields) is integrated in the same pass: the location
    # of the lattice points in the cells is shared, and the files can serve any field later
    avail = los.average_fields(p["solution"])
    req = sorted(avail) if le["los_fields"] == "all" else list(le["los_fields"])
    if le["field"] not in req:
        req.append(le["field"])
    # mole fractions: computed at the nodes from all the species, then integrated like a field
    species = sorted(n for n in avail if is_species(n))
    want_x = [n for n in req if n.startswith("X") and "Y" + n[1:] in species]
    if le["fraction"] == "X":                       # every species, for later fields too
        want_x = sorted(set(want_x) | {to_mole_name(s) for s in species
                                       if le["los_fields"] == "all" or s in req})
    req = [n for n in req if n not in want_x]
    out_fields, raw, rms = los.resolve_fields(req, avail)
    coords, tets, tbox, used, nnode, _ = los.read_mesh(p["mesh"], w_lo * los.MM, w_hi * los.MM)
    los.info("Mesh window", f"z = [{tbox[:, 4].min() / los.MM:.1f}, "
                            f"{tbox[:, 5].max() / los.MM:.1f}] mm, {tets.shape[0]:,} tetrahedra")
    xg, yg, zg = los.build_grid(tbox, le["nb_cuts"], le["res_mm"] * los.MM)
    F = los.read_fields(p["solution"], out_fields, raw, rms, used, nnode)
    if want_x:
        F = np.concatenate([F, mole_fractions(p["solution"], species, want_x, used, nnode,
                                              le["molar_masses"])])
        out_fields = out_fields + want_x
        los.info("Mole fractions", f"{len(want_x)} from {len(species)} species")
    los.info("Fields", f"{len(out_fields)} ({', '.join(out_fields[:6])}"
                       f"{', ...' if len(out_fields) > 6 else ''}), {los.nbytes(F.nbytes)} in memory")
    name = os.path.splitext(os.path.basename(p["solution"]))[0]
    os.makedirs(p["los_out_dir"], exist_ok=True)
    out = {}
    if need_los:
        sums, count, _ = los.los_integrate(xg, yg, zg, coords, tets, tbox, F,
                                           min(le["cores"], xg.size))
        maps = {}
        for k, fname in enumerate(out_fields):
            v = sums[k] / xg.size
            v[count == 0] = np.nan
            maps[fname] = v
        frac = count / xg.size
        los.write_h5_xmf(p["los_out_dir"], "LOS_" + name, xg, yg, zg, maps, frac)
        out["los"] = (yg / los.MM, zg / los.MM, maps[le["field"]], frac,
                      os.path.join(p["los_out_dir"], f"LOS_{name}.h5"))
    if need_cut:
        zc = zg
        x0 = np.array([0.0])
        sums, count, _ = los.los_integrate(x0, yg, zc, coords, tets, tbox, F, 1)
        maps = {}
        for k, fname in enumerate(out_fields):
            v = sums[k].copy()
            v[count == 0] = np.nan
            maps[fname] = v
        los.write_h5_xmf(p["los_out_dir"], "CUT_" + name, x0, yg, zc, maps, count.astype(float))
        out["cut"] = (yg / los.MM, zc / los.MM, maps[le["field"]], count.astype(float),
                      os.path.join(p["los_out_dir"], f"CUT_{name}.h5"))
    return out


# Description : z of the chamber back plane in the LES coordinates, from the fluid mask of the
#               cut x = 0: lowest z from which the fluid fills the outer part of the chamber
#               (|y| between 60 % and 95 % of the LES half width) over at least 1 mm.
#@input  : ys, zs (np.ndarray) : cut axes [mm]
#@input  : frac (np.ndarray (nz, ny)) : fluid indicator of the cut (> 0.5 = fluid)
#@return: float | None : z of the back plane [mm] (None if not found in the window)
def detect_backplane(ys: np.ndarray, zs: np.ndarray, frac: np.ndarray):
    R = min(-ys[0], ys[-1])
    outer = (np.abs(ys) >= 0.6 * R) & (np.abs(ys) <= 0.95 * R)
    if outer.sum() < 2:
        return None
    wide = (frac[:, outer] > 0.5).mean(axis=1) > 0.5            # chamber rows
    dz = zs[1] - zs[0]
    n = max(2, int(np.ceil(1.0 / dz)))                           # 1 mm of chamber above
    for k in range(1, wide.size - n):
        if not wide[k - 1] and wide[k:k + n].all():
            return float(0.5 * (zs[k - 1] + zs[k]))
    return None


# Description : Interpolate a map on the common grid.
#@input  : ys, zs (np.ndarray) : source axes [mm]
#@input  : val (np.ndarray (nz, ny)) : source map
#@input  : yg, zg (np.ndarray) : target axes [mm]
#@return: np.ndarray (len(zg), len(yg)) : map (NaN outside)
def to_grid(ys, zs, val, yg, zg) -> np.ndarray:
    it = RegularGridInterpolator((zs, ys), val, bounds_error=False, fill_value=np.nan)
    Z, Y = np.meshgrid(zg, yg, indexing="ij")
    return it(np.column_stack([Z.ravel(), Y.ravel()])).reshape(Z.shape)


# Description : Half profile of a symmetric-grid map, as a function of r >= 0.
#@input  : M (np.ndarray (nz, 2*nr-1)) : map on y = -r..r
#@input  : nr (int) : number of radii (r = 0 included)
#@input  : side (str) : 'right' (y > 0), 'left' (y < 0) or 'mean'
#@return: np.ndarray (nz, nr)
def half(M: np.ndarray, nr: int, side: str) -> np.ndarray:
    right = M[:, nr - 1:]
    left = M[:, nr - 1::-1]
    if side == "right":
        return right.copy()
    if side == "left":
        return left.copy()
    return np.nanmean(np.stack([left, right]), axis=0)


# Description : Shift of the symmetry axis of a map (minimum of the left/right difference).
#@input  : M (np.ndarray (nz, ny)) : map on the symmetric grid
#@input  : yg (np.ndarray) : y axis [mm]
#@input  : max_shift (float) : searched range [mm]
#@return: float : y of the symmetry axis [mm]
def symmetry_axis(M: np.ndarray, yg: np.ndarray, max_shift: float = 3.0) -> float:
    A = np.nan_to_num(M)
    A = A - np.median(A)
    res = yg[1] - yg[0]
    best, best_err = 0.0, np.inf
    for s in np.arange(-max_shift, max_shift + 1e-9, res / 4):
        yy = yg[np.abs(yg) <= yg[-1] - max_shift]
        a = np.array([np.interp(s + yy, yg, row) for row in A])
        b = a[:, ::-1]
        err = np.sum((a - b) ** 2) / max(np.sum(a ** 2), 1e-30)
        if err < best_err:
            best, best_err = s, err
    return float(best)


# Description : Projection matrix of the Abel transform for a piecewise-linear f(r) on the
#               grid r_k = k dr, f = 0 beyond r_max:  P(y_i) = 2 int_0^inf f(sqrt(x²+y_i²)) dx
#@input  : nr (int) : number of radii
#@input  : dr (float) : spacing [mm]
#@return: np.ndarray (nr, nr) : A, P = A @ f
def abel_matrix(nr: int, dr: float) -> np.ndarray:
    rmax = (nr - 1) * dr
    A = np.zeros((nr, nr))
    for i in range(nr):
        y = i * dr
        L = np.sqrt(max(rmax ** 2 - y ** 2, 0.0))
        n = max(int(np.ceil(L / dr * ABEL_SUB)), 1)
        # midpoint rule in s with x = L sin(s): removes the 1/sqrt singularity at r = rmax
        s = (np.arange(n) + 0.5) * (0.5 * np.pi / n)
        x = L * np.sin(s)
        w = 2.0 * L * np.cos(s) * (0.5 * np.pi / n)
        r = np.sqrt(x ** 2 + y ** 2) / dr
        k = np.minimum(np.floor(r).astype(int), nr - 2)
        t = r - k
        np.add.at(A[i], k, w * (1 - t))
        np.add.at(A[i], k + 1, w * t)
    return A


# Description : Regularised Abel inversion (Tikhonov, first differences) of half profiles.
#@input  : P (np.ndarray (nz, nr)) : line-of-sight half profiles, r = 0..rmax
#@input  : dr (float) : spacing [mm]
#@input  : reg (float) : relative regularisation
#@return: np.ndarray (nz, nr) : radial field f(r, z)
def abel_invert(P: np.ndarray, dr: float, reg: float) -> np.ndarray:
    nr = P.shape[1]
    A = abel_matrix(nr, dr)
    D = np.diff(np.eye(nr), axis=0)
    AtA, DtD = A.T @ A, D.T @ D
    lam = reg * np.trace(AtA) / np.trace(DtD)
    M = np.linalg.solve(AtA + lam * DtD, A.T)            # (nr, nr)
    return np.nan_to_num(P) @ M.T


# Description : Normalisation of a half map.
#@input  : H (np.ndarray) : map
#@input  : mode (str) : 'max', 'pct' or 'none'
#@input  : pct (float) : percentile for 'pct'
#@return: tuple (normalised map, factor)
def normalise(H: np.ndarray, mode: str, pct: float):
    if mode == "none":
        return H, 1.0
    ref = np.nanmax(H) if mode == "max" else np.nanpercentile(H, pct)
    if not np.isfinite(ref) or ref <= 0:
        warn("normalisation reference <= 0: map left as is")
        return H, 1.0
    return H / ref, float(ref)
