"""Resampling on the common grid, LES line of sight, halves, Abel inversion, normalisation."""
from __future__ import annotations

import os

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


# Description : Read a LOS map written by los_average.py.
#@input  : path (str) : LOS_*.h5 file
#@input  : field (str) : field name
#@return: tuple (yg [mm], zg [mm], val (nz, ny))
def read_los_file(path: str, field: str):
    if not os.path.isfile(path):
        fail(f"LOS file not found: {path}")
    with h5py.File(path, "r") as f:
        if "Fields" not in f or field not in f["Fields"]:
            have = sorted(f["Fields"].keys()) if "Fields" in f else []
            fail(f"field '{field}' not in {path} (available: {have})")
        yg = f["Coordinates/y"][()] / los.MM
        zg = f["Coordinates/z"][()] / los.MM
        val = f[f"Fields/{field}"][()].reshape(zg.size, yg.size)
    return yg, zg, val


# Description : LOS integration along x of one field with los_average (the LOS file is
#               written so that it can be reused through paths.los_file).
#@input  : cfg (dict) : parameters
#@input  : z_lo, z_hi (float) : z window [mm]
#@return: tuple (yg [mm], zg [mm], val (nz, ny), path of the LOS file)
def compute_los(cfg: dict, z_lo: float, z_hi: float):
    p, le = cfg["paths"], cfg["les"]
    for k in ("mesh", "solution"):
        if not os.path.isfile(p[k]):
            fail(f"paths.{k} not found: {p[k]}")
    los.Z_BOT, los.Z_TOP = z_lo, z_hi
    los.INTEGRAL = False
    out_fields, raw, rms = los.resolve_fields([le["field"]], los.average_fields(p["solution"]))
    coords, tets, tbox, used, nnode, _ = los.read_mesh(p["mesh"], z_lo * los.MM, z_hi * los.MM)
    los.info("Window", f"z = [{z_lo:.1f}, {z_hi:.1f}] mm, {tets.shape[0]:,} tetrahedra")
    xg, yg, zg = los.build_grid(tbox, le["nb_cuts"], le["res_mm"] * los.MM)
    F = los.read_fields(p["solution"], out_fields, raw, rms, used, nnode)
    n_cores = min(le["cores"], xg.size)
    sums, count, _ = los.los_integrate(xg, yg, zg, coords, tets, tbox, F, n_cores)
    val = sums[0] / xg.size
    val[count == 0] = np.nan
    name = "LOS_" + os.path.splitext(os.path.basename(p["solution"]))[0]
    os.makedirs(p["los_out_dir"], exist_ok=True)
    los.write_h5_xmf(p["los_out_dir"], name, xg, yg, zg, {le["field"]: val}, count / xg.size)
    return yg / los.MM, zg / los.MM, val, os.path.join(p["los_out_dir"], name + ".h5")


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
