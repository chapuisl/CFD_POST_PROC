#!/usr/bin/env python3
"""
los_average.py
==============

Line-of-sight (LOS) integration along x of averaged AVBP solutions (Average/ group).

Method
------
1. The AVBP mesh (Coordinates/, Connectivity/) is read once with h5py. Only the cells that
   cross the window z in [Z_BOT, Z_TOP] are kept; prisms, pyramids and hexahedra are split
   into tetrahedra, and the nodes are renumbered to the window.
2. A structured lattice (x_i, y_j, z_k) is built: NB_CUTS planes x = const between X_MIN and
   X_MAX, and a (y, z) grid with GRID_RES spacing.
3. Every lattice point is located in its tetrahedron (rasterisation of the cell bounding
   boxes + barycentric test) and the fields are interpolated linearly (P1, as in AVBP).
   This is what the former plane cuts ('acut') did, without building any cut surface.
   Lattice points outside the fluid (walls, outside the chamber) contribute 0.
4. LOS on the (y, z) grid, N = NB_CUTS:
       mean     : phi_LOS(y, z) = 1/N * sum_i phi(x_i, y, z)
       integral : phi_LOS(y, z) = (x_max - x_min)/N * sum_i phi(x_i, y, z)     [phi.m]
5. Outputs per solution: LOS_<name>.h5 + LOS_<name>.xmf (ParaView) and one PNG per field.

Speed: the x planes are split into slabs processed in parallel (joblib). The mesh is read
once and all the solutions and fields are integrated in the same pass, because locating the
lattice points in the cells does not depend on the solution.

Usage
-----
    python los_average.py                              # parameters below
    python los_average.py --list                       # fields available in Average/
    python los_average.py --fields T YNH3 HR T_rms     # field selection
    python los_average.py --fields all
    python los_average.py --solution ./SOLUT/ --mesh ./mesh.h5 --cores 32 --res 0.1

Requires: numpy, h5py, joblib, matplotlib.
"""
from __future__ import annotations

import argparse
import os
import re
import sys
import time

# HDF5 file locking off (must be set BEFORE importing h5py): avoids
# "unable to lock file, errno = 11" on cluster file systems (Lustre, NFS).
os.environ.setdefault("HDF5_USE_FILE_LOCKING", "FALSE")

import h5py
import numpy as np
import matplotlib
matplotlib.use("Agg")
from matplotlib import pyplot as plt
from joblib import Parallel, delayed


# ========================================================================================
#                                     PARAMETERS
# ========================================================================================
NB_CUTS   = 401          # number of x planes (lattice points along the line of sight)
GRID_RES  = 0.2          # [mm] spacing of the (y, z) output grid
MM        = 1e-3         # 1 mm in m (the AVBP mesh is in m)

Z_BOT     = -5.0         # [mm]
Z_TOP     = 50.0         # [mm]
# Bounds of the integration (x) and of the image (y). None = mesh extent in the z window.
X_MIN     = None         # [mm]
X_MAX     = None         # [mm]
Y_MIN     = None         # [mm]
Y_MAX     = None         # [mm]
NUM_CORES = 13

# ----------------------------------------------------------------------------------------
# FIELDS (exact names of the Average/ group)
#   - a list   : ['T', 'YNH3', 'HR']
#   - 'all'    : every field of Average/
#   - RMS      : add the '_rms' suffix, computed at the nodes as sqrt(<phi^2> - <phi>^2)
#                T_rms (T2), YNH3_rms (Y2NH3), u_rms (u2), P_rms, ksi_rms, thick_rms ...
# Overridden on the command line by --fields.
# ----------------------------------------------------------------------------------------
FIELDS = ['YNH2', 'YOH', 'YNH']

# False : mean of the planes (1/N sum phi)
# True  : integral along x (mean * (x_max - x_min)), unit [phi.m]
INTEGRAL = False

PATH2MESH  = './mesh_to_adapt.h5'
# PATH2SOLUT : a single .h5 file or a folder of .h5 files
PATH2SOLUT = './sol_ave_azimuthal.h5'
OUT_DIR    = './SAVE_LOS_average_results/'

AVG_GROUP = 'Average'    # HDF5 group of the averaged fields

# Folder mode only: if not empty, process only the files whose name contains one of these
MISSING_ITERS = []

PNG_CMAP = 'inferno'
PNG_DPI  = 200

# Performance (no need to change in general)
N_SLABS_PER_CORE = 4          # x slabs per core (load balancing + progress bar)
CHUNK            = 100_000    # candidate lattice points per vectorised batch (cache size)
READ_CHUNK       = 2_000_000  # cells per connectivity read
EPS_BARY         = 1e-9       # barycentric tolerance (points on faces / boundaries)

COORDS     = ("x", "y", "z")
RMS_SUFFIX = "_rms"
N_STEPS    = 5

# Splitting of the AVBP cells into tetrahedra (local node indices)
SPLIT = {
    "tet": (4, [[0, 1, 2, 3]]),
    "pyr": (5, [[0, 1, 2, 4], [0, 2, 3, 4]]),
    "pri": (6, [[0, 1, 2, 3], [1, 2, 3, 4], [2, 3, 4, 5]]),
    "hex": (8, [[0, 1, 3, 4], [1, 2, 3, 6], [1, 4, 5, 6], [3, 4, 6, 7], [1, 3, 4, 6]]),
}


# ----------------------------------------------------------------------------------------
# Terminal output (ANSI colours, disabled when not a terminal or when NO_COLOR is set)
# ----------------------------------------------------------------------------------------
_COLOR = sys.stdout.isatty() and "NO_COLOR" not in os.environ
_STYLE = {"bold": "1", "dim": "2", "red": "31", "green": "32", "yellow": "33", "blue": "34",
          "cyan": "36"}


# Description : Wrap a text in ANSI style codes (no-op when colours are disabled).
#@input  : text (str) : text to style
#@input  : styles (str) : style names among _STYLE keys
#@return: str : styled text
def paint(text: str, *styles: str) -> str:
    if not _COLOR or not styles:
        return text
    return "\033[" + ";".join(_STYLE[s] for s in styles) + "m" + text + "\033[0m"


# Description : Print the program banner.
#@input  : title (str) : banner title
#@return: None
def banner(title: str) -> None:
    line = "─" * 72
    print(paint(line, "cyan"))
    print(paint(f"  {title}", "bold", "cyan"))
    print(paint(line, "cyan"))


# Description : Print the header of a processing step.
#@input  : index (int) : step number (1-based)
#@input  : text (str) : step description
#@return: float : start time of the step (time.perf_counter)
def step(index: int, text: str) -> float:
    print()
    print(paint(f"[{index}/{N_STEPS}] ", "bold", "blue") + paint(text, "bold"))
    return time.perf_counter()


# Description : Print an aligned "label : value" detail line.
#@input  : label (str) : label
#@input  : value (object) : value to display
#@return: None
def info(label: str, value: object) -> None:
    print(f"      {paint(label.ljust(22), 'dim')} {value}")


# Description : Print a success line with the elapsed time of the step.
#@input  : text (str) : message
#@input  : t_start (float) : start time of the step
#@return: None
def done(text: str, t_start: float) -> None:
    print("      " + paint("✔ " + text, "green")
          + paint(f"  ({time.perf_counter() - t_start:.1f} s)", "dim"))


# Description : Print a warning line.
#@input  : text (str) : message
#@return: None
def warn(text: str) -> None:
    print("      " + paint("⚠ " + text, "yellow"))


# Description : Print an error message on stderr and stop the program with exit code 1.
#@input  : text (str) : message
#@return: None (raises SystemExit)
def fail(text: str) -> None:
    print("\n" + paint("✖ ERROR: ", "bold", "red") + paint(text, "red"), file=sys.stderr)
    raise SystemExit(1)


# Description : Draw an in-place progress bar (one line per update when not a terminal).
#@input  : done_count (int) : items processed
#@input  : total (int) : total number of items
#@input  : t_start (float) : start time (for elapsed time and ETA)
#@input  : unit (str) : name of the counted items
#@return: None
def progress(done_count: int, total: int, t_start: float, unit: str = "slabs") -> None:
    width = 30
    frac = done_count / total
    elapsed = time.perf_counter() - t_start
    eta = elapsed / frac - elapsed if frac > 0 else 0.0
    bar = paint("█" * int(width * frac), "cyan") + paint("░" * (width - int(width * frac)), "dim")
    text = (f"      {bar} {100 * frac:5.1f} %  {unit} {done_count:>3d}/{total}  "
            f"{elapsed:6.1f} s  ETA {eta:6.1f} s")
    if _COLOR:
        print("\r" + text, end="\n" if done_count == total else "", flush=True)
    else:
        print(text, flush=True)


# Description : Human-readable size in bytes.
#@input  : n (float) : number of bytes
#@return: str : formatted size
def nbytes(n: float) -> str:
    for unit in ("B", "kB", "MB", "GB"):
        if n < 1024:
            return f"{n:.1f} {unit}"
        n /= 1024
    return f"{n:.1f} TB"


# ----------------------------------------------------------------------------------------
# Fields of the averaged solutions
# ----------------------------------------------------------------------------------------
# Description : List the datasets of the Average/ group.
#@input  : path (str) : AVBP averaged solution
#@return: dict[str, int] : field name -> number of values
def average_fields(path: str) -> dict[str, int]:
    with h5py.File(path, "r") as f:
        if AVG_GROUP not in f:
            fail(f'group "{AVG_GROUP}/" not found in {path} (groups: {list(f.keys())})')
        g = f[AVG_GROUP]
        return {k: g[k].shape[0] for k in g.keys() if isinstance(g[k], h5py.Dataset)}


# Description : Name of the second-order moment of a mean field (YNH3 -> Y2NH3, T -> T2).
#@input  : name (str) : mean field
#@input  : avail (dict | set) : available fields
#@return: str | None : moment name, None if absent
def second_moment(name: str, avail) -> str | None:
    if name.startswith("Y") and "Y2" + name[1:] in avail:
        return "Y2" + name[1:]
    if name + "2" in avail:
        return name + "2"
    return None


# Description : Check the requested fields against the file.
#@input  : requested (list[str] | str) : requested fields or 'all'
#@input  : avail (dict[str, int]) : available fields
#@return: tuple (out_fields list, raw_fields list, rms dict[name, (mean, moment2)])
def resolve_fields(requested, avail: dict[str, int]):
    if requested == "all" or requested == ["all"]:
        requested = sorted(avail)
    out, raw, rms, errors = [], [], {}, []
    for name in requested:
        if name.endswith(RMS_SUFFIX) and name not in avail:
            mean = name[:-len(RMS_SUFFIX)]
            m2 = second_moment(mean, avail) if mean in avail else None
            if m2 is None:
                errors.append(f"{name} (needs {mean} and its second moment)")
                continue
            rms[name] = (mean, m2)
            raw += [mean, m2]
        elif name in avail:
            raw.append(name)
        else:
            errors.append(name)
            continue
        out.append(name)
    if errors:
        fail(f"fields not found: {errors}\n         available in {AVG_GROUP}/: {sorted(avail)}")
    return out, list(dict.fromkeys(raw)), rms


# Description : Read the requested fields of one solution at the window nodes and compute
#               the RMS fields.
#@input  : path (str) : AVBP averaged solution
#@input  : out_fields (list[str]) : output fields
#@input  : raw_fields (list[str]) : fields to read
#@input  : rms (dict) : RMS definitions
#@input  : used (np.ndarray) : global indices of the window nodes
#@input  : nnode (int) : number of mesh nodes
#@return: np.ndarray (len(out_fields), len(used)) float64 : fields at the window nodes
def read_fields(path: str, out_fields, raw_fields, rms, used: np.ndarray, nnode: int):
    data = {}
    with h5py.File(path, "r") as f:
        for name in raw_fields:
            ds = f[AVG_GROUP][name]
            if ds.shape[0] != nnode:
                fail(f"{AVG_GROUP}/{name}: {ds.shape[0]} values for {nnode} mesh nodes "
                     "(not a node field, or wrong mesh)")
            data[name] = np.asarray(ds[()], dtype=np.float64)[used]
    rows = np.empty((len(out_fields), used.size))
    for r, name in enumerate(out_fields):
        if name in rms:
            mean, m2 = rms[name]
            rows[r] = np.sqrt(np.maximum(data[m2] - data[mean] ** 2, 0.0))
        else:
            rows[r] = data[name]
    return rows


# ----------------------------------------------------------------------------------------
# Mesh
# ----------------------------------------------------------------------------------------
# Description : Read the AVBP mesh, keep the cells crossing the z window, split them into
#               tetrahedra and renumber the nodes to the window.
#@input  : path (str) : AVBP mesh file
#@input  : z_lo (float) : lower z of the window [m]
#@input  : z_hi (float) : upper z of the window [m]
#@return: tuple (coords (n,3), tets (m,4) int32, tbox (m,6), used (n,) int64, nnode int,
#         counts dict[str, (read, kept)])
def read_mesh(path: str, z_lo: float, z_hi: float):
    with h5py.File(path, "r") as f:
        if "Coordinates" not in f or "Connectivity" not in f:
            fail(f"{path} is not an AVBP mesh (Coordinates/ and Connectivity/ expected)")
        coords = np.column_stack([np.asarray(f["Coordinates"][c][()], dtype=np.float64)
                                  for c in COORDS])
        nnode = coords.shape[0]
        zc = coords[:, 2]
        parts, counts = [], {}
        for key in f["Connectivity"].keys():
            etype = key.split("->")[0]
            if not key.endswith("->node") or etype not in SPLIT:
                continue
            npe, split = SPLIT[etype]
            ds = f["Connectivity"][key]
            nel = ds.shape[0] // npe
            kept = 0
            for s in range(0, nel, READ_CHUNK):
                e = min(s + READ_CHUNK, nel)
                conn = np.asarray(ds[s * npe:e * npe], dtype=np.int64).reshape(-1, npe) - 1
                zn = zc[conn]
                conn = conn[(zn.max(axis=1) >= z_lo) & (zn.min(axis=1) <= z_hi)]
                kept += conn.shape[0]
                parts += [conn[:, sub] for sub in split]
            counts[etype] = (nel, kept)
    if not counts:
        fail("no volume cells (tet/pyr/pri/hex) in Connectivity/")
    if not parts or sum(p.shape[0] for p in parts) == 0:
        fail(f"no cell in the window z = [{z_lo / MM:.2f}, {z_hi / MM:.2f}] mm")
    tets = np.concatenate(parts)
    if tets.min() < 0 or tets.max() >= nnode:
        fail("connectivity indices out of range (1-based AVBP connectivity expected)")

    mask = np.zeros(nnode, dtype=bool)                    # renumber to the window nodes
    mask[tets.ravel()] = True
    used = np.flatnonzero(mask)
    remap = np.full(nnode, -1, dtype=np.int64)
    remap[used] = np.arange(used.size)
    tets = remap[tets].astype(np.int32)
    coords = np.ascontiguousarray(coords[used])

    tbox = np.empty((tets.shape[0], 6))                   # cell bounding boxes
    for s in range(0, tets.shape[0], READ_CHUNK):
        p = coords[tets[s:s + READ_CHUNK]]                # (n, 4, 3)
        tbox[s:s + READ_CHUNK, 0::2] = p.min(axis=1)
        tbox[s:s + READ_CHUNK, 1::2] = p.max(axis=1)
    return coords, tets, tbox, used, nnode, counts


# Description : Build the lattice axes from the parameters and the window extent.
#@input  : tbox (np.ndarray (m,6)) : cell bounding boxes
#@input  : nb_cuts (int) : number of x planes
#@input  : res (float) : (y, z) spacing [m]
#@return: tuple (xg, yg, zg) np.ndarray : lattice axes [m]
def build_grid(tbox: np.ndarray, nb_cuts: int, res: float):
    lo = tbox[:, 0::2].min(axis=0)
    hi = tbox[:, 1::2].max(axis=0)
    x_lo = lo[0] if X_MIN is None else X_MIN * MM
    x_hi = hi[0] if X_MAX is None else X_MAX * MM
    y_lo = lo[1] if Y_MIN is None else Y_MIN * MM
    y_hi = hi[1] if Y_MAX is None else Y_MAX * MM
    z_lo, z_hi = max(Z_BOT * MM, lo[2]), min(Z_TOP * MM, hi[2])
    if x_hi <= x_lo or y_hi <= y_lo or z_hi <= z_lo:
        fail("empty integration box: check X_MIN/X_MAX, Y_MIN/Y_MAX, Z_BOT/Z_TOP")
    ny = max(2, int(round((y_hi - y_lo) / res)) + 1)
    nz = max(2, int(round((z_hi - z_lo) / res)) + 1)
    return (np.linspace(x_lo, x_hi, nb_cuts), np.linspace(y_lo, y_hi, ny),
            np.linspace(z_lo, z_hi, nz))


# ----------------------------------------------------------------------------------------
# LOS integration
# ----------------------------------------------------------------------------------------
# Description : Spacing of a uniform axis (1 for a single point: any positive value works).
#@input  : a (np.ndarray) : axis
#@return: float : spacing
def _spacing(a: np.ndarray) -> float:
    return float(a[1] - a[0]) if a.size > 1 else 1.0


# Description : Index range of the axis points inside [lo, hi] (vectorised over cells).
#@input  : lo, hi (np.ndarray) : cell bounds along the axis
#@input  : a (np.ndarray) : axis
#@input  : first, last (int) : admissible index range
#@return: tuple (start np.ndarray int64, count np.ndarray int64)
def _index_range(lo, hi, a, first, last):
    h = _spacing(a)
    i0 = np.maximum(np.ceil((lo - a[0]) / h - 1e-7), first).astype(np.int64)
    i1 = np.minimum(np.floor((hi - a[0]) / h + 1e-7), last).astype(np.int64)
    return i0, np.maximum(i1 - i0 + 1, 0)


# Description : LOS partial sums of one slab of x planes. Each lattice point is located in
#               its tetrahedron (bounding-box rasterisation + barycentric test), then all
#               the fields are interpolated linearly and summed along x.
#@input  : i_lo, i_hi (int) : x planes [i_lo, i_hi) of the slab
#@input  : xg, yg, zg (np.ndarray) : lattice axes
#@input  : coords (np.ndarray (n,3)) : window node coordinates
#@input  : tets (np.ndarray (m,4)) : tetrahedra
#@input  : tbox (np.ndarray (m,6)) : tetrahedron bounding boxes
#@input  : F (np.ndarray (nf, n)) : all the fields of all the solutions at the nodes
#@return: tuple (sums (nf, nz, ny), count (nz, ny) int, n_found int)
def los_slab(i_lo, i_hi, xg, yg, zg, coords, tets, tbox, F):
    ny, nz = yg.size, zg.size
    nplane = ny * nz
    tol = 1e-7 * _spacing(xg)
    sel = np.flatnonzero((tbox[:, 1] >= xg[i_lo] - tol) & (tbox[:, 0] <= xg[i_hi - 1] + tol))
    b = tbox[sel]
    i0, ni = _index_range(b[:, 0], b[:, 1], xg, i_lo, i_hi - 1)
    j0, nj = _index_range(b[:, 2], b[:, 3], yg, 0, ny - 1)
    k0, nk = _index_range(b[:, 4], b[:, 5], zg, 0, nz - 1)
    n = ni * nj * nk
    keep = n > 0
    sel, i0, j0, k0, nj, nk, n = (v[keep] for v in (sel, i0, j0, k0, nj, nk, n))

    owner = np.full((i_hi - i_lo) * nplane, -1, dtype=np.int32)   # containing tetrahedron
    lam = np.zeros((owner.size, 3), dtype=np.float32)             # barycentric coordinates
    ends = np.cumsum(n)
    t = 0
    while t < sel.size:                                          # batches of ~CHUNK points
        t_end = max(int(np.searchsorted(ends, (ends[t - 1] if t else 0) + CHUNK,
                                        side="right")), t + 1)
        c = slice(t, t_end)
        nc = n[c]
        rep = np.repeat(np.arange(nc.size), nc)                  # candidate -> cell
        r = np.arange(rep.size) - (np.cumsum(nc) - nc)[rep]      # rank inside the cell box
        njk = (nj[c] * nk[c])[rep]
        nj_r = nj[c][rep]
        i = i0[c][rep] + r // njk
        rem = r % njk
        k = k0[c][rep] + rem // nj_r
        j = j0[c][rep] + rem % nj_r

        T = tets[sel[c]]
        A = coords[T[:, 0]]
        e1, e2, e3 = coords[T[:, 1]] - A, coords[T[:, 2]] - A, coords[T[:, 3]] - A
        c1, c2, c3 = np.cross(e2, e3), np.cross(e3, e1), np.cross(e1, e2)
        det = np.einsum("ij,ij->i", e1, c1)
        ok = det != 0.0                                          # degenerate cells skipped
        det[~ok] = np.inf                                        # -> rows = 0, rejected below
        rows = [cc / det[:, None] for cc in (c1, c2, c3)]       # inverse of [e1 e2 e3]

        # barycentric test with early rejection (most candidates fail the first test)
        cell = rep
        dx = xg[i] - A[cell, 0]
        dy = yg[j] - A[cell, 1]
        dz = zg[k] - A[cell, 2]
        idx = np.arange(cell.size)
        lams = []
        for rw in rows:
            lm = rw[cell, 0] * dx + rw[cell, 1] * dy + rw[cell, 2] * dz
            m = lm >= -EPS_BARY
            idx, cell, dx, dy, dz = idx[m], cell[m], dx[m], dy[m], dz[m]
            lams = [l_[m] for l_ in lams] + [lm[m]]
        m = (lams[0] + lams[1] + lams[2] <= 1.0 + EPS_BARY) & ok[cell]
        idx, cell = idx[m], cell[m]
        flat = ((i[idx] - i_lo) * nz + k[idx]) * ny + j[idx]
        owner[flat] = sel[c][cell]
        lam[flat] = np.column_stack([l_[m] for l_ in lams])
        t = t_end

    found = np.flatnonzero(owner >= 0)
    T = tets[owner[found]]
    w = lam[found].astype(np.float64)
    w0 = 1.0 - w.sum(axis=1)
    pos = found % nplane
    count = np.bincount(pos, minlength=nplane)
    sums = np.empty((F.shape[0], nplane))
    for f in range(F.shape[0]):
        Fi = F[f]
        v = (w0 * Fi[T[:, 0]] + w[:, 0] * Fi[T[:, 1]]
             + w[:, 1] * Fi[T[:, 2]] + w[:, 2] * Fi[T[:, 3]])
        sums[f] = np.bincount(pos, weights=v, minlength=nplane)
    return sums.reshape(-1, nz, ny), count.reshape(nz, ny), found.size


# Description : Run the slabs in parallel and sum their contributions.
#@input  : xg, yg, zg, coords, tets, tbox, F : see los_slab
#@input  : n_cores (int) : number of parallel processes
#@return: tuple (sums (nf, nz, ny), count (nz, ny), n_found int)
def los_integrate(xg, yg, zg, coords, tets, tbox, F, n_cores: int):
    n_slabs = max(1, min(xg.size, n_cores * N_SLABS_PER_CORE))
    edges = np.linspace(0, xg.size, n_slabs + 1).round().astype(int)
    slabs = [(a, b) for a, b in zip(edges[:-1], edges[1:]) if b > a]
    jobs = (delayed(los_slab)(a, b, xg, yg, zg, coords, tets, tbox, F) for a, b in slabs)
    try:
        results = Parallel(n_jobs=n_cores, return_as="generator")(jobs)
    except TypeError:                                            # joblib < 1.3
        warn("joblib < 1.3: no live progress bar")
        results = Parallel(n_jobs=n_cores)(jobs)
    sums = np.zeros((F.shape[0], zg.size, yg.size))
    count = np.zeros((zg.size, yg.size), dtype=np.int64)
    n_found = 0
    t_start = time.perf_counter()
    for idx, (s, c, nf) in enumerate(results, 1):
        sums += s
        count += c
        n_found += nf
        progress(idx, len(slabs), t_start)
    return sums, count, n_found


# ----------------------------------------------------------------------------------------
# Outputs
# ----------------------------------------------------------------------------------------
# Description : Write <name>.h5 (structured (y, z) grid) and <name>.xmf (ParaView).
#@input  : out_dir (str) : output folder
#@input  : out_name (str) : file name without extension
#@input  : xg, yg, zg (np.ndarray) : lattice axes [m]
#@input  : fields (dict[str, (nz, ny)]) : LOS maps
#@input  : fraction (np.ndarray (nz, ny)) : fluid fraction along the line of sight
#@return: None
def write_h5_xmf(out_dir, out_name, xg, yg, zg, fields, fraction):
    h5_file, xmf_file = out_name + ".h5", out_name + ".xmf"
    nz, ny = zg.size, yg.size
    all_fields = dict(fields, fluid_fraction=fraction)
    with h5py.File(os.path.join(out_dir, h5_file), "w") as f:
        f["Coordinates/y"] = yg
        f["Coordinates/z"] = zg
        for name, val in all_fields.items():
            f[f"Fields/{name}"] = val.reshape(nz, ny, 1)
        f.attrs["nb_cuts"] = xg.size
        f.attrs["x_range"] = [xg[0], xg[-1]]
        f.attrs["integral"] = INTEGRAL
    x_mid = 0.5 * (xg[0] + xg[-1])
    attrs = "\n".join(
        f'      <Attribute Name="{name}" AttributeType="Scalar" Center="Node">\n'
        f'        <DataItem Dimensions="{nz} {ny} 1" NumberType="Float" Precision="8" '
        f'Format="HDF">{h5_file}:/Fields/{name}</DataItem>\n'
        f'      </Attribute>'
        for name in all_fields)
    # 3DCoRectMesh: dimensions, origin and spacing in (z, y, x) order
    xmf = f'''<?xml version="1.0" ?>
<!DOCTYPE Xdmf SYSTEM "Xdmf.dtd" []>
<Xdmf Version="2.0">
  <Domain>
    <Grid Name="{out_name}" GridType="Uniform">
      <Topology TopologyType="3DCoRectMesh" Dimensions="{nz} {ny} 1"/>
      <Geometry GeometryType="ORIGIN_DXDYDZ">
        <DataItem Dimensions="3" NumberType="Float" Precision="8" Format="XML">{zg[0]!r} {yg[0]!r} {x_mid!r}</DataItem>
        <DataItem Dimensions="3" NumberType="Float" Precision="8" Format="XML">{_spacing(zg)!r} {_spacing(yg)!r} 1.0</DataItem>
      </Geometry>
{attrs}
    </Grid>
  </Domain>
</Xdmf>
'''
    with open(os.path.join(out_dir, xmf_file), "w") as f:
        f.write(xmf)


# Description : Name usable in a file name (OH* -> OH_star).
#@input  : name (str) : field name
#@return: str : safe name
def safe_name(name: str) -> str:
    return re.sub(r"[^A-Za-z0-9_.-]", "_", name.replace("*", "_star"))


# Description : 2D map of a LOS field in the (y, z) plane (NaN = no fluid on the line).
#@input  : out_dir (str) : output folder
#@input  : out_name (str) : solution output name
#@input  : yg, zg (np.ndarray) : grid axes [m]
#@input  : name (str) : field name
#@input  : val (np.ndarray (nz, ny)) : LOS map
#@return: str : PNG file name
def write_png(out_dir, out_name, yg, zg, name, val) -> str:
    fig, ax = plt.subplots(figsize=(6, 5))
    finite = val[np.isfinite(val)]
    im = ax.imshow(np.ma.masked_invalid(val), origin="lower", cmap=PNG_CMAP,
                   extent=[yg[0] / MM, yg[-1] / MM, zg[0] / MM, zg[-1] / MM],
                   vmin=finite.min() if finite.size else None,
                   vmax=finite.max() if finite.size else None,
                   interpolation="nearest", aspect="equal")
    cb = fig.colorbar(im, ax=ax, shrink=0.8)
    cb.set_label(f'{name} ({"LOS integral" if INTEGRAL else "LOS mean"})')
    ax.set_xlabel("y [mm]")
    ax.set_ylabel("z [mm]")
    ax.set_title(f"{out_name} — {name}")
    fig.tight_layout()
    png = f"{out_name}_{safe_name(name)}.png"
    fig.savefig(os.path.join(out_dir, png), dpi=PNG_DPI)
    plt.close(fig)
    return png


# ----------------------------------------------------------------------------------------
# Main
# ----------------------------------------------------------------------------------------
# Description : List the solutions to process (single .h5 file or folder of .h5 files).
#@input  : path (str) : file or folder
#@input  : missing_iters (list) : iteration filter (folder mode)
#@return: list[str] : solution paths
def list_solutions(path: str, missing_iters) -> list[str]:
    if os.path.isfile(path):
        return [path]
    if not os.path.isdir(path):
        fail(f"path not found: {path}")
    files = [f for f in os.listdir(path) if f.lower().endswith(".h5")]
    if missing_iters:
        keys = [str(it) for it in missing_iters]
        files = [f for f in files if any(k in f for k in keys)]
    return [os.path.join(path, f) for f in sorted(files)]


# Description : Print the fields of Average/ and the RMS that can be computed.
#@input  : path (str) : AVBP averaged solution
#@return: None
def print_field_list(path: str) -> None:
    avail = average_fields(path)
    names = sorted(avail, key=str.lower)
    banner(f"Fields of {AVG_GROUP}/  ·  {os.path.basename(path)}")
    print(paint(f"\n  {len(names)} fields", "bold"))
    for i in range(0, len(names), 6):
        print("      " + "  ".join(f"{n:<16}" for n in names[i:i + 6]))
    rms = [n + RMS_SUFFIX for n in names
           if not re.fullmatch(r"Y2.*|.*2", n) and second_moment(n, avail)]
    print(paint(f"\n  {len(rms)} RMS fields (computed)", "bold"))
    for i in range(0, len(rms), 6):
        print("      " + "  ".join(f"{n:<16}" for n in rms[i:i + 6]))


# Description : Parse the command-line arguments (they override the parameters above).
#@input  : argv (list[str] | None) : arguments (None -> sys.argv[1:])
#@return: argparse.Namespace : arguments
def parse_arguments(argv=None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="LOS integration of averaged AVBP solutions")
    p.add_argument("--fields", nargs="+", default=None,
                   help="fields (e.g. T YNH3 HR T_rms) or 'all' (default: FIELDS)")
    p.add_argument("--list", action="store_true", help="list the available fields and exit")
    p.add_argument("--solution", default=PATH2SOLUT, help="solution file or folder")
    p.add_argument("--mesh", default=PATH2MESH, help="AVBP mesh file")
    p.add_argument("--out", default=OUT_DIR, help="output folder")
    p.add_argument("--cores", type=int, default=NUM_CORES, help="parallel processes")
    p.add_argument("--nb-cuts", type=int, default=NB_CUTS, help="number of x planes")
    p.add_argument("--res", type=float, default=GRID_RES, help="(y, z) grid spacing [mm]")
    a = p.parse_args(argv)
    if a.nb_cuts < 1 or a.res <= 0 or a.cores < 1:
        p.error("--nb-cuts and --cores must be >= 1, --res > 0")
    return a


# Description : Program entry point: five steps with coloured progress output.
#@input  : argv (list[str] | None) : command-line arguments
#@return: int : exit status
def main(argv=None) -> int:
    global AVG_GROUP
    AVG_GROUP = AVG_GROUP.strip("./") or "Average"
    args = parse_arguments(argv)
    solutions = list_solutions(args.solution, MISSING_ITERS)
    if not solutions:
        fail(f"no .h5 file found in {args.solution}")
    if args.list:
        print_field_list(solutions[0])
        return 0
    requested = FIELDS if args.fields is None else args.fields
    if not os.path.isfile(args.mesh):
        fail(f"mesh not found: {args.mesh}")

    t_total = time.perf_counter()
    banner("LOS integration of averaged AVBP solutions")
    info("Mesh", args.mesh)
    info("Solutions", f"{len(solutions)}  ({', '.join(os.path.basename(s) for s in solutions[:3])}"
                      f"{', ...' if len(solutions) > 3 else ''})")
    info("Mode", "integral along x [phi.m]" if INTEGRAL else "mean along x")
    info("Output folder", args.out)

    # fast check of the fields before reading anything heavy
    plans = []
    for s in solutions:
        plans.append((s,) + resolve_fields(requested, average_fields(s)))

    t = step(1, "Reading the AVBP mesh")
    coords, tets, tbox, used, nnode, counts = read_mesh(
        args.mesh, Z_BOT * MM, Z_TOP * MM)
    for etype, (n_read, n_kept) in counts.items():
        info(f"Cells '{etype}'", f"{n_read:,} in the mesh, {n_kept:,} in the z window")
    info("Mesh nodes", f"{nnode:,}")
    info("Window nodes", f"{used.size:,}  ({100 * used.size / nnode:.1f} % of the mesh)")
    info("Tetrahedra", f"{tets.shape[0]:,}")
    done("Mesh loaded", t)

    t = step(2, "Building the LOS lattice")
    xg, yg, zg = build_grid(tbox, args.nb_cuts, args.res * MM)
    info("x (line of sight)", f"[{xg[0] / MM:.2f}, {xg[-1] / MM:.2f}] mm  "
                              f"({xg.size} planes, dx = {_spacing(xg) / MM:.3g} mm)")
    info("y", f"[{yg[0] / MM:.2f}, {yg[-1] / MM:.2f}] mm  ({yg.size} points)")
    info("z", f"[{zg[0] / MM:.2f}, {zg[-1] / MM:.2f}] mm  ({zg.size} points)")
    info("Lattice points", f"{xg.size * yg.size * zg.size:,}")
    done("Lattice ready", t)

    t = step(3, "Reading the averaged fields")
    blocks, offsets = [], []
    for s, out_fields, raw_fields, rms in plans:
        offsets.append(sum(b.shape[0] for b in blocks))
        blocks.append(read_fields(s, out_fields, raw_fields, rms, used, nnode))
        info(os.path.basename(s), ", ".join(out_fields))
        if rms:
            info("  RMS", ", ".join(f"{k} = sqrt({m2} - {m}²)" for k, (m, m2) in rms.items()))
    F = np.ascontiguousarray(np.concatenate(blocks))
    del blocks
    info("Field array", f"{F.shape[0]} fields × {F.shape[1]:,} nodes  ({nbytes(F.nbytes)})")
    done("Fields loaded", t)

    t = step(4, "LOS integration (lattice point location + P1 interpolation)")
    n_cores = min(args.cores, xg.size)
    info("Processes", n_cores)
    sums, count, n_found = los_integrate(xg, yg, zg, coords, tets, tbox, F, n_cores)
    n_lattice = xg.size * yg.size * zg.size
    info("Fluid lattice points", f"{n_found:,}  ({100 * n_found / n_lattice:.1f} %)")
    if (count == 0).any():
        warn(f"{100 * (count == 0).mean():.1f} % of the (y, z) grid has no fluid on the "
             "line of sight (NaN in the outputs)")
    done("LOS computed", t)

    t = step(5, "Writing outputs")
    os.makedirs(args.out, exist_ok=True)
    factor = (xg[-1] - xg[0]) if INTEGRAL else 1.0
    fraction = count / xg.size
    for (s, out_fields, _, _), off in zip(plans, offsets):
        out_name = "LOS_" + os.path.splitext(os.path.basename(s))[0]
        los = {}
        for r, name in enumerate(out_fields):
            val = sums[off + r] / xg.size * factor
            val[count == 0] = np.nan
            los[name] = val
        write_h5_xmf(args.out, out_name, xg, yg, zg, los, fraction)
        for name, val in los.items():
            write_png(args.out, out_name, yg, zg, name, val)
        info("Written", f"{out_name}.h5 + .xmf + {len(los)} png")
    done("Outputs written", t)

    print()
    print(paint("─" * 72, "cyan"))
    print(paint("  ✔ Completed", "bold", "green")
          + paint(f" in {time.perf_counter() - t_total:.1f} s", "green"))
    print(paint("─" * 72, "cyan"))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
