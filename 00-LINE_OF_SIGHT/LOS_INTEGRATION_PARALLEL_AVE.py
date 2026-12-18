#!/usr/bin/env python3
"""
# ===================================================================================================================
#  Line-of-Sight Integration Utility (Antares)
# ===================================================================================================================
#
#  Author          : Lilian CHAPUIS
#  Affiliation     : IMFT - Institut de Mécanique des Fluides de Toulouse
#  Location        : Toulouse, France
#  Creation Date   : 18 December 2026
#  Last Modified   : 18 December 2026
#  Version         : 2.1.00
#
# -------------------------------------------------------------------------------------------------------------------
#  DESCRIPTION
# -------------------------------------------------------------------------------------------------------------------
#  This module computes the line-of-sight (LOS) integration along x of AVBP solutions with the Cerfacs Antares
#  library (mean or integral of NB_CUTS plane cuts of normal x).
#  It includes:
#    1. `Reading` : Antares reads the mesh (shared) and the solution, then keeps the cells of the window
#       z in [Z_BOT - Z_MARGIN, Z_TOP + Z_MARGIN] (Treatment 'threshold').
#    2. `Cuts` : NB_CUTS planes x = const (Treatment 'acut') between X_MIN and X_MAX. Each cut is interpolated
#       linearly (P1, on its own triangles) onto a structured (y, z) grid of spacing GRID_RES: grid points outside
#       the fluid of the cut (walls, outside the chamber) contribute 0. RMS fields ('_rms' suffix) are computed on
#       the cut nodes as sqrt(<phi^2> - <phi>^2).
#    3. `LOS` : N = NB_CUTS
#         mean     : phi_LOS(y, z) = 1/N * sum_i phi(x_i, y, z)
#         integral : phi_LOS(y, z) = (x_max - x_min)/N * sum_i phi(x_i, y, z)     [phi.m]
#    4. `Parallel` : the cuts are split in packets run on NUM_CORES processes (each process reads the data).
#    5. `Outputs` : per solution, LOS_<name>.h5 + LOS_<name>.xmf (ParaView, structured grid, with the fluid
#       fraction along the line of sight) and one PNG per field. Same format as les-exp-compare (paths.los_file).
#
#  Usage:
#    python LOS_INTEGRATION_ANTARES.py                                  # parameters below
#    python LOS_INTEGRATION_ANTARES.py --list                           # fields of the solution
#    python LOS_INTEGRATION_ANTARES.py --fields T YNH3 HR T_rms --cores 13 --res 0.1
#
#  Requires: antares (Cerfacs), numpy, h5py, matplotlib, joblib, tqdm.
#
# -------------------------------------------------------------------------------------------------------------------
#  COPYRIGHT NOTICE
# -------------------------------------------------------------------------------------------------------------------
#  © 2026 Lilian CHAPUIS – All Rights Reserved.
#
#  This file and its structure are protected by intellectual property rights.
#  Unauthorized copying, distribution, modification, or use of this file
#  without prior written permission of the author is strictly prohibited.
#
#  This configuration file is intended solely for use within the associated
#  simulation framework developed by the author.
#
# ===================================================================================================================
"""

"""
# ===================================================================================================================
#  Import library
# ===================================================================================================================
"""
import argparse
import os
import re
import sys
import time

os.environ.setdefault("HDF5_USE_FILE_LOCKING", "FALSE")      # before h5py (Lustre / NFS)
import h5py
import numpy as np
import matplotlib
matplotlib.use("Agg")
from matplotlib import pyplot as plt
from joblib import Parallel, delayed
from tqdm import tqdm
from antares import Reader, Treatment

"""
# ===================================================================================================================
#  Parameters
# ===================================================================================================================
"""
NB_CUTS   = 401          # number of x planes
GRID_RES  = 0.2          # [mm] spacing of the (y, z) output grid
MM        = 1e-3         # 1 mm in m (the AVBP mesh is in m)
Z_BOT     = -5.0         # [mm]
Z_TOP     = 50.0         # [mm]
Z_MARGIN  = 2.0          # [mm] extra cells kept around the window (the cut is then cropped to [Z_BOT, Z_TOP])
X_MIN     = None         # [mm] bounds of the cuts, None = domain extent
X_MAX     = None         # [mm]
NUM_CORES = 13

# Fields (names of the solution as read by Antares); '_rms' suffix: sqrt(<phi^2> - <phi>^2) (T_rms, YNH3_rms ...)
FIELDS   = ['YNH2', 'YOH', 'YNH']
INTEGRAL = False         # False: mean of the cuts, True: integral along x [phi.m]

PATH2MESH  = './HYLON_TNF2_hip_M82.mesh.h5'
PATH2SOLUT = './sol_ave_azimuthal.h5'      # a .h5 file or a folder of .h5 files
OUT_DIR    = './SAVE_LOS_results/'
MISSING_ITERS = []                         # folder mode: only the files whose name contains one of these

PNG_CMAP = 'inferno'
PNG_DPI  = 200
MIN_CUT_NODES = 10       # below, the cut is degenerate (edge of the domain) and ignored

"""
# ===================================================================================================================
#  Function
# ===================================================================================================================
"""
_COLOR = sys.stdout.isatty() and "NO_COLOR" not in os.environ


# Description : Coloured terminal text (no-op when not a terminal).
#@input  : text (str) : text ; code (str) : ANSI code
#@return: str
def paint(text: str, code: str) -> str:
    return f"\033[{code}m{text}\033[0m" if _COLOR else text


# Description : Terminal messages: banner, aligned detail line, success, error (stops the program).
def banner(title: str) -> None:
    print(paint("─" * 72 + f"\n  {title}\n" + "─" * 72, "1;36"))


def info(label: str, value) -> None:
    print(f"      {paint(label.ljust(22), '2')} {value}")


def done(text: str, t0: float) -> None:
    print("      " + paint(f"✔ {text}", "32") + paint(f"  ({time.perf_counter() - t0:.1f} s)", "2"))


def fail(text: str) -> None:
    print("\n" + paint(f"✖ ERROR: {text}", "1;31"), file=sys.stderr)
    raise SystemExit(1)


# Description : Variable names of an Antares instant (keys 'name' or ('name', location)).
#@input  : inst (antares.Instant) : instant
#@return: list[str]
def variable_names(inst) -> list[str]:
    return [k[0] if isinstance(k, tuple) else k for k in inst.keys()]


# Description : Read the mesh (shared) and the solution with Antares, keep the cells of the z window.
#@input  : mesh (str) : AVBP mesh ; solution (str) : AVBP solution
#@return: antares.Base : thresholded base
def read_base(mesh: str, solution: str):
    reader = Reader("hdf_avbp")
    reader["filename"], reader["shared"] = mesh, True
    base = reader.read()
    reader = Reader("hdf_avbp")
    reader["filename"], reader["base"] = solution, base
    base = reader.read()
    tr = Treatment("threshold")
    tr["base"], tr["variables"] = base, ["z"]
    tr["threshold"] = [((Z_BOT - Z_MARGIN) * MM, (Z_TOP + Z_MARGIN) * MM)]
    return tr.execute()


# Description : Plane cut of normal x at x = x0 (Antares 'acut').
#@input  : base (antares.Base) : base ; x0 (float) : position [m]
#@return: antares.Base : cut
def plane_cut(base, x0: float):
    tr = Treatment("acut")
    tr["base"], tr["coordinates"], tr["type"] = base, ["x", "y", "z"], "plane"
    tr["origin"], tr["normal"] = [x0, 0.0, 0.0], [1.0, 0.0, 0.0]
    return tr.execute()


# Description : Check the requested fields; '_rms' fields need the mean and its second moment (Y2.. or ..2).
#@input  : requested (list[str]) : fields or ['all'] ; avail (list[str]) : variables of the base
#@return: dict[str, tuple] : output name -> (mean,) or (mean, second moment)
def resolve_fields(requested, avail) -> dict:
    if requested in ("all", ["all"]):
        requested = [v for v in avail if v not in ("x", "y", "z")]
    plan, missing = {}, []
    for name in requested:
        if name in avail:
            plan[name] = (name,)
            continue
        mean = name[:-4] if name.endswith("_rms") else ""
        moments = ([f"Y2{mean[1:]}"] if mean.startswith("Y") else []) + [f"{mean}2"]
        m2 = next((m for m in moments if m in avail), None) if mean in avail else None
        if m2:
            plan[name] = (mean, m2)
        else:
            missing.append(name)
    if missing:
        fail(f"fields not found: {missing}\n         available: {sorted(avail)}")
    return plan


# Description : Interpolate a cut onto the (y, z) grid: P1 on the triangles of the cut (quadrangles split in two).
#               Each grid point is located in a triangle (bounding-box rasterisation + barycentric test); points
#               outside the cut are not inside (robust to flat or overlapping triangles).
#@input  : inst (antares.Instant) : instant of the cut ; yg, zg (np.ndarray) : grid axes [m] ; plan (dict) : fields
#@return: tuple (values dict[str, (nz, ny)], inside (nz, ny) bool)
def cut_on_grid(inst, yg, zg, plan: dict):
    tris = []
    for ctype, conn in inst.connectivity.items():
        conn = np.asarray(conn)
        tris += [conn[:, :3]] if ctype == "tri" else [conn[:, [0, 1, 2]], conn[:, [0, 2, 3]]] if ctype == "qua" else []
    tris = np.vstack(tris)
    p = np.column_stack([np.asarray(inst["y"]), np.asarray(inst["z"])])
    h, ny, nz = yg[1] - yg[0], yg.size, zg.size
    P = (p[tris] - [yg[0], zg[0]]) / h                        # (m, 3, 2) in grid units
    lo = np.maximum(np.ceil(P.min(axis=1) - 1e-9), 0).astype(np.int64)
    hi = np.minimum(np.floor(P.max(axis=1) + 1e-9), [ny - 1, nz - 1]).astype(np.int64)
    n = np.prod(np.maximum(hi - lo + 1, 0), axis=1)           # candidate grid points per triangle
    t = np.repeat(np.arange(tris.shape[0]), n)
    r = np.arange(t.size) - np.repeat(np.cumsum(n) - n, n)    # rank inside the triangle box
    nj = (hi - lo + 1)[t, 0]
    j, k = lo[t, 0] + r % nj, lo[t, 1] + r // nj
    e1, e2 = P[t, 1] - P[t, 0], P[t, 2] - P[t, 0]
    d = np.column_stack([j, k]) - P[t, 0]
    det = e1[:, 0] * e2[:, 1] - e1[:, 1] * e2[:, 0]
    ok = np.abs(det) > 1e-12
    det[~ok] = 1.0
    l1 = (d[:, 0] * e2[:, 1] - d[:, 1] * e2[:, 0]) / det
    l2 = (e1[:, 0] * d[:, 1] - e1[:, 1] * d[:, 0]) / det
    m = ok & (l1 >= -1e-9) & (l2 >= -1e-9) & (l1 + l2 <= 1 + 1e-9)
    t, flat, w = t[m], k[m] * ny + j[m], np.column_stack([1 - l1[m] - l2[m], l1[m], l2[m]])
    out = {}
    for name, src in plan.items():
        v = np.asarray(inst[src[0]], dtype=np.float64)
        if len(src) == 2:                                     # RMS on the cut nodes
            v = np.sqrt(np.maximum(np.asarray(inst[src[1]], dtype=np.float64) - v ** 2, 0.0))
        grid = np.zeros(ny * nz)
        grid[flat] = (w * v[tris[t]]).sum(axis=1)
        out[name] = grid.reshape(nz, ny)
    inside = np.zeros(ny * nz, dtype=bool)
    inside[flat] = True
    return out, inside.reshape(nz, ny)


# Description : One packet of cuts of one solution (each process reads the data): partial sums along x.
#@input  : mesh, solution (str) : files ; xs (np.ndarray) : x of the cuts [m] ; yg, zg (np.ndarray) : grid [m]
#@input  : plan (dict) : fields
#@return: tuple (solution str, sums dict[str, (nz, ny)], count (nz, ny) int, n_empty int)
def los_packet(mesh, solution, xs, yg, zg, plan):
    base = read_base(mesh, solution)
    sums = {n: np.zeros((zg.size, yg.size)) for n in plan}
    count, n_empty = np.zeros((zg.size, yg.size), dtype=np.int64), 0
    for x0 in xs:
        cut = plane_cut(base, x0)
        if len(cut) == 0 or len(cut[0]) == 0 or len(cut[0][0]["x"]) < MIN_CUT_NODES:
            n_empty += 1                                      # outside the domain: contributes 0
            continue
        vals, inside = cut_on_grid(cut[0][0], yg, zg, plan)
        count += inside
        for n in plan:
            sums[n] += vals[n]
    return solution, sums, count, n_empty


# Description : Write <name>.h5 (structured (y, z) grid) and <name>.xmf (ParaView).
#@input  : out_dir, out_name (str) : folder and name ; xg, yg, zg (np.ndarray) : axes [m]
#@input  : fields (dict[str, (nz, ny)]) : LOS maps (fluid_fraction included)
#@return: None
def write_h5_xmf(out_dir, out_name, xg, yg, zg, fields):
    nz, ny = zg.size, yg.size
    with h5py.File(os.path.join(out_dir, out_name + ".h5"), "w") as f:
        f["Coordinates/y"], f["Coordinates/z"] = yg, zg
        for name, val in fields.items():
            f[f"Fields/{name}"] = val.reshape(nz, ny, 1)
        f.attrs.update(nb_cuts=xg.size, x_range=[xg[0], xg[-1]], integral=INTEGRAL)
    attrs = "\n".join(
        f'      <Attribute Name="{n}" AttributeType="Scalar" Center="Node">\n'
        f'        <DataItem Dimensions="{nz} {ny} 1" NumberType="Float" Precision="8" '
        f'Format="HDF">{out_name}.h5:/Fields/{n}</DataItem>\n      </Attribute>' for n in fields)
    with open(os.path.join(out_dir, out_name + ".xmf"), "w") as f:       # (z, y, x) order
        f.write(f'''<?xml version="1.0" ?>
<!DOCTYPE Xdmf SYSTEM "Xdmf.dtd" []>
<Xdmf Version="2.0">
  <Domain>
    <Grid Name="{out_name}" GridType="Uniform">
      <Topology TopologyType="3DCoRectMesh" Dimensions="{nz} {ny} 1"/>
      <Geometry GeometryType="ORIGIN_DXDYDZ">
        <DataItem Dimensions="3" NumberType="Float" Precision="8" Format="XML">{zg[0]!r} {yg[0]!r} {0.5 * (xg[0] + xg[-1])!r}</DataItem>
        <DataItem Dimensions="3" NumberType="Float" Precision="8" Format="XML">{zg[1] - zg[0]!r} {yg[1] - yg[0]!r} 1.0</DataItem>
      </Geometry>
{attrs}
    </Grid>
  </Domain>
</Xdmf>
''')


# Description : 2D map of a LOS field in the (y, z) plane (NaN = no fluid on the line of sight).
#@input  : out_dir, out_name (str) : folder and name ; yg, zg (np.ndarray) : axes [m] ; name (str) ; val (nz, ny)
#@return: None
def write_png(out_dir, out_name, yg, zg, name, val):
    fig, ax = plt.subplots(figsize=(6, 5))
    im = ax.imshow(np.ma.masked_invalid(val), origin="lower", cmap=PNG_CMAP, interpolation="nearest",
                   extent=[yg[0] / MM, yg[-1] / MM, zg[0] / MM, zg[-1] / MM])
    fig.colorbar(im, ax=ax, shrink=0.8).set_label(f'{name} ({"LOS integral" if INTEGRAL else "LOS mean"})')
    ax.set(xlabel="y [mm]", ylabel="z [mm]", title=f"{out_name} — {name}")
    fig.tight_layout()
    fig.savefig(os.path.join(out_dir, f"{out_name}_{re.sub(r'[^A-Za-z0-9_.-]', '_', name.replace('*', '_star'))}.png"),
                dpi=PNG_DPI)
    plt.close(fig)


# Description : Solutions to process (a .h5 file, or the .h5 files of a folder filtered by MISSING_ITERS).
#@input  : path (str) : file or folder
#@return: list[str]
def list_solutions(path: str) -> list[str]:
    if os.path.isfile(path):
        return [path]
    if not os.path.isdir(path):
        fail(f"path not found: {path}")
    files = [f for f in sorted(os.listdir(path)) if f.lower().endswith(".h5")
             and (not MISSING_ITERS or any(str(it) in f for it in MISSING_ITERS))]
    return [os.path.join(path, f) for f in files]


# Description : Program entry point.
#@input  : argv (list[str] | None) : command-line arguments (they override the parameters)
#@return: int : exit status
def main(argv=None) -> int:
    p = argparse.ArgumentParser(description="LOS integration of AVBP solutions (Antares plane cuts)")
    p.add_argument("--fields", nargs="+", default=FIELDS, help="fields, 'all', or name_rms")
    p.add_argument("--list", action="store_true", help="list the fields of the solution and exit")
    p.add_argument("--solution", default=PATH2SOLUT)
    p.add_argument("--mesh", default=PATH2MESH)
    p.add_argument("--out", default=OUT_DIR)
    p.add_argument("--cores", type=int, default=NUM_CORES)
    p.add_argument("--nb-cuts", type=int, default=NB_CUTS)
    p.add_argument("--res", type=float, default=GRID_RES, help="(y, z) grid spacing [mm]")
    a = p.parse_args(argv)
    solutions = list_solutions(a.solution)
    if not solutions:
        fail(f"no .h5 file in {a.solution}")
    t_all = t0 = time.perf_counter()
    banner("LOS integration of AVBP solutions  ·  Antares plane cuts")

    base = read_base(a.mesh, solutions[0])                    # extents and fields (first solution)
    inst = base[0][0]
    avail = variable_names(inst)
    if a.list:
        print("      " + "  ".join(sorted(avail, key=str.lower)))
        return 0
    plan = resolve_fields(a.fields, avail)
    x, y = (np.concatenate([np.asarray(zn[0][c]) for zn in base.values()]) for c in ("x", "y"))
    eps = 1e-3 * (x.max() - x.min())                          # a cut exactly on a wall is degenerate
    xg = np.linspace(x.min() + eps if X_MIN is None else X_MIN * MM,
                     x.max() - eps if X_MAX is None else X_MAX * MM, a.nb_cuts)
    res = a.res * MM
    yg = np.linspace(y.min(), y.max(), int(round((y.max() - y.min()) / res)) + 1)
    zg = np.linspace(Z_BOT * MM, Z_TOP * MM, int(round((Z_TOP - Z_BOT) * MM / res)) + 1)
    del base, inst
    info("Mesh", a.mesh)
    info("Solutions", ", ".join(os.path.basename(s) for s in solutions))
    info("Fields", ", ".join(plan))
    info("Cuts x", f"[{xg[0] / MM:.2f}, {xg[-1] / MM:.2f}] mm, {xg.size} planes")
    info("Grid (y, z)", f"{yg.size} x {zg.size} points, {a.res} mm")
    done("Setup", t0)

    t0 = time.perf_counter()
    n_pack = max(1, min(a.cores // len(solutions), xg.size))  # packets of cuts per solution
    tasks = [(s, xs) for s in solutions for xs in np.array_split(xg, n_pack)]
    results = list(tqdm(Parallel(n_jobs=min(a.cores, len(tasks)), return_as="generator")(
        delayed(los_packet)(a.mesh, s, xs, yg, zg, plan) for s, xs in tasks),
        total=len(tasks), desc="      LOS packets"))
    done(f"{len(tasks)} packets on {min(a.cores, len(tasks))} process(es)", t0)

    t0 = time.perf_counter()
    os.makedirs(a.out, exist_ok=True)
    factor = (xg[-1] - xg[0]) if INTEGRAL else 1.0
    for s in solutions:
        mine = [r for r in results if r[0] == s]
        count = sum(r[2] for r in mine)
        los = {n: np.where(count > 0, sum(r[1][n] for r in mine) / xg.size * factor, np.nan) for n in plan}
        los["fluid_fraction"] = count / xg.size
        out_name = "LOS_" + os.path.splitext(os.path.basename(s))[0]
        write_h5_xmf(a.out, out_name, xg, yg, zg, los)
        for n in plan:
            write_png(a.out, out_name, yg, zg, n, los[n])
        info("Written", f"{out_name}.h5 + .xmf + {len(plan)} png  ({sum(r[3] for r in mine)} empty cut(s))")
    done("Outputs", t0)
    banner(f"✔ Completed in {time.perf_counter() - t_all:.1f} s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())