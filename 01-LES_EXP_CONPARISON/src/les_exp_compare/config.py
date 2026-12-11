"""Parameters: TOML file merged on the defaults, checked, paths made absolute."""
from __future__ import annotations

import copy
import os
import sys
from importlib import resources

if sys.version_info >= (3, 11):
    import tomllib
else:                                                       # pragma: no cover
    import tomli as tomllib

from .los_average import fail

TEMPLATES = {"simple": "parameters_simple.toml", "full": "parameters_full.toml"}

DEFAULTS = {
    "paths": dict(target="", calibration="", experiment_folder="", experiment_file="",
                  experiment="", background="", burner="", los_file="", cut_file="", mesh="",
                  solution="", los_out_dir="LOS_SAVE", output_folder="RESULTS", output=""),
    "calibration": dict(recompute=False, square_mm=1.0, board_squares=[27, 27],
                        square_board=True, zc_mm=None, z0_px=None, y0_mm=0.0, click=False),
    "domain": dict(z_min=None, z_max=None, r_max=None, res_mm=0.1),
    "experiment": dict(z_min=0.0, channel="lum", keep_negative=False, mirror=False,
                       recenter=False, side="right", label="Exp."),
    "les": dict(field="", fraction="Y", molar_masses={}, los_fields="all", nb_cuts=401, res_mm=0.2, cores=13, mirror=False, side="left",
                label=""),
    "processing": dict(mode="los", abel_reg=1.0, smooth_mm=0.0, norm="max", percentile=99.5),
    "geometry": dict(les_z0="auto", below="drawing", z_cut=0.0, les_below="cut",
                     below_norm="same", exp_mirror=True, fluid_color="black"),
    "burner": dict(injector_width_mm="auto", center="auto", z0_row="auto"),
    "figure": dict(cmap="", log=False, log_min=1e-3, vmax=1.0, threshold="",
                   threshold_min="", threshold_max="",
                   threshold_color="", nan_color="white",
                   xlabel="y [mm]", cbar_label="", title="", width_in=5.0, dpi=300,
                   formats=["png", "pdf"]),
}

CHOICES = {
    ("experiment", "channel"): ("lum", "r", "g", "b"),
    ("experiment", "side"): ("right", "left", "mean"),
    ("les", "side"): ("right", "left", "mean"),
    ("processing", "mode"): ("los", "abel"),
    ("les", "fraction"): ("Y", "X"),
    ("processing", "norm"): ("max", "pct", "none"),
    ("geometry", "below"): ("drawing", "les"),
    ("geometry", "les_below"): ("cut", "los"),
    ("geometry", "below_norm"): ("same", "own"),
}


# Description : Text of a parameter template shipped with the package.
#@input  : kind (str) : 'simple' (essential settings) or 'full' (every setting)
#@return: str : template
def template_text(kind: str = "simple") -> str:
    from .colormaps import names_block
    txt = resources.files(__package__).joinpath(TEMPLATES[kind]).read_text(encoding="utf-8")
    return txt.replace("#   {PARAVIEW_CMAPS}", names_block("#   "))


# Description : Write a parameter template (never overwrites an existing file).
#@input  : path (str) : destination
#@input  : kind (str) : 'simple' or 'full'
#@return: None
def write_template(path: str, kind: str = "simple") -> None:
    if os.path.exists(path):
        fail(f"{path} already exists: not overwritten")
    with open(path, "w", encoding="utf-8") as f:
        f.write(template_text(kind))


# Description : Read a TOML parameter file, merge it on the defaults and check it.
#@input  : path (str) : parameter file
#@return: dict : parameters (sections -> dict), paths absolute
def load(path: str) -> dict:
    if not os.path.isfile(path):
        fail(f"parameter file not found: {path}  "
             f"(create one with: les-exp-compare --init {path})")
    try:
        with open(path, "rb") as f:
            user = tomllib.load(f)
    except tomllib.TOMLDecodeError as e:
        fail(f"{path}: TOML syntax error: {e}")
    cfg = copy.deepcopy(DEFAULTS)
    unknown = []
    for sec, vals in user.items():
        if sec not in cfg or not isinstance(vals, dict):
            unknown.append(sec)
            continue
        for k, v in vals.items():
            if k not in cfg[sec]:
                unknown.append(f"{sec}.{k}")
            else:
                cfg[sec][k] = v
    if unknown:
        fail(f"{path}: unknown parameters {unknown}")
    for (sec, k), allowed in CHOICES.items():
        if cfg[sec][k] not in allowed:
            fail(f"{path}: {sec}.{k} = {cfg[sec][k]!r}, expected one of {allowed}")

    base = os.path.dirname(os.path.abspath(path))
    for k, v in cfg["paths"].items():
        if k == "experiment_file":                       # names, relative to experiment_folder
            continue
        if not isinstance(v, str):
            fail(f"paths.{k} must be a string")
        cfg["paths"][k] = os.path.normpath(os.path.join(base, v)) if v else ""
    if not cfg["paths"]["experiment_folder"]:
        cfg["paths"]["experiment_folder"] = base
    if not cfg["paths"]["output_folder"]:
        cfg["paths"]["output_folder"] = base
    for sec, k in (("paths", "experiment_file"), ("les", "field"), ("figure", "cmap")):
        v = cfg[sec][k]
        if not (isinstance(v, str) or (isinstance(v, list) and v
                                       and all(isinstance(x, str) for x in v))):
            fail(f'{sec}.{k} must be a string or a list of strings, e.g. ["a", "b"]')
    if not isinstance(cfg["les"]["molar_masses"], dict):
        fail("les.molar_masses must be a table, e.g. { NH2 = 16.02 }")
    cfg["file"] = os.path.abspath(path)

    bs = cfg["calibration"]["board_squares"]
    if bs and (len(bs) != 2 or min(bs) < 2):
        fail("calibration.board_squares must be [] or [NU, NV]")
    z0 = cfg["geometry"]["les_z0"]
    if not (z0 == "auto" or (isinstance(z0, (int, float)) and not isinstance(z0, bool))):
        fail('geometry.les_z0 must be "auto" or a number [mm]')
    w = cfg["burner"]["injector_width_mm"]
    if not (w == "auto" or (isinstance(w, (int, float)) and not isinstance(w, bool) and w > 0)):
        fail('burner.injector_width_mm must be "auto" or a number > 0 [mm]')
    lf = cfg["les"]["los_fields"]
    if not (lf == "all" or (isinstance(lf, list) and all(isinstance(x, str) for x in lf))):
        fail('les.los_fields must be "all" or a list of field names')
    thr = cfg["figure"]["threshold"]
    num = (int, float)
    if not (thr == "" or (isinstance(thr, num) and not isinstance(thr, bool))
            or (isinstance(thr, list) and len(thr) == 2
                and all(isinstance(v, num) and not isinstance(v, bool) for v in thr)
                and thr[0] < thr[1])):
        fail('figure.threshold must be "" (none), a minimum (e.g. 0.05) or [min, max]')
    for k in ("threshold_min", "threshold_max"):
        v = cfg["figure"][k]
        vals = v if isinstance(v, list) else [v]
        if not vals or not all(x == "" or (isinstance(x, num) and not isinstance(x, bool))
                               for x in vals):
            fail(f'figure.{k} must be "" (none), a number, or a list of them (one per '
                 'figure), e.g. [0.05, 0.1, ""]')
    ce = cfg["burner"]["center"]
    if not (ce == "auto" or (isinstance(ce, num) and not isinstance(ce, bool))):
        fail('burner.center must be "auto" (centre of the LES injector) or a y [mm]')
    zr = cfg["burner"]["z0_row"]
    if not (zr == "auto" or (isinstance(zr, int) and not isinstance(zr, bool) and zr >= 0)):
        fail('burner.z0_row must be "auto" or a row number >= 0')
    if cfg["figure"]["log"] and not 0 < cfg["figure"]["log_min"] < cfg["figure"]["vmax"]:
        fail("figure.log_min must be > 0 and < figure.vmax")
    if cfg["domain"]["res_mm"] <= 0 or cfg["calibration"]["square_mm"] <= 0:
        fail("domain.res_mm and calibration.square_mm must be > 0")
    return cfg


# Description : Check what a full comparison run needs.
#@input  : cfg (dict) : parameters
#@return: None
def check_run(cfg: dict) -> None:
    p = cfg["paths"]
    if not p["experiment_file"] and not p["experiment"]:
        fail("paths.experiment_file is empty")
    if not cfg["les"]["field"]:
        fail("les.field is empty")
    if not p["los_file"] and not (p["mesh"] and p["solution"]):
        fail("give paths.los_file, or paths.mesh and paths.solution")
