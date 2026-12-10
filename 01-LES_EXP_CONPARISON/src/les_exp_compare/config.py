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

TEMPLATE = "parameters_template.toml"

DEFAULTS = {
    "paths": dict(target="", calibration="", experiment="", background="", burner="",
                  los_file="", mesh="", solution="", los_out_dir="SAVE_LOS_average_results",
                  output="comparison"),
    "calibration": dict(recompute=False, square_mm=1.0, board_squares=[], square_board=True,
                        zc_mm=None, z0_px=None, click=False),
    "domain": dict(z_min=0.0, z_max=None, r_max=None, res_mm=0.1),
    "experiment": dict(z_min=0.0, channel="lum", keep_negative=False, mirror=False,
                       recenter=False, side="right", label="Exp."),
    "les": dict(field="", nb_cuts=401, res_mm=0.2, cores=13, mirror=False, side="left",
                label=""),
    "processing": dict(mode="los", abel_reg=1.0, smooth_mm=0.0, norm="max", percentile=99.5),
    "burner": dict(draw_on="exp", dark_is="fluid", injector_width_mm=None,
                   chamber_width_mm=None, extent_mm=None, threshold=235, extend=True,
                   solid_color="#8c8c8c", fluid_color="#1e1e1e"),
    "figure": dict(cmap="", vmax=1.0, nan_color="white", xlabel="y [mm]", cbar_label="",
                   title="", width_in=5.0, dpi=300, formats=["png", "pdf"]),
}

CHOICES = {
    ("experiment", "channel"): ("lum", "r", "g", "b"),
    ("experiment", "side"): ("right", "left", "mean"),
    ("les", "side"): ("right", "left", "mean"),
    ("processing", "mode"): ("los", "abel"),
    ("processing", "norm"): ("max", "pct", "none"),
    ("burner", "draw_on"): ("exp", "les", "both", "none"),
    ("burner", "dark_is"): ("fluid", "solid"),
}


# Description : Text of the parameter template shipped with the package.
#@return: str : template
def template_text() -> str:
    return resources.files(__package__).joinpath(TEMPLATE).read_text(encoding="utf-8")


# Description : Write the parameter template (never overwrites an existing file).
#@input  : path (str) : destination
#@return: None
def write_template(path: str) -> None:
    if os.path.exists(path):
        fail(f"{path} already exists: not overwritten")
    with open(path, "w", encoding="utf-8") as f:
        f.write(template_text())


# Description : Read a TOML parameter file, merge it on the defaults and check it.
#@input  : path (str) : parameter file
#@return: dict : parameters (sections -> dict), paths absolute
def load(path: str) -> dict:
    if not os.path.isfile(path):
        fail(f"parameter file not found: {path}  (create one with: les-exp-compare --init {path})")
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
        cfg["paths"][k] = os.path.normpath(os.path.join(base, v)) if v else ""
    cfg["file"] = os.path.abspath(path)

    bs = cfg["calibration"]["board_squares"]
    if bs and (len(bs) != 2 or min(bs) < 2):
        fail("calibration.board_squares must be [] or [NU, NV]")
    ext = cfg["burner"]["extent_mm"]
    if ext is not None and len(ext) != 4:
        fail("burner.extent_mm must be [y_min, y_max, z_min, z_max]")
    if cfg["domain"]["res_mm"] <= 0 or cfg["calibration"]["square_mm"] <= 0:
        fail("domain.res_mm and calibration.square_mm must be > 0")
    return cfg


# Description : Check what a full comparison run needs.
#@input  : cfg (dict) : parameters
#@return: None
def check_run(cfg: dict) -> None:
    p = cfg["paths"]
    if not p["experiment"]:
        fail("paths.experiment is empty")
    if not cfg["les"]["field"]:
        fail("les.field is empty")
    if not p["los_file"] and not (p["mesh"] and p["solution"]):
        fail("give paths.los_file, or paths.mesh and paths.solution")
