"""Both parameter templates load and give the same defaults for what they share."""
import pytest

from les_exp_compare import config


def test_templates(tmp_path):
    cfgs = {}
    for kind in ("simple", "full"):
        p = tmp_path / f"{kind}.toml"
        config.write_template(str(p), kind)
        cfgs[kind] = config.load(str(p))
    s, f = cfgs["simple"], cfgs["full"]
    assert s["les"]["field"] == ["YOH", "YNH2"] and f["les"]["field"] == ["YOH"]
    assert s["paths"]["experiment_file"] == ["OH-anchored.tif", "NH2-anchored.tif"]
    assert s["paths"]["los_out_dir"].endswith("LOS_SAVE")
    assert s["les"]["fraction"] == "Y"
    assert s["domain"]["z_min"] == f["domain"]["z_min"] == -10.0
    assert s["calibration"]["board_squares"] == [27, 27]
    assert s["geometry"]["z_cut"] == 0.0
    assert s["figure"]["log"] is False and f["figure"]["log"] is False
    assert f["geometry"]["below_norm"] == "same"
    assert s["paths"]["output_folder"].endswith("RESULTS")


def test_detect_backplane():
    import numpy as np
    from les_exp_compare.processing import detect_backplane
    ys = np.arange(-40, 40.01, 0.2)
    zs = np.arange(-20, 20.01, 0.2)
    Y, Z = np.meshgrid(ys, zs)
    fluid = ((Z > -2.1) | (np.abs(Y) < 8.5)).astype(float)     # chamber above z = -2.1
    assert abs(detect_backplane(ys, zs, fluid) + 2.1) < 0.2
    assert detect_backplane(ys, zs, np.ones_like(fluid)) is None


def test_jobs(tmp_path):
    from les_exp_compare.cli import build_jobs
    p = tmp_path / "p.toml"
    config.write_template(str(p))
    cfg = config.load(str(p))
    cfg["les"]["fraction"] = "X"
    jobs = build_jobs(cfg)
    assert [j["field"] for j in jobs] == ["XOH", "XNH2"]
    assert [j["cmap"] for j in jobs] == ["Cool to Warm", "Inferno"]
    assert jobs[1]["output"].endswith("NH2-anchored_XNH2")
    assert jobs[0]["threshold_min"] == "" and jobs[1]["threshold_max"] == ""
    cfg["figure"]["threshold_min"] = [0.05, ""]
    cfg["figure"]["threshold_max"] = 0.9
    jobs = build_jobs(cfg)
    assert [j["threshold_min"] for j in jobs] == [0.05, ""]
    assert [j["threshold_max"] for j in jobs] == [0.9, 0.9]
    cfg["figure"]["cmap"] = ["hot", "inferno", "gray"]
    with pytest.raises(SystemExit):
        build_jobs(cfg)
