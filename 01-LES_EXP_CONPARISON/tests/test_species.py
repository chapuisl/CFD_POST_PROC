"""Molar masses from the formula and mole fractions X from the mass fractions Y."""
import h5py
import numpy as np
import pytest

from les_exp_compare.processing import (is_species, molar_mass, mole_fractions,
                                        to_mole_name)


def test_names():
    assert is_species("YOH") and is_species("YNH2") and is_species("YH2O")
    assert not is_species("Y2OH") and not is_species("HR") and not is_species("T")
    assert to_mole_name("YNH2") == "XNH2" and to_mole_name("HR") == "HR"


def test_molar_mass():
    assert molar_mass("NH2", {}) == pytest.approx(16.023, abs=1e-3)
    assert molar_mass("H2O", {}) == pytest.approx(18.015, abs=1e-3)
    assert molar_mass("AR", {}) == pytest.approx(39.948)
    assert molar_mass("NNH", {"NNH": 29.0}) == 29.0


def test_mole_fractions(tmp_path):
    Y = {"YO2": np.array([0.233, 0.1]), "YN2": np.array([0.767, 0.8]),
         "YH2O": np.array([0.0, 0.1])}
    p = tmp_path / "sol.h5"
    with h5py.File(p, "w") as f:
        for k, v in Y.items():
            f[f"Average/{k}"] = v
    sp = sorted(Y)
    X = mole_fractions(str(p), sp, ["XO2", "XN2", "XH2O"], np.arange(2), 2, {})
    W = {"YO2": 31.998, "YN2": 28.014, "YH2O": 18.015}
    n = {k: Y[k] / W[k] for k in Y}
    tot = sum(n.values())
    assert np.allclose(X[0], n["YO2"] / tot, rtol=1e-4)
    assert np.allclose(X.sum(axis=0), 1.0)
    assert X[0][0] == pytest.approx(0.21, abs=0.002)          # air
