"""Calibration on a synthetic checkerboard (known size, scale, rotation and centre)."""
import cv2
import numpy as np
import pytest

from les_exp_compare.calibration import axes_permutation, detect_board


def synthetic(n=27, px_mm=14.2, angle=1.5, centre=(530.0, 480.0), size=1024):
    yy, xx = np.mgrid[0:size, 0:size].astype(np.float64)
    a = np.radians(angle)
    dx, dy = xx - centre[0], yy - centre[1]
    u = (np.cos(a) * dx + np.sin(a) * dy) / px_mm + n / 2
    v = (-np.sin(a) * dx + np.cos(a) * dy) / px_mm + n / 2
    inside = (u >= 0) & (u < n) & (v >= 0) & (v < n)
    img = np.where(inside, np.where((np.floor(u) + np.floor(v)) % 2 == 0, 0.25, 1.0), 0.6)
    img = cv2.GaussianBlur(img, (0, 0), 1.5)
    rng = np.random.default_rng(1)
    return img + 0.03 * rng.standard_normal(img.shape)


@pytest.mark.parametrize("known", [None, (27, 27)])
def test_board(known):
    img = synthetic()
    b = detect_board(img, 1.0, known, True)
    assert tuple(b["n_squares"]) == (27, 27)
    JR = b["J"] @ axes_permutation(b["J"])
    assert abs(np.sqrt(abs(np.linalg.det(JR))) - 14.2) < 0.05
    assert np.hypot(*(np.asarray(b["centre_px"]) - [530.0, 480.0])) < 0.03 * 14.2


def test_refine_saddles():
    from les_exp_compare.calibration import refine_saddles
    img = synthetic(angle=0.0, centre=(512.0, 512.0)).astype(np.float32)
    true = np.array([[512 + 7.1 + 14.2 * k, 512 + 7.1 + 14.2 * j]
                     for k in range(-3, 4) for j in range(-3, 4)])
    sm = cv2.GaussianBlur(img, (0, 0), 2.4)
    r, ok = refine_saddles(sm, true + [1.5, -1.0], 4)
    assert ok.all()
    assert np.abs(r - true).max() < 0.6


def test_interactive_calibration(monkeypatch):
    """Clicks simulated: z = 0 and the axis placed on a synthetic target."""
    from matplotlib import pyplot as plt
    import les_exp_compare.calibration as C
    img = synthetic()
    b = C.detect_board(img, 1.0, (27, 27), True)
    R = C.axes_permutation(b["J"])
    cal = dict(H=b["H"].tolist(), centre_mm=b["centre_mm"].tolist(),
               centre_px=b["centre_px"].tolist(), R=R.tolist(), box_mm=b["box_mm"],
               scale_px_mm=14.2, zc_mm=None)
    cx, cy = b["centre_px"]
    z0_row = cy + 20.0 * 14.2                     # z = 0 drawn 20 mm below the board centre
    axis_col = cx - 0.5 * 14.2                    # axis 0.5 mm left of the board centre
    clicks = iter([[(cx + 3, z0_row - 4)], [(cx, z0_row)],          # z = 0: rough, precise
                   [(axis_col + 5, cy)], [(axis_col, cy)]])          # axis: rough, precise
    monkeypatch.setattr(C, "interactive_backend", lambda: "Agg")
    monkeypatch.setattr(plt, "ginput", lambda *a, **k: next(clicks))
    monkeypatch.setattr(plt, "waitforbuttonpress", lambda *a, **k: False)   # accept
    C.interactive_calibration(img, cal)
    assert abs(cal["zc_mm"] - 20.0) < 0.15
    assert abs(cal["y0_mm"] + 0.5) < 0.1
    p = C.phys_to_px(cal, np.array(0.0), np.array(cal["zc_mm"]))   # axis at the clicked row
    assert np.hypot(p[0] - axis_col, p[1] - cy) < 1.0
    q = C.phys_to_px(cal, np.array(-cal["y0_mm"]), np.array(0.0))   # z = 0 below the centre
    assert np.hypot(q[0] - cx, q[1] - z0_row) < 8.0                # (target rotated 1.5 deg)

    clicks2 = iter([[(cx, z0_row)], [(cx, z0_row)], []])            # Enter: keep the centre
    monkeypatch.setattr(plt, "ginput", lambda *a, **k: next(clicks2))
    C.interactive_calibration(img, cal)
    assert cal["y0_mm"] == 0.0
