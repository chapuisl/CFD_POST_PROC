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
