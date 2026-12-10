"""Abel inversion: exact on an analytic profile, robust to noise."""
import numpy as np

from les_exp_compare.processing import abel_invert, abel_matrix


def test_forward_gaussian():
    dr, s = 0.1, 5.0
    r = np.arange(301) * dr
    A = abel_matrix(r.size, dr)
    P = np.sqrt(np.pi) * s * np.exp(-r ** 2 / s ** 2)
    assert np.abs(A @ np.exp(-r ** 2 / s ** 2) - P).max() < 1e-3 * P.max()


def test_inverse_ring():
    dr = 0.1
    r = np.arange(301) * dr
    f = np.exp(-((r - 12) / 1.6) ** 2) + 0.3 * np.exp(-r ** 2 / 16)
    P = abel_matrix(r.size, dr) @ f
    assert np.abs(abel_invert(P[None], dr, 1e-3)[0] - f).max() < 1e-3
    rng = np.random.default_rng(0)
    noisy = P + 0.02 * P.max() * rng.standard_normal(P.size)
    assert np.abs(abel_invert(noisy[None], dr, 1.0)[0] - f).max() < 0.2
