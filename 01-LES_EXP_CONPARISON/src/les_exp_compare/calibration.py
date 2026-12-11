"""Calibration of a camera with a checkerboard target.

The checkerboard lattice is found in the image spectrum (two diagonal peaks), the corners are
put on the intensity saddle points, refined to sub-pixel (local quadratic fit) and fitted by a
homography board(mm) -> pixel (RANSAC). The
board centre is on the burner axis (y = 0); z = 0 is given by its height above z = 0.
"""
from __future__ import annotations

import json
import os
import sys

import cv2
import numpy as np
from matplotlib import pyplot as plt
from scipy.ndimage import label

from .images import read_image, to_uint8
from .los_average import fail, info, paint, warn

SCORE_FRAC = 0.35        # a square belongs to the board if its checker score > SCORE_FRAC * ref


# Description : Apply a homography to points.
#@input  : H (np.ndarray (3,3)) : homography
#@input  : pts (np.ndarray (..., 2)) : points
#@return: np.ndarray (..., 2) : transformed points
def apply_h(H: np.ndarray, pts: np.ndarray) -> np.ndarray:
    shp = pts.shape
    p = cv2.perspectiveTransform(np.asarray(pts, np.float64).reshape(-1, 1, 2), H)
    return p.reshape(shp)


# Description : Sub-pixel position of a spectrum peak (parabola through the 3 x 3 log values).
#@input  : S (np.ndarray) : magnitude spectrum (fftshifted)
#@input  : i, j (int) : peak indices
#@return: tuple (di, dj) : sub-pixel offsets
def _subpixel_peak(S: np.ndarray, i: int, j: int):
    L = np.log(S[i - 1:i + 2, j - 1:j + 2] + 1e-30)
    di = 0.5 * (L[0, 1] - L[2, 1]) / (L[0, 1] - 2 * L[1, 1] + L[2, 1])
    dj = 0.5 * (L[1, 0] - L[1, 2]) / (L[1, 0] - 2 * L[1, 1] + L[1, 2])
    return float(np.clip(di, -0.5, 0.5)), float(np.clip(dj, -0.5, 0.5))


# Description : Lattice of the checkerboard from the image spectrum. A checkerboard of square
#               a has its two strongest peaks on the diagonals, k1 = (e_u* + e_v*)/2 and
#               k2 = (e_u* - e_v*)/2, with e_u*, e_v* the reciprocal vectors of the squares.
#@input  : hp (np.ndarray (H, W)) : high-passed image
#@return: tuple (B (2,2) px per square (columns = u, v axes), k1, k2 [cycles/px])
def fft_lattice(hp: np.ndarray):
    H_, W_ = hp.shape
    win = np.outer(np.hanning(H_), np.hanning(W_))
    S = np.abs(np.fft.fftshift(np.fft.fft2(hp * win)))
    fy = np.fft.fftshift(np.fft.fftfreq(H_))
    fx = np.fft.fftshift(np.fft.fftfreq(W_))
    FY, FX = np.meshgrid(fy, fx, indexing="ij")
    Rf = np.hypot(FX, FY)
    S[(Rf < 4.0 / min(H_, W_)) | (Rf > 0.25)] = 0.0       # no DC / illumination, no noise
    S[:, :2] = S[:2, :] = S[:, -2:] = S[-2:, :] = 0.0
    # whitening: divide by the radial median so that isolated lattice peaks stand out from the
    # broad 1/f content of edges and illumination
    rb = np.minimum((Rf / 0.25 * 200).astype(int), 200)
    med = np.zeros(201)
    for b_ in np.unique(rb):
        v_ = S[rb == b_]
        med[b_] = np.median(v_[v_ > 0]) if (v_ > 0).any() else np.inf
    S = S / np.maximum(med[rb], 1e-30)
    S[~np.isfinite(S)] = 0.0
    Sh = np.where(FY >= 0, S, 0.0)                          # half plane (Hermitian spectrum)

    def peak(M):
        i, j = np.unravel_index(np.argmax(M), M.shape)
        di, dj = _subpixel_peak(S, i, j)
        return np.array([fx[j] + dj / W_, fy[i] + di / H_]), M[i, j]

    k1, a1 = peak(Sh)
    ang = np.arctan2(FY, FX) - np.arctan2(k1[1], k1[0])
    ang = np.abs((ang + np.pi / 2) % np.pi - np.pi / 2)      # angle between lines, [0, pi/2]
    near = (np.abs(ang - np.pi / 2) < np.radians(20)) & \
           (np.abs(Rf / np.hypot(*k1) - 1) < 0.15)
    k2, a2 = peak(np.where(near, Sh, 0.0))
    if a2 < 0.2 * a1:
        fail("no checkerboard pattern found in the target spectrum")
    E = np.array([k1 + k2, k1 - k2])                         # rows: e_u*, e_v*
    return np.linalg.inv(E), k1, k2                           # columns: u, v basis [px]


# Description : Number of squares of the board from the checker mask: along each axis, the
#               squares are counted where the row (column) profile of the mask is above half of
#               its plateau. The edge squares are ambiguous (an outside square next to a board
#               square can look like a board square), so for a square board the smaller count is
#               kept.
#@input  : mask (np.ndarray bool (nv, nu)) : squares detected as board
#@input  : square_board (bool) : board with as many rows as columns
#@return: tuple (nu, nv) : number of squares
def estimate_size(mask: np.ndarray, square_board: bool = True):
    def count(profile):
        plateau = np.median(profile[profile > 0.6 * profile.max()])
        on = profile >= 0.5 * plateau
        best = cur = 0
        for o in on:
            cur = cur + 1 if o else 0
            best = max(best, cur)
        return best

    rs, cs = mask.sum(1), mask.sum(0)
    nu = count(mask[rs > 0.5 * rs.max()].mean(0))
    nv = count(mask[:, cs > 0.5 * cs.max()].mean(1))
    if square_board:
        nu = nv = min(nu, nv)
    return int(nu), int(nv)


# Description : Sub-pixel saddle points: a quadratic surface is fitted by least squares to the
#               smoothed image in a window around each guess, and the corner is the stationary
#               point of that surface (4 iterations). Points that are not saddles are flagged.
#@input  : img (np.ndarray float32) : smoothed image
#@input  : pts (np.ndarray (n, 2)) : first guesses (col, row)
#@input  : hw (int) : half width of the window [px]
#@return: tuple (refined (n, 2), ok (n,) bool)
def refine_saddles(img: np.ndarray, pts: np.ndarray, hw: int):
    H_, W_ = img.shape
    dy, dx = np.mgrid[-hw:hw + 1, -hw:hw + 1]
    dx, dy = dx.ravel().astype(np.float64), dy.ravel().astype(np.float64)
    w = np.exp(-(dx ** 2 + dy ** 2) / (2 * (0.6 * hw) ** 2))
    A = np.column_stack([dx ** 2, dx * dy, dy ** 2, dx, dy, np.ones_like(dx)]) * w[:, None]
    pinv = np.linalg.pinv(A)                                   # (6, m)
    p = pts.astype(np.float64).copy()
    ok = np.ones(len(p), bool)
    for _ in range(4):
        c = np.rint(p).astype(int)
        inside = ((c[:, 0] >= hw) & (c[:, 0] < W_ - hw) & (c[:, 1] >= hw) & (c[:, 1] < H_ - hw))
        ok &= inside
        cc = np.where(inside[:, None], c, hw)
        patches = img[cc[:, 1][:, None] + dy.astype(int)[None], cc[:, 0][:, None] + dx.astype(int)[None]]
        a, b, cq, d, e, _ = (pinv @ (patches * w[None]).T)        # each (n,)
        det = 4 * a * cq - b ** 2
        ok &= det < 0                                              # saddle
        det = np.where(det == 0, 1.0, det)
        sx = (-2 * cq * d + b * e) / det
        sy = (b * d - 2 * a * e) / det
        ok &= (np.abs(sx) <= hw) & (np.abs(sy) <= hw)
        p = np.where(ok[:, None], c + np.column_stack([sx, sy]), p)
    return p, ok


# Description : Detect the checkerboard: lattice from the spectrum, lattice nodes put on the
#               saddle points (corners), board extent square by square, corners refined to
#               sub-pixel and fitted by a homography board(mm) -> pixel.
#@input  : img (np.ndarray (H, W)) : target image
#@input  : square (float) : square side [mm]
#@input  : size (tuple | None) : known number of squares (NU, NV), None = estimated
#@input  : square_board (bool) : estimated board has as many rows as columns
#@return: dict : H, centre [mm and px], Jacobian, board size, residual, refined corners
def detect_board(img: np.ndarray, square: float, size=None, square_board: bool = True) -> dict:
    src = img.astype(np.float32)
    H_, W_ = src.shape
    hp = src - cv2.GaussianBlur(src, (0, 0), max(H_, W_) / 60)
    B, k1, k2 = fft_lattice(hp.astype(np.float64))
    a_px = float(np.sqrt(abs(np.linalg.det(B))))
    # phase of the two fundamental terms -> one lattice point x0 (corner or square centre)
    yy, xx = np.mgrid[0:H_, 0:W_]
    win = np.outer(np.hanning(H_), np.hanning(W_))
    ph = [np.angle(np.sum(win * hp * np.exp(-2j * np.pi * (k[0] * xx + k[1] * yy))))
          for k in (k1, k2)]
    K = np.array([k1, k2])
    x0 = np.linalg.solve(2 * np.pi * K, np.array([ph[0] + np.pi, ph[1]]))
    sm = cv2.GaussianBlur(src, (0, 0), max(0.08 * a_px, 0.5))

    def affine_h(origin):
        return np.array([[B[0, 0], B[0, 1], origin[0]],
                         [B[1, 0], B[1, 1], origin[1]], [0.0, 0.0, 1.0]])

    # squares around the image centre; the lattice origin moved near the image centre
    n = int(np.ceil(np.hypot(H_, W_) / a_px / 2)) + 2
    shift = np.round(np.linalg.solve(B, np.array([W_ / 2, H_ / 2]) - x0))
    x0 = x0 + B @ shift
    U, V = np.meshgrid(np.arange(-n, n), np.arange(-n, n))

    def checker_score(Hm):
        c = np.stack([U + 0.5, V + 0.5], axis=-1).astype(np.float64)
        p = apply_h(Hm, c).astype(np.float32)
        vals = cv2.remap(sm, p[..., 0], p[..., 1], cv2.INTER_LINEAR,
                         borderMode=cv2.BORDER_CONSTANT, borderValue=np.nan)
        nb = np.full_like(vals, np.nan)
        nb[1:-1, 1:-1] = 0.25 * (vals[:-2, 1:-1] + vals[2:, 1:-1] + vals[1:-1, :-2]
                                 + vals[1:-1, 2:])
        return np.where((U + V) % 2 == 0, 1.0, -1.0) * (vals - nb)

    # lattice offset: the corners of a checkerboard are saddle points of the intensity. For
    # 4 x 4 trial offsets (1/4 square), the on-board nodes are refined as saddle points; the
    # offset where most nodes converge to a saddle puts the lattice on the corners.
    amp = np.zeros_like(hp)
    for k in (k1, k2):
        ph_ = (2 * np.pi * (k[0] * xx + k[1] * yy)).astype(np.float32)
        re = cv2.GaussianBlur(hp * np.cos(ph_), (0, 0), 2 * a_px)
        im = cv2.GaussianBlur(hp * np.sin(ph_), (0, 0), 2 * a_px)
        amp += np.sqrt(re ** 2 + im ** 2)
    on_board = (amp > 0.4 * np.percentile(amp, 99.5)).astype(np.float32)
    smooth = cv2.GaussianBlur(src, (0, 0), max(a_px / 6, 1.0))
    hw = max(2, int(0.35 * a_px))
    nodes = np.stack([U, V], axis=-1).reshape(-1, 2).astype(np.float64)
    best = None
    for off in ((a_, b_) for a_ in np.arange(4) / 4 for b_ in np.arange(4) / 4):
        Hm = affine_h(x0 + B @ np.array(off))
        p_ = apply_h(Hm, nodes)
        ib = np.rint(p_).astype(int)
        inside = ((ib[:, 0] >= 0) & (ib[:, 0] < W_) & (ib[:, 1] >= 0) & (ib[:, 1] < H_))
        sel = np.flatnonzero(inside)
        sel = sel[on_board[ib[sel, 1], ib[sel, 0]] > 0]
        if sel.size > 400:
            sel = sel[np.linspace(0, sel.size - 1, 400).astype(int)]
        if sel.size == 0:
            continue
        _, ok_ = refine_saddles(smooth, p_[sel], hw)
        if best is None or ok_.mean() > best[0]:
            best = (ok_.mean(), Hm)
    if best is None:
        fail("checkerboard corners not found in the target")
    H_sq = best[1]
    score = checker_score(H_sq)

    def board_extent(sc):
        ref = np.nanpercentile(np.abs(sc), 90)
        sgn = np.sign(np.nansum(np.where(np.abs(sc) > 0.5 * ref, sc, 0.0)))
        mask = np.nan_to_num(sgn * sc / ref) > SCORE_FRAC
        lab, nlab = label(mask)
        if nlab == 0:
            fail("board extent not found in the target")
        comp = lab == np.bincount(lab[mask]).argmax()
        box = U[comp].min(), U[comp].max() + 1, V[comp].min(), V[comp].max() + 1
        n_uv = size if size is not None else estimate_size(mask & comp, square_board)
        est["n"] = n_uv
        # board size: window of nu x nv squares with the largest checker score,
        # ties broken by the distance to the detected component
        nu, nv = n_uv
        val = np.nan_to_num(sgn * sc / ref, nan=-1.0).clip(-1.0, 1.5) - 0.5
        cs = np.pad(val.cumsum(0).cumsum(1), ((1, 0), (1, 0)))
        tot = cs[nv:, nu:] - cs[:-nv, nu:] - cs[nv:, :-nu] + cs[:-nv, :-nu]
        cu = 0.5 * (box[0] + box[1]) - U[0, 0] - nu / 2
        cv_ = 0.5 * (box[2] + box[3]) - V[0, 0] - nv / 2
        jv, ju = np.mgrid[0:tot.shape[0], 0:tot.shape[1]]
        tot = tot - 1e-6 * np.hypot(ju - cu, jv - cv_)
        jv, ju = np.unravel_index(np.argmax(tot), tot.shape)
        u0_, v0_ = U[0, 0] + ju, V[0, 0] + jv
        return u0_, u0_ + nu, v0_, v0_ + nv

    est = {}
    u0, u1, v0, v1 = board_extent(score)

    # sub-pixel refinement of the inner corners + homography (RANSAC)
    cu, cv_ = np.meshgrid(np.arange(u0 + 1, u1), np.arange(v0 + 1, v1))
    board = np.column_stack([cu.ravel(), cv_.ravel()]).astype(np.float64)
    guess = apply_h(H_sq, board).astype(np.float32).reshape(-1, 1, 2)
    ok = ((guess[:, 0, 0] > hw + 2) & (guess[:, 0, 0] < W_ - hw - 3)
          & (guess[:, 0, 1] > hw + 2) & (guess[:, 0, 1] < H_ - hw - 3))
    board, guess = board[ok], guess[ok]
    ref2, sad_ok = refine_saddles(smooth, guess.reshape(-1, 2), hw)
    ref_c = ref2.astype(np.float32).reshape(-1, 1, 2)
    moved = np.where(sad_ok, np.linalg.norm(ref2 - guess.reshape(-1, 2), axis=1), np.inf)
    keep = moved < 0.3 * a_px
    refined = False
    resid = np.nan
    if keep.sum() >= 12:
        Hr, inl = cv2.findHomography(board[keep], ref_c[keep].reshape(-1, 2), cv2.RANSAC,
                                     max(1.0, 0.08 * a_px))
        if Hr is not None:
            inl = inl.ravel().astype(bool)
            r_ = np.linalg.norm(apply_h(Hr, board[keep][inl]) - ref_c[keep][inl, 0], axis=1)
            Jr = np.column_stack([apply_h(Hr, np.array([0.5 * (u0 + u1) + 1, 0.5 * (v0 + v1)])),
                                  apply_h(Hr, np.array([0.5 * (u0 + u1), 0.5 * (v0 + v1) + 1]))]) \
                - apply_h(Hr, np.array([0.5 * (u0 + u1), 0.5 * (v0 + v1)]))[:, None]
            cosang = abs(Jr[:, 0] @ Jr[:, 1]) / np.prod(np.linalg.norm(Jr, axis=0))
            ratio = np.linalg.norm(Jr[:, 0]) / np.linalg.norm(Jr[:, 1])
            if inl.mean() > 0.6 and cosang < 0.05 and abs(ratio - 1) < 0.05:
                H_sq, resid, refined = Hr, float(np.median(r_)), True
                u0, u1, v0, v1 = board_extent(checker_score(H_sq))
    if not refined:
        warn("sub-pixel corner refinement rejected: affine lattice from the spectrum is used")

    S = np.diag([1.0 / square, 1.0 / square, 1.0])
    H = H_sq @ S
    centre_mm = np.array([0.5 * (u0 + u1), 0.5 * (v0 + v1)]) * square
    c_px = apply_h(H, centre_mm)
    J = np.column_stack([apply_h(H, centre_mm + [1e-3, 0]) - c_px,
                         apply_h(H, centre_mm + [0, 1e-3]) - c_px]) / 1e-3   # px / mm
    box = (np.array([[u0, v0], [u1, v0], [u1, v1], [u0, v1], [u0, v0]]) * square).tolist()
    return dict(H=H, centre_mm=centre_mm, centre_px=c_px, J=J, resid=resid, refined=refined,
                box_mm=box,
                n_squares=(int(u1 - u0), int(v1 - v0)), n_corners=int(keep.sum()),
                estimated=size is None,
                a_fft=a_px)


# Description : Signed permutation R so that physical y goes to the image right and physical
#               z to the image top (board axes can come out of OpenCV in any order).
#@input  : J (np.ndarray (2,2)) : Jacobian board(mm) -> pixel at the board centre
#@return: np.ndarray (2,2) : R, board delta = R @ (dy, dz)
def axes_permutation(J: np.ndarray) -> np.ndarray:
    best, best_val = None, -np.inf
    for P in (np.eye(2), np.array([[0.0, 1.0], [1.0, 0.0]])):
        for sy in (1, -1):
            for sz in (1, -1):
                R = P @ np.diag([sy, sz])
                M = J @ R
                val = M[0, 0] - M[1, 1]
                if val > best_val:
                    best, best_val = R, val
    return best


# Description : Physical (y, z) [mm] -> pixel mapping of a calibration. y0_mm is the position of
#               the burner axis from the board centre, zc_mm the height of the board centre
#               above z = 0.
#@input  : cal (dict) : calibration
#@input  : Y, Z (np.ndarray) : physical coordinates [mm]
#@return: np.ndarray (..., 2) : pixel coordinates (col, row)
def phys_to_px(cal: dict, Y: np.ndarray, Z: np.ndarray) -> np.ndarray:
    R = np.asarray(cal["R"])
    d = np.stack([Y + cal.get("y0_mm", 0.0), Z - cal["zc_mm"]], axis=-1)
    b = np.asarray(cal["centre_mm"]) + d @ R.T
    return apply_h(np.asarray(cal["H"]), b)


# Description : Offset (y, z) [mm] of a pixel from the board centre, in the physical axes.
#@input  : cal (dict) : calibration (zc_mm and y0_mm not needed)
#@input  : p (array (2,)) : pixel (col, row)
#@return: np.ndarray (2,) : (dy, dz) [mm]
def board_offset(cal: dict, p) -> np.ndarray:
    b = apply_h(np.linalg.inv(np.asarray(cal["H"])), np.asarray(p, np.float64))
    return np.asarray(cal["R"]).T @ (b - np.asarray(cal["centre_mm"]))


# Description : Height of the board centre above z = 0, from one pixel lying on z = 0.
#@input  : cal (dict) : calibration (zc_mm not needed)
#@input  : p (array (2,)) : pixel (col, row) on the z = 0 line
#@return: float : zc [mm]
def zc_from_pixel(cal: dict, p) -> float:
    return float(-board_offset(cal, p)[1])


# Description : Switch matplotlib to an interactive backend (None if there is no display).
#@return: str | None : backend name
def interactive_backend():
    if sys.platform.startswith("linux") and not (os.environ.get("DISPLAY")
                                                 or os.environ.get("WAYLAND_DISPLAY")):
        return None
    for backend in ("MacOSX", "QtAgg", "Qt5Agg", "TkAgg", "GTK3Agg", "WXAgg"):
        try:
            plt.switch_backend(backend)
            return backend
        except Exception:
            continue
    return None


# Description : Draw the calibration overlay: 5 mm grid, axis y = 0 (yellow), z = 0 (red),
#               detected board and its centre (cyan).
#@input  : ax (Axes) : axes showing the target image
#@input  : cal (dict) : calibration
#@return: None
def draw_overlay(ax, cal: dict) -> None:
    for y in np.arange(-100, 101, 5):
        p = phys_to_px(cal, np.full(200, float(y)), np.linspace(-20, 150, 200))
        ax.plot(p[:, 0], p[:, 1], color="y" if y == 0 else "w", lw=1.2 if y == 0 else 0.3,
                alpha=0.9 if y == 0 else 0.5)
    for z in np.arange(-20, 151, 5):
        p = phys_to_px(cal, np.linspace(-100, 100, 200), np.full(200, float(z)))
        ax.plot(p[:, 0], p[:, 1], color="r" if z == 0 else "w", lw=1.2 if z == 0 else 0.3,
                alpha=0.9 if z == 0 else 0.5)
    c = phys_to_px(cal, np.array(-cal.get("y0_mm", 0.0)), np.array(cal["zc_mm"]))
    ax.plot(*c, "c+", ms=18, mew=2)
    if cal.get("box_mm"):
        bx = apply_h(np.asarray(cal["H"]), np.asarray(cal["box_mm"]))
        ax.plot(bx[:, 0], bx[:, 1], "c-", lw=1.0)


# Description : One point clicked in two steps: a rough click on the whole image, then a
#               precise click in a zoomed view around it. Enter (or a right click) on the first
#               view returns None (keep the default); on the zoomed view it keeps the rough
#               click.
#@input  : u8 (np.ndarray uint8) : image shown
#@input  : title (str) : instruction
#@input  : half_px (float) : half size of the zoomed view [px]
#@input  : draw (callable | None) : draw(ax) adds guides to both views
#@return: np.ndarray (2,) | None : clicked pixel (col, row)
def click_point(u8: np.ndarray, title: str, half_px: float, draw=None):
    from matplotlib.backend_bases import MouseButton
    H_, W_ = u8.shape
    fig, ax = plt.subplots(figsize=(9, 9))
    ax.imshow(u8, cmap="gray")
    if draw:
        draw(ax)
    ax.set_xlim(0, W_)
    ax.set_ylim(H_, 0)
    ax.set_title(title + "\n(left click; Enter or right click = keep the default)", fontsize=10)
    pts = plt.ginput(1, timeout=0, mouse_add=MouseButton.LEFT, mouse_pop=None,
                     mouse_stop=MouseButton.RIGHT)
    plt.close(fig)
    if not pts:
        return None
    x, y = pts[0]
    fig, ax = plt.subplots(figsize=(9, 9))
    ax.imshow(u8, cmap="gray", interpolation="nearest")
    if draw:
        draw(ax)
    ax.plot(x, y, "m+", ms=25, mew=1)
    ax.set_xlim(max(0, x - half_px), min(W_, x + half_px))
    ax.set_ylim(min(H_, y + half_px), max(0, y - half_px))
    ax.set_title("Zoom: click precisely (Enter = keep the first click)", fontsize=10)
    pts2 = plt.ginput(1, timeout=0, mouse_add=MouseButton.LEFT, mouse_pop=None,
                      mouse_stop=MouseButton.RIGHT)
    plt.close(fig)
    return np.array(pts2[0] if pts2 else (x, y), dtype=float)


# Description : Interactive placement of z = 0 and of the axis y = 0 on the target image,
#               then a check view with the mm grid (Enter: accept, r: redo).
#@input  : img (np.ndarray) : target image
#@input  : cal (dict) : calibration (board detected; zc_mm / y0_mm are set here)
#@return: None (cal updated)
def interactive_calibration(img: np.ndarray, cal: dict) -> None:
    backend = interactive_backend()
    if backend is None:
        fail("no display to place z = 0 and the axis interactively. Run the calibration once on "
             "a machine with a screen (it is saved in paths.calibration and reused), or set "
             "calibration.zc_mm (and calibration.y0_mm) in the parameters")
    u8 = to_uint8(img)
    half = max(25.0, 3.0 * cal["scale_px_mm"])                     # zoom: +-3 mm
    c = np.asarray(cal["centre_px"])
    print(paint("\n      Interactive calibration (a window opens)", "bold"))
    try:
        while True:
            def guides_z(ax):
                bx = apply_h(np.asarray(cal["H"]), np.asarray(cal["box_mm"]))
                ax.plot(bx[:, 0], bx[:, 1], "c-", lw=0.8)
                ax.plot(*c, "c+", ms=15, mew=1.5)

            p = None
            while p is None:
                info("Step 1/2", "click on z = 0 (chamber back plane / bottom of the cylinder)")
                p = click_point(u8, "1/2  Click on z = 0: chamber back plane (bottom of the "
                                    "cylinder)", half, guides_z)
                if p is None:
                    warn("z = 0 is required: click on it")
            cal["zc_mm"] = zc_from_pixel(cal, p)
            cal["y0_mm"] = 0.0

            def guides_y(ax):
                guides_z(ax)
                q = phys_to_px(cal, np.linspace(-100, 100, 200), np.zeros(200))
                ax.plot(q[:, 0], q[:, 1], "r-", lw=1.0)
                q = phys_to_px(cal, np.zeros(200), np.linspace(-20, 150, 200))
                ax.plot(q[:, 0], q[:, 1], "y--", lw=1.0)

            info("Step 2/2", "click on the burner axis y = 0, or Enter to keep the board centre")
            p = click_point(u8, "2/2  Click on the burner axis y = 0 (yellow dashes: board "
                                "centre)", half, guides_y)
            if p is not None:
                cal["y0_mm"] = float(board_offset(cal, p)[0])

            fig, ax = plt.subplots(figsize=(9, 9))
            ax.imshow(u8, cmap="gray")
            draw_overlay(ax, cal)
            ax.set_xlim(0, u8.shape[1])
            ax.set_ylim(u8.shape[0], 0)
            ax.set_title(f"z = 0 at {cal['zc_mm']:.2f} mm below the board centre, axis at "
                         f"{cal['y0_mm']:+.2f} mm from it\n"
                         "Enter / click: accept      r: redo", fontsize=10)
            key = {}
            fig.canvas.mpl_connect("key_press_event", lambda e: key.update(k=e.key))
            redo = False
            while plt.fignum_exists(fig.number):
                r = plt.waitforbuttonpress(timeout=-1)
                if r is None:
                    break
                redo = bool(r) and key.get("k") in ("r", "R")
                break
            plt.close(fig)
            if not redo:
                return
            info("Redo", "z = 0 and axis placed again")
    finally:
        plt.switch_backend("Agg")


# Description : Build the calibration of one camera, or read the saved one.
#@input  : cfg (dict) : parameters
#@return: tuple (cal dict, target image or None)
def calibrate(cfg: dict):
    p, c = cfg["paths"], cfg["calibration"]
    saved = p["calibration"]
    reuse = saved and os.path.isfile(saved) and not c["recompute"] and not cfg.get("_recalibrate")
    if reuse:
        with open(saved) as f:
            cal = json.load(f)
        if p["target"] and os.path.abspath(cal.get("target", "")) != os.path.abspath(p["target"]):
            warn(f"{os.path.basename(saved)} was made with {cal.get('target')}, not with "
                 f"paths.target = {p['target']}: calibration recomputed")
            reuse = False
    if reuse:
        info("Calibration file", f"{saved}  (les-exp-compare --recalibrate to redo it)")
        info("Scale", f"{cal['scale_px_mm']:.3f} px/mm  (target {os.path.basename(cal['target'])})")
        info("Board", f"{cal['n_squares'][0]} x {cal['n_squares'][1]} squares")
        info("z = 0", f"{cal['zc_mm']:.3f} mm below the board centre")
        info("Axis y = 0", f"{cal.get('y0_mm', 0.0):+.3f} mm from the board centre")
        img = read_image(cal["target"])[0] if os.path.isfile(cal["target"]) else None
        return cal, img
    if not p["target"]:
        fail("paths.target is empty and no saved calibration found")
    img, _ = read_image(p["target"], cfg["experiment"]["channel"])
    size = tuple(c["board_squares"]) if c["board_squares"] else None
    b = detect_board(img, c["square_mm"], size, c["square_board"])
    R = axes_permutation(b["J"])
    JR = b["J"] @ R
    scale = float(np.sqrt(abs(np.linalg.det(JR))))
    angle = float(np.degrees(np.arctan2(JR[1, 0], JR[0, 0])))
    cal = dict(target=p["target"], image_shape=list(img.shape), square_mm=c["square_mm"],
               H=b["H"].tolist(), centre_mm=b["centre_mm"].tolist(),
               centre_px=b["centre_px"].tolist(), R=R.tolist(), scale_px_mm=scale,
               angle_deg=angle, n_squares=list(b["n_squares"]), box_mm=b["box_mm"],
               zc_mm=None)
    info("Lattice (spectrum)", f"{b['a_fft']:.2f} px per square")
    if b["refined"]:
        info("Refined corners", f"{b['n_corners']}  (median homography residual "
                                f"{b['resid']:.2f} px)")
    info("Board size", f"{b['n_squares'][0]} x {b['n_squares'][1]} squares"
                       + ("  (estimated from the target)" if b["estimated"]
                          else "  (calibration.board_squares)"))
    info("Scale", f"{scale:.3f} px/mm  ({1000 / scale:.1f} µm/px)")
    info("Rotation", f"{angle:+.2f}°")
    info("Board centre (axis)", f"col {b['centre_px'][0]:.1f}, row {b['centre_px'][1]:.1f} px")

    cal["y0_mm"] = float(c["y0_mm"])
    if c["zc_mm"] is not None:                     # non-interactive fallbacks
        cal["zc_mm"] = float(c["zc_mm"])
        src = "calibration.zc_mm"
    elif c["z0_px"] is not None:
        cal["zc_mm"] = zc_from_pixel(cal, [b["centre_px"][0], c["z0_px"]])
        src = f"calibration.z0_px = {c['z0_px']}"
    else:                                          # default: placed with the mouse
        interactive_calibration(img, cal)
        src = "clicked"
    info("z = 0", f"{cal['zc_mm']:.3f} mm below the board centre ({src})")
    info("Axis y = 0", f"{cal['y0_mm']:+.3f} mm from the board centre"
                       + (" (board centre)" if cal["y0_mm"] == 0 else f" ({src})"))
    if saved:
        os.makedirs(os.path.dirname(saved) or ".", exist_ok=True)
        with open(saved, "w") as f:
            json.dump(cal, f, indent=2)
        info("Saved", saved)
    return cal, img


# Description : Calibration check figure: target, board corners, axis, z = 0 and a mm grid.
#@input  : path (str) : output PNG
#@input  : img (np.ndarray) : target image
#@input  : cal (dict) : calibration
#@return: None
def plot_calibration(path: str, img: np.ndarray, cal: dict) -> None:
    fig, ax = plt.subplots(figsize=(7, 7))
    ax.imshow(to_uint8(img), cmap="gray")
    H_, W_ = img.shape
    draw_overlay(ax, cal)
    ax.set_xlim(0, W_)
    ax.set_ylim(H_, 0)
    ax.set_title(f"{os.path.basename(cal['target'])} — {cal['scale_px_mm']:.2f} px/mm, "
                 f"board {cal['n_squares'][0]}x{cal['n_squares'][1]}\n"
                 "yellow: axis y = 0   red: z = 0   white: 5 mm grid   cyan: detected board and its centre",
                 fontsize=9)
    ax.axis("off")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)
