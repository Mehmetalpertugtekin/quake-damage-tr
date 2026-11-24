"""Optical-to-optical alignment between a BRIGHT pre-event tile and a Maxar post-event image.

Both images are first resampled onto the same georeferenced grid (scripts/align_post_event.py).
The residual shift between the two acquisitions is a few metres and, at the steep off-nadir angles
of most Kahramanmaras scenes (median 34 deg), it varies smoothly from tile to tile with terrain.

Per tile, `ncc_shift_search` finds the integer shift that maximises the normalised cross-correlation
(NCC) of the two gradient-magnitude images (coarse search at half resolution, then refined at full
resolution with a sub-pixel parabola fit). Gradients are used instead of raw intensities because
brightness, snow and season differ between a pre-event and a post-event image.

The search also reports how *ambiguous* the peak is: the fraction of tested shifts whose score is
within `delta` of the best one. Low-texture tiles (fields, bare hills) have a flat score surface, so
their own estimate is unreliable; `neighbour_consensus` replaces such tiles by the median shift of
reliable tiles nearby in the same scene.
"""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass

import numpy as np
from scipy import ndimage


@dataclass
class ShiftEstimate:
    shift: tuple[float, float]   # (dy, dx) in pixels to apply to the post image
    ncc: float                   # gradient NCC at the best shift (higher is better)
    ambiguity: float             # share of searched shifts within `delta` of the best score
    reliable: bool


def _to_gray(img: np.ndarray) -> np.ndarray:
    img = np.asarray(img, dtype=np.float32)
    if img.ndim == 3:  # (C, H, W) or (H, W, C)
        img = img[:3].mean(axis=0) if img.shape[0] <= 4 else img[..., :3].mean(axis=-1)
    return img


def gradient_magnitude(img: np.ndarray, sigma: float = 1.0) -> np.ndarray:
    g = ndimage.gaussian_filter(_to_gray(img), sigma)
    return np.hypot(ndimage.sobel(g, 0), ndimage.sobel(g, 1))


def _ncc_at(a: np.ndarray, b: np.ndarray, valid_b: np.ndarray, dy: int, dx: int, m: int) -> float:
    """NCC between a[y, x] and b[y - dy, x - dx] over the inner region (margin m >= max shift)."""
    h, w = a.shape
    aa = a[m:h - m, m:w - m]
    bb = b[m - dy:h - m - dy, m - dx:w - m - dx]
    v = valid_b[m - dy:h - m - dy, m - dx:w - m - dx]
    if v.sum() < 0.5 * v.size:
        return -1.0
    aa, bb = aa[v], bb[v]
    aa = aa - aa.mean()
    bb = bb - bb.mean()
    denom = np.sqrt((aa * aa).sum() * (bb * bb).sum())
    return float((aa * bb).sum() / denom) if denom > 0 else -1.0


def _parabola(fm: float, f0: float, fp: float) -> float:
    d = fm - 2 * f0 + fp
    return 0.0 if d >= 0 else float(np.clip(0.5 * (fm - fp) / d, -0.5, 0.5))


def ncc_shift_search(pre: np.ndarray, post: np.ndarray, max_shift: int = 30, delta: float = 0.02,
                     max_ambiguity: float = 0.03, min_ncc: float = 0.2) -> ShiftEstimate:
    """Find the shift that best aligns `post` onto `pre` and say how trustworthy it is."""
    a = gradient_magnitude(pre)
    valid = _to_gray(post) > 0
    b = gradient_magnitude(post) * valid

    # coarse search at half resolution
    a2, b2, v2 = a[::2, ::2], b[::2, ::2], valid[::2, ::2]
    r = max_shift // 2
    scores = np.full((2 * r + 1, 2 * r + 1), -1.0)
    for i, dy in enumerate(range(-r, r + 1)):
        for j, dx in enumerate(range(-r, r + 1)):
            scores[i, j] = _ncc_at(a2, b2, v2, dy, dx, r + 1)
    best = scores.max()
    ambiguity = float((scores >= best - delta).mean())
    ci, cj = np.unravel_index(int(scores.argmax()), scores.shape)
    cy, cx = 2 * (ci - r), 2 * (cj - r)

    # refine at full resolution around the coarse peak
    m = max_shift + 3
    fine = {(dy, dx): _ncc_at(a, b, valid, dy, dx, m)
            for dy in range(cy - 2, cy + 3) for dx in range(cx - 2, cx + 3)}
    (by, bx), f0 = max(fine.items(), key=lambda kv: kv[1])
    get = lambda dy, dx: fine.get((dy, dx), _ncc_at(a, b, valid, dy, dx, m))
    sy = by + _parabola(get(by - 1, bx), f0, get(by + 1, bx))
    sx = bx + _parabola(get(by, bx - 1), f0, get(by, bx + 1))
    reliable = ambiguity <= max_ambiguity and f0 >= min_ncc
    return ShiftEstimate((float(sy), float(sx)), float(f0), ambiguity, bool(reliable))


def neighbour_consensus(tiles: dict[str, dict], radius_m: float = 1000.0,
                        min_neighbours: int = 2) -> dict[str, tuple[float, float, str]]:
    """Final shift per tile.

    tiles: tile -> {"scene", "x", "y" (tile centre, metres), "dy", "dx", "reliable"}
    returns tile -> (dy, dx, source):
        "own"        reliable tile keeps its estimate
        "neighbours" unreliable tile gets the median of >= min_neighbours reliable tiles of the same
                     scene within radius_m
        "rejected"   unreliable tile without enough reliable neighbours (shift is NaN)
    """
    by_scene = defaultdict(list)
    for name, t in tiles.items():
        if t["reliable"]:
            by_scene[t["scene"]].append(t)
    out = {}
    for name, t in tiles.items():
        if t["reliable"]:
            out[name] = (t["dy"], t["dx"], "own")
            continue
        near = [n for n in by_scene[t["scene"]]
                if np.hypot(n["x"] - t["x"], n["y"] - t["y"]) <= radius_m]
        if len(near) >= min_neighbours:
            out[name] = (float(np.median([n["dy"] for n in near])),
                         float(np.median([n["dx"] for n in near])), "neighbours")
        else:
            out[name] = (float("nan"), float("nan"), "rejected")
    return out


def apply_shift(img: np.ndarray, shift: tuple[float, float]) -> np.ndarray:
    """Shift an image (H, W) or (C, H, W) by (dy, dx) with bilinear interpolation (0 outside)."""
    img = np.asarray(img, dtype=np.float32)
    if img.ndim == 2:
        return ndimage.shift(img, shift, order=1, mode="constant", cval=0)
    return np.stack([ndimage.shift(ch, shift, order=1, mode="constant", cval=0) for ch in img])


def valid_fraction(img: np.ndarray, nodata: float = 0) -> float:
    """Fraction of pixels that contain data (used to reject partially covered tiles)."""
    return float(np.mean(_to_gray(img) != nodata))
