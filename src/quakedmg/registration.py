"""Optical-to-optical alignment between a BRIGHT pre-event tile and a Maxar post-event image.

Both images are first resampled onto the same georeferenced grid (see scripts/align_post_event.py).
The residual shift (a few metres between two Maxar acquisitions; ~7-9 px observed on the first
Kahramanmaras tiles) is estimated per tile with Hann-windowed phase correlation, which is robust to
the brightness and season differences between a pre-event and a post-event image.

A single tile can still lock onto a wrong peak (e.g. fields with little texture). Tiles cut from the
same post-event scene share the same geolocation error, so `scene_consensus` replaces a tile's
estimate by its scene median when the two disagree.
"""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass

import numpy as np
from scipy import ndimage
from skimage.registration import phase_cross_correlation


@dataclass
class RegistrationResult:
    shift: tuple[float, float]   # (dy, dx) in pixels to apply to the post image
    error: float                 # error reported by phase correlation (lower is better)
    accepted: bool
    reason: str


def _to_gray(img: np.ndarray) -> np.ndarray:
    img = np.asarray(img, dtype=np.float32)
    if img.ndim == 3:  # (H, W, C) or (C, H, W)
        img = img.mean(axis=0) if img.shape[0] <= 4 else img.mean(axis=-1)
    return img


def estimate_shift(pre: np.ndarray, post: np.ndarray, upsample: int = 10,
                   max_shift_px: float = 20.0) -> RegistrationResult:
    """Estimate the (dy, dx) that aligns `post` onto `pre` (Hann-windowed phase correlation)."""
    a, b = _to_gray(pre), _to_gray(post)
    if a.shape != b.shape:
        return RegistrationResult((0.0, 0.0), 1.0, False, "shape mismatch")
    if a.std() == 0 or b.std() == 0:
        return RegistrationResult((0.0, 0.0), 1.0, False, "empty or constant image")
    win = np.outer(np.hanning(a.shape[0]), np.hanning(a.shape[1])).astype(np.float32)
    a = (a - a.mean()) * win
    b = (b - b.mean()) * win
    shift, error, _ = phase_cross_correlation(a, b, upsample_factor=upsample, normalization="phase")
    dy, dx = float(shift[0]), float(shift[1])
    magnitude = float(np.hypot(dy, dx))
    if magnitude > max_shift_px:
        return RegistrationResult((dy, dx), float(error), False, f"shift {magnitude:.2f}px > {max_shift_px}px")
    return RegistrationResult((dy, dx), float(error), True, "ok")


def scene_consensus(estimates: dict[str, tuple[str, float, float]], tol_px: float = 3.0,
                    min_tiles: int = 3) -> dict[str, tuple[float, float, str]]:
    """Make per-tile shifts consistent within each post-event scene.

    estimates: tile -> (scene_id, dy, dx)
    returns:   tile -> (dy, dx, source) where source is "tile" (own estimate kept),
               "scene_median" (own estimate disagreed with its scene) or "tile_only"
               (scene has fewer than min_tiles tiles, so no consensus is possible).
    """
    by_scene = defaultdict(list)
    for tile, (scene, dy, dx) in estimates.items():
        by_scene[scene].append((dy, dx))
    medians = {s: tuple(np.median(np.array(v), axis=0)) for s, v in by_scene.items() if len(v) >= min_tiles}

    out = {}
    for tile, (scene, dy, dx) in estimates.items():
        if scene not in medians:
            out[tile] = (dy, dx, "tile_only")
            continue
        my, mx = medians[scene]
        if np.hypot(dy - my, dx - mx) <= tol_px:
            out[tile] = (dy, dx, "tile")
        else:
            out[tile] = (float(my), float(mx), "scene_median")
    return out


def apply_shift(img: np.ndarray, shift: tuple[float, float]) -> np.ndarray:
    """Shift an image (H, W) or (C, H, W) by (dy, dx) with bilinear interpolation."""
    img = np.asarray(img, dtype=np.float32)
    if img.ndim == 2:
        return ndimage.shift(img, shift, order=1, mode="nearest")
    return np.stack([ndimage.shift(ch, shift, order=1, mode="nearest") for ch in img])


def valid_fraction(img: np.ndarray, nodata: float = 0) -> float:
    """Fraction of pixels that contain data (used to reject partially covered tiles)."""
    g = _to_gray(img)
    return float(np.mean(g != nodata))
