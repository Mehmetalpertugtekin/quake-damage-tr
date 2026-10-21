"""Optical-to-optical alignment between a BRIGHT pre-event tile and a Maxar post-event image.

Both images are first resampled onto the same georeferenced grid (see scripts/align_post_event.py);
the residual shift (usually a few pixels from orthorectification differences) is then estimated
with phase correlation and corrected. Tiles whose shift is too large or whose correlation is too
weak are rejected rather than silently kept.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy import ndimage
from skimage.registration import phase_cross_correlation


@dataclass
class RegistrationResult:
    shift: tuple[float, float]   # (dy, dx) in pixels to apply to the post image
    error: float                 # normalized RMS error reported by phase correlation (0 = perfect)
    accepted: bool
    reason: str


def _to_gray(img: np.ndarray) -> np.ndarray:
    img = np.asarray(img, dtype=np.float32)
    if img.ndim == 3:  # (H, W, C) or (C, H, W)
        img = img.mean(axis=0) if img.shape[0] <= 4 else img.mean(axis=-1)
    return img


def estimate_shift(pre: np.ndarray, post: np.ndarray, upsample: int = 10,
                   max_shift_px: float = 3.0, max_error: float = 0.9) -> RegistrationResult:
    """Estimate the (dy, dx) that aligns `post` onto `pre`."""
    a, b = _to_gray(pre), _to_gray(post)
    if a.shape != b.shape:
        return RegistrationResult((0.0, 0.0), 1.0, False, "shape mismatch")
    if a.std() == 0 or b.std() == 0:
        return RegistrationResult((0.0, 0.0), 1.0, False, "empty or constant image")
    shift, error, _ = phase_cross_correlation(a, b, upsample_factor=upsample, normalization=None)
    dy, dx = float(shift[0]), float(shift[1])
    magnitude = float(np.hypot(dy, dx))
    if error > max_error:
        return RegistrationResult((dy, dx), float(error), False, "weak correlation")
    if magnitude > max_shift_px:
        return RegistrationResult((dy, dx), float(error), False, f"shift {magnitude:.2f}px > {max_shift_px}px")
    return RegistrationResult((dy, dx), float(error), True, "ok")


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
