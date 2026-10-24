import numpy as np
import pytest
from scipy import ndimage

from quakedmg.registration import apply_shift, estimate_shift, valid_fraction


def _scene(seed=0, size=128):
    rng = np.random.default_rng(seed)
    img = ndimage.gaussian_filter(rng.random((size, size)), 2) * 255
    img[40:70, 30:60] += 80   # a "building"
    return img.astype(np.float32)


def test_recovers_known_shift():
    pre = _scene()
    post = ndimage.shift(pre, (1.5, -2.0), order=1, mode="nearest")
    reg = estimate_shift(pre, post)
    assert reg.accepted
    assert reg.shift[0] == pytest.approx(-1.5, abs=0.2)
    assert reg.shift[1] == pytest.approx(2.0, abs=0.2)
    aligned = apply_shift(post, reg.shift)
    inner = (slice(5, -5), slice(5, -5))
    assert np.abs(aligned[inner] - pre[inner]).mean() < np.abs(post[inner] - pre[inner]).mean()


def test_rejects_large_shift():
    pre = _scene()
    post = ndimage.shift(pre, (8, 0), order=1, mode="nearest")
    reg = estimate_shift(pre, post, max_shift_px=3)
    assert not reg.accepted and "shift" in reg.reason


def test_rejects_blank_post():
    reg = estimate_shift(_scene(), np.zeros((128, 128)))
    assert not reg.accepted


def test_multiband_and_valid_fraction():
    pre = np.stack([_scene()] * 3)
    post = pre.copy()
    post[:, :, :32] = 0
    assert valid_fraction(post) == pytest.approx(0.75)
    assert estimate_shift(pre, pre).accepted


def test_scene_consensus_replaces_outlier_with_scene_median():
    from quakedmg.registration import scene_consensus
    est = {"t0": ("S", 4.1, 8.2), "t1": ("S", 0.5, 6.8), "t2": ("S", 0.9, 7.0),
           "t3": ("S", 0.5, 7.1), "t4": ("S", 215.9, -28.2),   # values from the first real run
           "u0": ("U", 30.0, 0.0)}                              # lone scene: no consensus possible
    out = scene_consensus(est, tol_px=3.0)
    assert out["t1"] == (0.5, 6.8, "tile")
    assert out["t4"][2] == "scene_median"
    assert out["t4"][:2] == pytest.approx((0.9, 7.0))   # median dy, median dx
    assert out["t0"][2] == "scene_median"        # 3.4 px from the median: just outside tolerance
    assert out["u0"] == (30.0, 0.0, "tile_only")


def test_windowed_phase_is_robust_to_brightness_change():
    pre = _scene(5, 256)
    post = ndimage.shift(pre, (4, -6), order=1, mode="nearest") * 0.5 + 40   # darker post image
    reg = estimate_shift(pre, post)
    assert reg.accepted
    assert reg.shift == pytest.approx((-4, 6), abs=0.5)
