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
