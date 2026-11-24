import numpy as np
import pytest
from scipy import ndimage

from quakedmg.registration import (apply_shift, ncc_shift_search, neighbour_consensus,
                                   valid_fraction)


def _scene(seed=0, size=256):
    """Textured synthetic tile: smooth noise + a few sharp 'buildings' and a 'road'."""
    rng = np.random.default_rng(seed)
    img = ndimage.gaussian_filter(rng.random((size, size)), 2) * 160 + 40
    for y, x in rng.integers(20, size - 40, size=(12, 2)):
        img[y:y + 14, x:x + 18] += 60
    img[:, size // 3:size // 3 + 4] += 50
    return img.astype(np.float32)


def test_recovers_integer_shift_under_brightness_change():
    pre = _scene()
    post = ndimage.shift(pre, (4, -6), order=1, mode="nearest") * 0.5 + 30   # darker, shifted
    est = ncc_shift_search(pre, post, max_shift=12)
    assert est.reliable
    assert est.shift == pytest.approx((-4, 6), abs=0.3)


def test_recovers_subpixel_shift():
    pre = _scene(1)
    post = ndimage.shift(pre, (2.5, -1.5), order=3, mode="nearest")
    est = ncc_shift_search(pre, post, max_shift=12)
    assert est.shift == pytest.approx((-2.5, 1.5), abs=0.35)


def test_textureless_tile_is_unreliable():
    rng = np.random.default_rng(2)
    flat = ndimage.gaussian_filter(rng.random((256, 256)), 25) * 30 + 100   # bare, smooth field
    est = ncc_shift_search(flat, flat.copy(), max_shift=12)
    assert not est.reliable


def test_neighbour_consensus_own_neighbours_rejected():
    t = lambda scene, x, y, dy, dx, ok: {"scene": scene, "x": x, "y": y, "dy": dy, "dx": dx, "reliable": ok}
    tiles = {
        "a": t("S", 0, 0, 1.0, 7.0, True),
        "b": t("S", 360, 0, 3.0, 8.0, True),
        "c": t("S", 0, 360, 5.0, 9.0, True),
        "far": t("S", 5000, 0, 20.0, 14.0, True),       # reliable but outside the radius
        "other": t("U", 100, 100, 50.0, 50.0, True),    # other scene: never used as a neighbour
        "u1": t("S", 180, 180, 99.0, 99.0, False),      # unreliable, 3 reliable neighbours nearby
        "u3": t("S", 0, 1000, 99.0, 99.0, False),       # unreliable, a and c within 1200 m only
        "u2": t("S", 9000, 9000, 99.0, 99.0, False),    # unreliable, isolated
    }
    out = neighbour_consensus(tiles, radii_m=(600, 1200), min_neighbours=2)
    assert out["a"] == (1.0, 7.0, "own")
    assert out["far"][2] == "own"
    assert out["u1"] == (3.0, 8.0, "neighbours")        # median of a, b, c
    assert out["u3"][2] == "neighbours_far"
    assert out["u2"][2] == "rejected" and np.isnan(out["u2"][0])


def test_apply_shift_and_valid_fraction():
    img = np.zeros((3, 40, 40), np.float32)
    img[:, 10:20, 10:20] = 100
    moved = apply_shift(img, (5, -3))
    assert moved[0, 15:25, 7:17].mean() == pytest.approx(100)
    post = np.ones((3, 40, 40))
    post[:, :, :10] = 0
    assert valid_fraction(post) == pytest.approx(0.75)
