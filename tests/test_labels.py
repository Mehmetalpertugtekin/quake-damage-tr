import numpy as np
import pytest

from quakedmg.labels import (BACKGROUND, DAMAGED, DESTROYED, IGNORE_INDEX, INTACT,
                             class_histogram, xbd_to_common)

XBD = np.array([[0, 1, 2], [3, 4, 5]])


def test_default_mapping_merges_minor_and_major():
    out = xbd_to_common(XBD)
    assert out.tolist() == [[BACKGROUND, INTACT, DAMAGED], [DAMAGED, DESTROYED, IGNORE_INDEX]]


def test_ablation_maps_minor_to_intact():
    out = xbd_to_common(XBD, minor_to="intact")
    assert out[0, 2] == INTACT and out[1, 0] == DAMAGED


def test_invalid_option():
    with pytest.raises(ValueError):
        xbd_to_common(XBD, minor_to="none")


def test_histogram_ignores_unclassified():
    h = class_histogram(xbd_to_common(XBD))
    assert h == {"background": 1, "intact": 1, "damaged": 2, "destroyed": 1}
