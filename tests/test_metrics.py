import numpy as np
import pytest

from quakedmg.labels import IGNORE_INDEX
from quakedmg.metrics import (confusion_matrix, damage_f1, localization_f1, miou,
                              per_class_scores, summary, xview2_score)


def test_perfect_prediction():
    y = np.array([0, 1, 2, 3, 3, 0])
    assert localization_f1(y, y) == 1.0
    assert damage_f1(y, y) == 1.0
    assert xview2_score(y, y) == pytest.approx(1.0)
    assert miou(y, y) == 1.0


def test_hand_example():
    # 6 building pixels + 2 background; one destroyed predicted as damaged,
    # one intact predicted as background (missed), one background predicted as building.
    y_true = np.array([1, 1, 2, 2, 3, 3, 0, 0])
    y_pred = np.array([1, 0, 2, 2, 3, 2, 1, 0])
    # localization: TP=5, FP=1, FN=1 -> F1 = 10/12
    assert localization_f1(y_true, y_pred) == pytest.approx(10 / 12)
    pcs = per_class_scores(y_true, y_pred)
    assert pcs[3]["recall"] == pytest.approx(0.5)          # 1 of 2 destroyed found
    assert pcs[2]["precision"] == pytest.approx(2 / 3)     # 3 predicted damaged, 2 correct
    s = summary(y_true, y_pred)
    assert 0 < s["xview2"] < 1


def test_damage_f1_zero_if_class_missed():
    y_true = np.array([1, 2, 3])
    y_pred = np.array([1, 2, 2])
    assert damage_f1(y_true, y_pred) == 0.0


def test_ignore_index_skipped():
    y_true = np.array([1, IGNORE_INDEX])
    y_pred = np.array([1, 3])
    assert confusion_matrix(y_true, y_pred).sum() == 1
