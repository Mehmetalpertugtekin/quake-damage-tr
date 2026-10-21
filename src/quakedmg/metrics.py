"""Evaluation metrics for building damage assessment.

Follows the xView2 protocol:
    localization F1  : building (classes 1-3) vs background, pixel level
    damage F1        : harmonic mean of per-class F1 over damage classes,
                       computed only on pixels that are buildings in the ground truth
    xView2 score     : 0.3 * F1_loc + 0.7 * F1_dmg
Plus per-class recall (most important: destroyed) and mIoU.
"""

from __future__ import annotations

import numpy as np

from .labels import DAMAGED, DESTROYED, IGNORE_INDEX, INTACT

DAMAGE_CLASSES = (INTACT, DAMAGED, DESTROYED)


def confusion_matrix(y_true: np.ndarray, y_pred: np.ndarray, num_classes: int = 4) -> np.ndarray:
    """Rows = ground truth, columns = prediction. IGNORE_INDEX pixels are skipped."""
    t = np.asarray(y_true).ravel().astype(np.int64)
    p = np.asarray(y_pred).ravel().astype(np.int64)
    keep = t != IGNORE_INDEX
    t, p = t[keep], p[keep]
    return np.bincount(t * num_classes + p, minlength=num_classes**2).reshape(num_classes, num_classes)


def _f1(tp: float, fp: float, fn: float) -> float:
    denom = 2 * tp + fp + fn
    return 2 * tp / denom if denom > 0 else 0.0


def localization_f1(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    t = np.asarray(y_true)
    p = np.asarray(y_pred)
    keep = t != IGNORE_INDEX
    t_b, p_b = t[keep] > 0, p[keep] > 0
    tp = np.sum(t_b & p_b)
    fp = np.sum(~t_b & p_b)
    fn = np.sum(t_b & ~p_b)
    return _f1(tp, fp, fn)


def per_class_scores(y_true: np.ndarray, y_pred: np.ndarray, classes=DAMAGE_CLASSES) -> dict:
    """Precision / recall / F1 per damage class, on ground-truth building pixels only."""
    t = np.asarray(y_true)
    p = np.asarray(y_pred)
    keep = (t != IGNORE_INDEX) & (t > 0)
    t, p = t[keep], p[keep]
    out = {}
    for c in classes:
        tp = np.sum((t == c) & (p == c))
        fp = np.sum((t != c) & (p == c))
        fn = np.sum((t == c) & (p != c))
        out[c] = {
            "precision": tp / (tp + fp) if tp + fp else 0.0,
            "recall": tp / (tp + fn) if tp + fn else 0.0,
            "f1": _f1(tp, fp, fn),
            "support": int(tp + fn),
        }
    return out


def damage_f1(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """Harmonic mean of per-class F1 (xView2 definition). Zero if any class F1 is zero."""
    f1s = [s["f1"] for s in per_class_scores(y_true, y_pred).values() if s["support"] > 0]
    if not f1s or min(f1s) == 0:
        return 0.0
    return len(f1s) / sum(1.0 / f for f in f1s)


def xview2_score(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    return 0.3 * localization_f1(y_true, y_pred) + 0.7 * damage_f1(y_true, y_pred)


def miou(y_true: np.ndarray, y_pred: np.ndarray, num_classes: int = 4) -> float:
    cm = confusion_matrix(y_true, y_pred, num_classes).astype(float)
    tp = np.diag(cm)
    union = cm.sum(0) + cm.sum(1) - tp
    present = union > 0
    return float(np.mean(tp[present] / union[present])) if present.any() else 0.0


def summary(y_true: np.ndarray, y_pred: np.ndarray) -> dict:
    pcs = per_class_scores(y_true, y_pred)
    return {
        "f1_loc": localization_f1(y_true, y_pred),
        "f1_dmg": damage_f1(y_true, y_pred),
        "xview2": xview2_score(y_true, y_pred),
        "recall_destroyed": pcs[DESTROYED]["recall"],
        "recall_damaged": pcs[DAMAGED]["recall"],
        "miou": miou(y_true, y_pred),
    }
