"""Rule-based change baseline for building damage on the Türkiye tiles (no learning).

For every reference building (connected component of the BRIGHT footprint mask, as in notebook 03)
it measures how much the post-event image differs from the pre-event image inside the footprint:

* ``diff``:  mean absolute difference of the per-tile standardised grey images,
* ``struct``: 1 - correlation of gradient magnitudes (loss of edges / roof structure).

Step 1 (``features``) writes one row per building to a resumable CSV; it processes ``--batch`` tiles per call.
Buildings mostly outside the post image get no score and are predicted intact, so the test set
is exactly the one of notebook 03. Step 2 (``fit``) chooses two thresholds per feature on the *pool* half (score < t1 intact, < t2 damaged,
else destroyed) by maximising the building-level damage F1, then reports the *test* half once.

Usage:
    python scripts/rule_baseline.py features --batch 150     # repeat until it reports 'done'
    python scripts/rule_baseline.py fit
"""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import numpy as np
import rasterio
from scipy import ndimage

DATA = Path("data/kaggle/quake-damage-tr-turkey")
SPLIT = Path("results/d1_siamese_r34/turkey_buildings.csv")   # split column written by notebook 03
OUT = Path("results/rule_baseline")
FEATS = OUT / "building_features.csv"
FIELDS = ["tile", "split", "gt", "area_px", "off_nadir", "diff", "struct"]


def grey(path: Path) -> np.ndarray:
    with rasterio.open(path) as s:
        g = s.read([1, 2, 3]).astype(np.float32).mean(0)
    return g


def standardise(g: np.ndarray, valid: np.ndarray) -> np.ndarray:
    v = g[valid]
    return (g - v.mean()) / (v.std() + 1e-6) if v.size else g * 0


def tile_rows(tile: str, split: str, off_nadir: float) -> list[dict]:
    pre = grey(DATA / "pre" / f"{tile}_pre_disaster.tif")
    post = grey(DATA / "post" / f"{tile}_post_disaster.tif")
    with rasterio.open(DATA / "target" / f"{tile}_building_damage.tif") as s:
        ref = s.read(1)
    valid = (pre > 0) & (post > 0)                       # post can have a zero-filled border after the shift
    a, b = standardise(pre, valid), standardise(post, valid)
    ga = np.hypot(ndimage.sobel(a, 0), ndimage.sobel(a, 1))
    gb = np.hypot(ndimage.sobel(b, 0), ndimage.sobel(b, 1))
    comp, _ = ndimage.label(ref > 0)
    rows = []
    for k, sl in enumerate(ndimage.find_objects(comp), 1):
        m = (comp[sl] == k)
        gt = int(np.bincount(ref[sl][m], minlength=4)[1:].argmax())        # 0 intact, 1 damaged, 2 destroyed
        mv = m & valid[sl]
        if mv.sum() < 0.5 * m.sum():
            d = s_ = float("nan")                                           # mostly outside post coverage
        else:
            d = float(np.abs(a[sl][mv] - b[sl][mv]).mean())
            x, y = ga[sl][mv], gb[sl][mv]
            c = np.corrcoef(x, y)[0, 1] if x.std() > 0 and y.std() > 0 else 0.0
            s_ = float(1 - c)
        rows.append(dict(tile=tile, split=split, gt=gt, area_px=int(m.sum()), off_nadir=off_nadir,
                         diff=round(d, 5), struct=round(s_, 5)))
    return rows


def features(batch: int) -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    split = {}
    for r in csv.DictReader(open(SPLIT)):
        split.setdefault(r["tile"], r["split"])
    info = {r["tile"]: r for r in csv.DictReader(open(DATA / "tiles.csv"))}
    done = {r["tile"] for r in csv.DictReader(open(FEATS))} if FEATS.exists() else set()
    todo = [t for t in sorted(info) if t in split and t not in done]
    new = not FEATS.exists()
    with open(FEATS, "a", newline="") as f:
        w = csv.DictWriter(f, fieldnames=FIELDS)
        if new:
            w.writeheader()
        for t in todo[:batch]:
            w.writerows(tile_rows(t, split[t], float(info[t]["off_nadir"])))
            f.flush()
    left = len(todo) - min(batch, len(todo))
    print(f"{len(done) + min(batch, len(todo))} tiles done, {left} left" + (" - done" if not left else ""))


def confusion(gt: np.ndarray, pred: np.ndarray) -> np.ndarray:
    return np.bincount(gt * 3 + pred, minlength=9).reshape(3, 3)


def scores(cm: np.ndarray) -> dict:
    f1s, out = [], {}
    for i, name in enumerate(("intact", "damaged", "destroyed")):
        tp = cm[i, i]; fp = cm[:, i].sum() - tp; fn = cm[i].sum() - tp
        f1s.append(2 * tp / (2 * tp + fp + fn) if tp else 0.0)
        out[f"recall_{name}"] = tp / cm[i].sum() if cm[i].sum() else 0.0
        out[f"precision_{name}"] = tp / cm[:, i].sum() if cm[:, i].sum() else 0.0
        out[f"f1_{name}"] = f1s[-1]
    out["f1_dmg"] = 0.0 if min(f1s) == 0 else 3 / sum(1 / x for x in f1s)
    out["accuracy"] = np.trace(cm) / cm.sum()
    out["false_alarm_rate"] = cm[0, 2] / cm[0].sum()
    return out


def predict(score: np.ndarray, t1: float, t2: float) -> np.ndarray:
    return np.where(score < t1, 0, np.where(score < t2, 1, 2))


def fit() -> None:
    rows = list(csv.DictReader(open(FEATS)))
    report = {}
    for feat in ("diff", "struct"):
        def arrays(split):
            rs = [r for r in rows if r["split"] == split]        # no post coverage -> score -inf -> "intact"
            return (np.array([int(r["gt"]) for r in rs]), np.nan_to_num(np.array([float(r[feat]) for r in rs]), nan=-np.inf),
                    np.array([float(r["off_nadir"]) for r in rs]))
        gt_p, s_p, _ = arrays("pool")
        qs = np.quantile(s_p[np.isfinite(s_p)], np.linspace(0.01, 0.995, 120))
        best = (-1, None, None)
        for i, t1 in enumerate(qs):
            for t2 in qs[i + 1:]:
                f = scores(confusion(gt_p, predict(s_p, t1, t2)))["f1_dmg"]
                if f > best[0]:
                    best = (f, float(t1), float(t2))
        _, t1, t2 = best
        gt_t, s_t, on_t = arrays("test")
        pred = predict(s_t, t1, t2)
        cm = confusion(gt_t, pred)
        res = dict(feature=feat, t1=t1, t2=t2, pool_f1_dmg=best[0], n_test=int(len(gt_t)),
                   n_no_coverage_test=sum(r["split"] == "test" and r[feat] == "nan" for r in rows),
                   confusion=cm.tolist(), **scores(cm))
        for name, sel in (("<25", on_t < 25), ("25-35", (on_t >= 25) & (on_t <= 35)), (">35", on_t > 35)):
            s = scores(confusion(gt_t[sel], pred[sel]))
            res[f"fa_rate_{name}"] = s["false_alarm_rate"]; res[f"recall_destroyed_{name}"] = s["recall_destroyed"]
            res[f"n_{name}"] = int(sel.sum())
        report[feat] = res
        print(f"{feat:7s} pool F1_dmg {best[0]:.3f} | test F1_dmg {res['f1_dmg']:.3f} acc {res['accuracy']:.3f} "
              f"destroyed R {res['recall_destroyed']:.3f} P {res['precision_destroyed']:.3f} "
              f"false alarms {res['false_alarm_rate']:.1%} (<25 {res['fa_rate_<25']:.1%}, 25-35 "
              f"{res['fa_rate_25-35']:.1%}, >35 {res['fa_rate_>35']:.1%})")
    json.dump(report, open(OUT / "results.json", "w"), indent=1, default=float)
    print("wrote", OUT / "results.json")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("step", choices=["features", "fit"])
    ap.add_argument("--batch", type=int, default=150)
    a = ap.parse_args()
    features(a.batch) if a.step == "features" else fit()
