"""Is local fine-tuning better than making the xBD model stricter? (analysis of notebook 06)

Inputs: results/calibration/buildings_<model>.csv (per reference building: mean probabilities of
intact / damaged / destroyed, the voted class, split). Models: zero_shot, k200_full, k200_frozen.

1. Ranking without any threshold (test half): ROC-AUC and average precision of p_destroyed for
   "destroyed vs not destroyed", with a paired bootstrap over test tiles for the differences.
2. Re-thresholded zero-shot model: "destroyed" when p_destroyed >= t, t chosen on the POOL half only,
   (a) to maximise destroyed F1 on the pool, (b) to reach each fine-tuned model's false-alarm rate on
   the pool. Scored once on the test half.
3. Best case for the zero-shot model: on the test half itself, the threshold that gives exactly the
   fine-tuned model's false-alarm rate; destroyed recall and precision are compared at that point.
Usage: python scripts/calibration_analysis.py      -> results/calibration/summary.json
"""
from __future__ import annotations

import csv
import json
from pathlib import Path

import numpy as np

D = Path("results/calibration")
MODELS = [m for m in ("zero_shot", "k200_full", "k200_frozen") if (D / f"buildings_{m}.csv").exists()]


def load(name):
    rows = list(csv.DictReader(open(D / f"buildings_{name}.csv")))
    out = {}
    for split in ("pool", "test"):
        rs = [r for r in rows if r["split"] == split]
        out[split] = dict(tile=np.array([r["tile"] for r in rs]), gt=np.array([int(r["gt"]) for r in rs]),
                          vote=np.array([int(r["pred_vote"]) for r in rs]), s=np.array([float(r["p_destroyed"]) for r in rs]))
    return out


def roc_auc(y, s):
    order = np.argsort(-s, kind="mergesort"); y = y[order]
    tp, fp = np.cumsum(y), np.cumsum(~y)
    tpr, fpr = np.r_[0, tp / max(y.sum(), 1)], np.r_[0, fp / max((~y).sum(), 1)]
    return float(((fpr[1:] - fpr[:-1]) * (tpr[1:] + tpr[:-1]) / 2).sum())


def avg_precision(y, s):
    order = np.argsort(-s, kind="mergesort"); y = y[order]
    tp = np.cumsum(y); prec = tp / np.arange(1, len(y) + 1)
    return float((prec * y).sum() / max(y.sum(), 1))


def at_threshold(d, t):
    pred = d["s"] >= t
    intact, dest = d["gt"] == 0, d["gt"] == 2
    return dict(false_alarm_rate=float(pred[intact].mean()), recall_destroyed=float(pred[dest].mean()),
                precision_destroyed=float((pred & dest).sum() / max(pred.sum(), 1)), threshold=float(t))


def vote_point(d):
    pred = d["vote"] == 2; intact, dest = d["gt"] == 0, d["gt"] == 2
    return dict(false_alarm_rate=float(pred[intact].mean()), recall_destroyed=float(pred[dest].mean()),
                precision_destroyed=float((pred & dest).sum() / max(pred.sum(), 1)))


def threshold_for_fa(d, fa):
    s_int = np.sort(d["s"][d["gt"] == 0])[::-1]
    k = int(np.floor(fa * len(s_int)))
    return float(s_int[k]) + 1e-9 if k < len(s_int) else float(s_int[-1])


def threshold_max_f1(d):
    best = (-1, 0.5)
    for t in np.quantile(d["s"], np.linspace(0.5, 0.9995, 400)):
        p = at_threshold(d, t); r, pr = p["recall_destroyed"], p["precision_destroyed"]
        f = 2 * r * pr / (r + pr) if r + pr else 0
        if f > best[0]: best = (f, float(t))
    return best[1]


def main():
    data = {m: load(m) for m in MODELS}
    out = {}
    print("1. ranking of buildings by p_destroyed, test half")
    for m in MODELS:
        d = data[m]["test"]; y = d["gt"] == 2
        out[f"{m}/roc_auc"], out[f"{m}/avg_precision"] = roc_auc(y, d["s"]), avg_precision(y, d["s"])
        print(f"   {m:12s} ROC-AUC {out[f'{m}/roc_auc']:.3f}   average precision {out[f'{m}/avg_precision']:.3f}   ({int(y.sum())} destroyed of {len(y)})")
    z = data["zero_shot"]["test"]; tiles = sorted(set(z["tile"])); ti = {t: i for i, t in enumerate(tiles)}
    rng = np.random.default_rng(0)
    groups = [np.flatnonzero(z["tile"] == t) for t in tiles]
    for m in MODELS[1:]:
        f = data[m]["test"]
        assert (f["tile"] == z["tile"]).all() and (f["gt"] == z["gt"]).all(), "building order differs between models"
        diffs_auc, diffs_ap = [], []
        for _ in range(1000):
            idx = np.concatenate([groups[i] for i in rng.integers(0, len(groups), len(groups))])
            y = z["gt"][idx] == 2
            diffs_auc.append(roc_auc(y, f["s"][idx]) - roc_auc(y, z["s"][idx]))
            diffs_ap.append(avg_precision(y, f["s"][idx]) - avg_precision(y, z["s"][idx]))
        out[f"{m}-zero_shot/roc_auc_diff_ci"] = np.percentile(diffs_auc, [2.5, 97.5]).tolist()
        out[f"{m}-zero_shot/ap_diff_ci"] = np.percentile(diffs_ap, [2.5, 97.5]).tolist()
        print(f"   {m} - zero_shot: ROC-AUC {out[f'{m}/roc_auc'] - out['zero_shot/roc_auc']:+.3f} {np.round(out[f'{m}-zero_shot/roc_auc_diff_ci'], 3)}, "
              f"AP {out[f'{m}/avg_precision'] - out['zero_shot/avg_precision']:+.3f} {np.round(out[f'{m}-zero_shot/ap_diff_ci'], 3)}")

    print("\n2./3. operating points on the test half (false alarms, destroyed recall, destroyed precision)")
    zp = data["zero_shot"]["pool"]
    rows = [("zero-shot, majority vote (D2 rule)", vote_point(z))]
    rows.append(("zero-shot, threshold max-F1 on pool", at_threshold(z, threshold_max_f1(zp))))
    for m in MODELS[1:]:
        f = data[m]["test"]; vp = vote_point(f)
        rows.append((f"{m}, majority vote", vp))
        t_pool = threshold_for_fa(zp, vp["false_alarm_rate"])
        rows.append((f"zero-shot, threshold set on pool to {vp['false_alarm_rate']:.1%} FA", at_threshold(z, t_pool)))
        rows.append((f"zero-shot, best case: test threshold at {vp['false_alarm_rate']:.1%} FA", at_threshold(z, threshold_for_fa(z, vp["false_alarm_rate"]))))
    for name, p in rows:
        print(f"   {name:58s} FA {p['false_alarm_rate']:6.1%}   recall {p['recall_destroyed']:.3f}   precision {p['precision_destroyed']:.3f}")
    out["operating_points"] = {n: p for n, p in rows}
    D.mkdir(exist_ok=True)
    json.dump(out, open(D / "summary.json", "w"), indent=1)
    print("\nwrote", D / "summary.json")


if __name__ == "__main__":
    main()
