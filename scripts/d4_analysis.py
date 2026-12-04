"""Analysis of experiment D4 (xBD *minor damage* trained as *intact*, the BRIGHT convention) on the
Türkiye test half, against D1 (minor -> damaged) zero-shot. Both come from notebook 03 and list the
same reference buildings in the same order.

* building metrics for both, overall and by post-event image angle
* paired bootstrap over test tiles (1,000 resamples) for the D4 - D1 differences
* is D4 just a stricter model? D1's destroyed probability (notebook 06) thresholded on the test half
  to D4's false-alarm rate, then destroyed recall and precision compared at that point
Usage: python scripts/d4_analysis.py      -> results/d4_minor_intact/comparison.json
"""
from __future__ import annotations

import csv
import json
from pathlib import Path

import numpy as np

R = Path("results")
OUT = R / "d4_minor_intact"
BANDS = ["<25", "25-35", ">35"]


def load(path):
    rows = [r for r in csv.DictReader(open(path)) if r["split"] == "test"]
    return dict(tile=np.array([r["tile"] for r in rows]), gt=np.array([int(r["gt"]) for r in rows]),
                pred=np.array([int(r["pred"]) for r in rows]), band=np.array([r["off_nadir"] for r in rows]))


def metrics(gt, pred):
    intact, dest, called = gt == 0, gt == 2, pred == 2
    cm = np.zeros((3, 3), int); np.add.at(cm, (gt, pred), 1)
    f1 = []
    for c in (0, 1, 2):                                # damage F1 as in xView2: harmonic mean over the classes
        tp = cm[c, c]; p = tp / max(cm[:, c].sum(), 1); r = tp / max(cm[c].sum(), 1)
        f1.append(2 * p * r / (p + r) if p + r else 0.0)
    return dict(false_alarm_rate=float(called[intact].mean()) if intact.any() else float("nan"),
                recall_destroyed=float(called[dest].mean()) if dest.any() else float("nan"),
                precision_destroyed=float((called & dest).sum() / max(called.sum(), 1)),
                damage_f1=float(len(f1) / sum(1 / x for x in f1)) if all(f1) else 0.0,
                n=int(len(gt)), intact=int(intact.sum()), destroyed=int(dest.sum()))


def main():
    d1 = load(R / "d1_siamese_r34" / "turkey_buildings.csv")
    d4 = load(OUT / "turkey_buildings.csv")
    assert (d1["tile"] == d4["tile"]).all() and (d1["gt"] == d4["gt"]).all(), "building order differs"
    out = {"overall": {"D1": metrics(d1["gt"], d1["pred"]), "D4": metrics(d4["gt"], d4["pred"])}, "by_angle": {}}
    for b in BANDS:
        m = d1["band"] == b
        out["by_angle"][b] = {"D1": metrics(d1["gt"][m], d1["pred"][m]), "D4": metrics(d4["gt"][m], d4["pred"][m])}

    # paired bootstrap over test tiles
    tiles = sorted(set(d1["tile"])); groups = [np.flatnonzero(d1["tile"] == t) for t in tiles]
    rng = np.random.default_rng(0); keys = ["false_alarm_rate", "recall_destroyed", "precision_destroyed", "damage_f1"]
    diffs = {k: [] for k in keys}
    for _ in range(1000):
        idx = np.concatenate([groups[i] for i in rng.integers(0, len(groups), len(groups))])
        a, b = metrics(d1["gt"][idx], d1["pred"][idx]), metrics(d4["gt"][idx], d4["pred"][idx])
        for k in keys:
            diffs[k].append(b[k] - a[k])
    out["d4_minus_d1"] = {k: dict(diff=out["overall"]["D4"][k] - out["overall"]["D1"][k],
                                  ci=np.percentile(diffs[k], [2.5, 97.5]).tolist()) for k in keys}

    # D1 made stricter to D4's false-alarm rate (best case: threshold chosen on the test half)
    cal = R / "calibration" / "buildings_zero_shot.csv"
    if cal.exists():
        rows = [r for r in csv.DictReader(open(cal)) if r["split"] == "test"]
        gt = np.array([int(r["gt"]) for r in rows]); s = np.array([float(r["p_destroyed"]) for r in rows])
        fa = out["overall"]["D4"]["false_alarm_rate"]
        si = np.sort(s[gt == 0])[::-1]; t = si[int(np.floor(fa * len(si)))] + 1e-9
        called = s >= t
        out["d1_threshold_at_d4_fa"] = dict(false_alarm_rate=float(called[gt == 0].mean()),
                                            recall_destroyed=float(called[gt == 2].mean()),
                                            precision_destroyed=float((called & (gt == 2)).sum() / max(called.sum(), 1)))

    json.dump(out, open(OUT / "comparison.json", "w"), indent=1)
    pr = lambda m: f"FA {m['false_alarm_rate']:6.1%}  recall {m['recall_destroyed']:.3f}  precision {m['precision_destroyed']:.3f}  dmgF1 {m['damage_f1']:.3f}"
    print("test half:", out["overall"]["D1"]["n"], "buildings")
    print("  D1 minor->damaged ", pr(out["overall"]["D1"])); print("  D4 minor->intact  ", pr(out["overall"]["D4"]))
    for k, v in out["d4_minus_d1"].items():
        print(f"  D4-D1 {k:20s} {v['diff']:+.3f}  95% CI [{v['ci'][0]:+.3f}, {v['ci'][1]:+.3f}]")
    for b in BANDS:
        x = out["by_angle"][b]
        print(f"  {b:6s} D1 {pr(x['D1'])}\n         D4 {pr(x['D4'])}")
    if "d1_threshold_at_d4_fa" in out:
        x = out["d1_threshold_at_d4_fa"]
        print(f"  D1 with a stricter threshold at D4's FA: FA {x['false_alarm_rate']:.1%} recall {x['recall_destroyed']:.3f} precision {x['precision_destroyed']:.3f}")
    print("wrote", OUT / "comparison.json")


if __name__ == "__main__":
    main()
