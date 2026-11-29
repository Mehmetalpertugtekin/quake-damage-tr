"""Leave-one-out check of the shift correction, without manual control points.

Every tile whose own NCC estimate is reliable (sharp peak) has a measured shift. Hide that tile and
predict its shift from the other tiles only, the way an unreliable tile is handled:

    none            0
    scene median    median of the reliable tiles of the same scene (the tile itself excluded)
    neighbours      our rule: median of >= 2 reliable tiles of the same scene within 600 m, else 1,200 m
                    (the tile itself excluded); tiles with too few neighbours are counted separately

The distance between the prediction and the hidden measured shift is the error each method would make
on a tile whose own estimate cannot be trusted. This tests the neighbour-consensus step where the
answer is known; it does not test the own estimates themselves.
Usage: python scripts/consensus_check.py   -> results/consensus_check.json
"""
from __future__ import annotations

import csv
import json
from collections import defaultdict

import numpy as np

rows = list(csv.DictReader(open("data/processed/turkey_optical/shift_estimates.csv")))
log = {r["tile"]: r for r in csv.DictReader(open("data/processed/turkey_optical/alignment_log.csv"))}
rel = [r for r in rows if r["tile"] in log and log[r["tile"]]["reliable"] == "True"]
by_scene = defaultdict(list)
for r in rel:
    by_scene[r["catalog_id"]].append(r)

err, too_few, by_radius = defaultdict(list), 0, defaultdict(list)
for r in rel:
    me = np.array([float(r["dy"]), float(r["dx"])])
    others = [o for o in by_scene[r["catalog_id"]] if o["tile"] != r["tile"]]
    pred = {"none": np.zeros(2)}
    if others:
        pred["scene median"] = np.median([[float(o["dy"]), float(o["dx"])] for o in others], 0)
    x, y = float(r["x"]), float(r["y"])
    for radius in (600.0, 1200.0):
        near = [o for o in others if np.hypot(float(o["x"]) - x, float(o["y"]) - y) <= radius]
        if len(near) >= 2:
            pred["neighbours"] = np.median([[float(o["dy"]), float(o["dx"])] for o in near], 0)
            by_radius["within 600 m" if radius == 600.0 else "only within 1,200 m"].append(float(np.hypot(*(pred["neighbours"] - me))))
            break
    if "neighbours" not in pred:
        too_few += 1
        continue
    for m, p in pred.items():
        err[m].append(float(np.hypot(*(p - me))))

out = dict(reliable_tiles=len(rel), evaluated=len(err["none"]), too_few_neighbours=too_few)
print(f"{len(rel)} reliable tiles; {len(err['none'])} with >= 2 reliable neighbours within 1,200 m "
      f"({too_few} without). Error predicting a hidden tile's shift (px; 1 px = 0.30-0.35 m):")
for m in ("none", "scene median", "neighbours"):
    e = np.array(err[m])
    s = dict(median=float(np.median(e)), mean=float(e.mean()), p90=float(np.percentile(e, 90)),
             within_4px=float((e <= 4).mean()), within_8px=float((e <= 8).mean()))
    out[m] = s
    print(f"  {m:13s} median {s['median']:5.1f}  mean {s['mean']:5.1f}  90th pct {s['p90']:5.1f}  "
          f"<=4 px {s['within_4px']:4.0%}  <=8 px {s['within_8px']:4.0%}")
d = np.array(err["scene median"]) - np.array(err["neighbours"])
rng = np.random.default_rng(0)
boot = [rng.choice(d, len(d)).mean() for _ in range(5000)]
out["scene_minus_neighbours_mean"] = dict(mean=float(d.mean()), ci95=[float(np.percentile(boot, 2.5)), float(np.percentile(boot, 97.5))])
print(f"  scene median error - neighbours error: mean {d.mean():+.2f} px, 95% CI [{np.percentile(boot, 2.5):+.2f}, {np.percentile(boot, 97.5):+.2f}]")
for k, v in by_radius.items():
    v = np.array(v)
    out[f"neighbours, {k}"] = dict(n=len(v), median=float(np.median(v)), mean=float(v.mean()), over_8px=float((v > 8).mean()))
    print(f"  neighbours, {k:20s} n={len(v):4d}  median {np.median(v):4.1f}  mean {v.mean():4.1f}  > 8 px {np.mean(v > 8):4.0%}")
json.dump(out, open("results/consensus_check.json", "w"), indent=1)
