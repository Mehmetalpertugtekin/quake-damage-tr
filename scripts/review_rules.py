"""What happens to the buildings a review rule sends to manual inspection (D2, test half).

A rule that holds back some buildings must not look better simply because the hard cases left the
scoring. For each rule this script reports, separately: buildings that get an automatic verdict,
buildings deferred to an analyst, and how many reference-destroyed buildings are among the deferred.
Recall is given twice: over the accepted buildings only, and over ALL destroyed buildings (a deferred
destroyed building counts as not found automatically).

Rules: no rule; off-nadir limits (tile level, known before prediction); the confidence threshold
planned in Assignment 2 (building confidence < 0.5 -> review).
Usage: python scripts/review_rules.py   -> results/review_rules.csv
"""
from __future__ import annotations

import csv
from pathlib import Path

import numpy as np

rows = [r for r in csv.DictReader(open("results/d1_siamese_r34/turkey_buildings.csv")) if r["split"] == "test"]
angle = {r["tile"]: float(r["off_nadir"]) for r in csv.DictReader(open("data/kaggle/quake-damage-tr-turkey/tiles.csv"))}
gt = np.array([int(r["gt"]) for r in rows]); pr = np.array([int(r["pred"]) for r in rows])
conf = np.array([float(r["conf"]) for r in rows]); on = np.array([angle[r["tile"]] for r in rows])

rules = [("no rule", np.ones(len(rows), bool)),
         ("off-nadir <= 28.3 deg", on <= 28.3),
         ("off-nadir <= 34.1 deg", on <= 34.1),
         ("confidence >= 0.5", conf >= 0.5),
         ("off-nadir <= 34.1 deg and confidence >= 0.5", (on <= 34.1) & (conf >= 0.5))]
out = []
for name, acc in rules:
    d = ~acc
    a_int, a_des = acc & (gt == 0), acc & (gt == 2)
    out.append(dict(rule=name, buildings=len(rows), automatic=int(acc.sum()), deferred=int(d.sum()),
                    deferred_share=round(d.mean(), 4),
                    destroyed_total=int((gt == 2).sum()), destroyed_deferred=int((d & (gt == 2)).sum()),
                    intact_deferred=int((d & (gt == 0)).sum()),
                    fa_rate_automatic=round(float((pr[a_int] == 2).mean()) if a_int.any() else float("nan"), 4),
                    recall_automatic=round(float((pr[a_des] == 2).mean()) if a_des.any() else float("nan"), 4),
                    recall_all_destroyed=round(float((acc & (gt == 2) & (pr == 2)).sum() / (gt == 2).sum()), 4),
                    precision_automatic=round(float(((pr == 2) & acc & (gt == 2)).sum() / max(((pr == 2) & acc).sum(), 1)), 4)))
with open("results/review_rules.csv", "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=list(out[0])); w.writeheader(); w.writerows(out)
for r in out:
    print(f"{r['rule']:44s} auto {r['automatic']:6d} deferred {r['deferred']:6d} ({r['deferred_share']:.0%}), destroyed deferred "
          f"{r['destroyed_deferred']:3d}/{r['destroyed_total']} | FA {r['fa_rate_automatic']:.1%} R_auto {r['recall_automatic']:.3f} "
          f"R_all {r['recall_all_destroyed']:.3f} P {r['precision_automatic']:.3f}")
