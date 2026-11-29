"""Analysis of experiment D3 (local fine-tuning, notebook 04) from results/d3_finetune.

* summary.csv: mean and std over the 3 random draws for every (k, strategy), with the zero-shot row
* per_scene.csv: false-alarm rate and destroyed recall per Maxar scene (test half), zero-shot vs the
  fine-tuned models (mean over draws), to see whether fine-tuning removes the angle effect
* paired bootstrap over test tiles: k=200 full (each draw) vs zero-shot, for false alarms, destroyed
  recall and precision
Usage: python scripts/d3_analysis.py
"""
from __future__ import annotations

import csv
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

D = Path("results/d3_finetune")
rows = list(csv.DictReader(open(D / "results.csv")))
info = {r["tile"]: r for r in csv.DictReader(open("data/kaggle/quake-damage-tr-turkey/tiles.csv"))}
cols = ["px_xview2", "bld_f1_dmg", "bld_recall_destroyed", "bld_precision_destroyed", "false_alarm_rate",
        "fa_rate_<25", "fa_rate_25-35", "fa_rate_>35", "recall_destroyed_<25", "recall_destroyed_25-35", "recall_destroyed_>35"]
groups = defaultdict(list)
for r in rows:
    groups[(int(r["k"]), r["mode"])].append(r)
summary = []
for (k, mode), rs in sorted(groups.items()):
    row = dict(k=k, mode=mode, draws=len(rs))
    for c in cols:
        v = np.array([float(r[c]) for r in rs if r.get(c, "") != ""])
        row[c + "_mean"], row[c + "_std"] = round(float(v.mean()), 4), round(float(v.std()), 4)
    summary.append(row)
with open(D / "summary.csv", "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=list(summary[0])); w.writeheader(); w.writerows(summary)
print(f"{'k':>4} {'mode':10s} {'xView2':>13s} {'dmg F1':>13s} {'R_dest':>13s} {'P_dest':>13s} {'FA':>13s} {'FA >35':>13s}")
for s in summary:
    f = lambda c: f"{s[c + '_mean']:.3f}±{s[c + '_std']:.3f}"
    print(f"{s['k']:>4} {s['mode']:10s} {f('px_xview2'):>13s} {f('bld_f1_dmg'):>13s} {f('bld_recall_destroyed'):>13s} "
          f"{f('bld_precision_destroyed'):>13s} {f('false_alarm_rate'):>13s} {f('fa_rate_>35'):>13s}")


def load_buildings(path):
    out = []
    for r in csv.DictReader(open(path)):
        out.append((r["tile"], int(r["gt"]), int(r["pred"])))
    return out


zs = [(r["tile"], int(r["gt"]), int(r["pred"])) for r in csv.DictReader(open("results/d1_siamese_r34/turkey_buildings.csv"))
      if r["split"] == "test"]
runs = {"zero-shot": [zs]}
for k in (10, 50, 200):
    for mode in ("frozen", "full"):
        runs[f"k{k} {mode}"] = [load_buildings(D / f"buildings_k{k}_{mode}_s{s}.csv") for s in (0, 1, 2)]
assert all(len(b) == len(zs) for v in runs.values() for b in v), "building lists differ in length"

# per scene
scene_rows = []
scenes = sorted({info[t]["catalog_id"] for t, _, _ in zs}, key=lambda c: float(next(r["off_nadir"] for r in info.values() if r["catalog_id"] == c)))
for c in scenes:
    angle = float(np.median([float(r["off_nadir"]) for r in info.values() if r["catalog_id"] == c]))
    row = dict(scene=c, off_nadir=round(angle, 1))
    for name, bl in runs.items():
        fas, recs = [], []
        for b in bl:
            sel = [(g, p) for t, g, p in b if info[t]["catalog_id"] == c]
            intact = [p for g, p in sel if g == 0]; dest = [p for g, p in sel if g == 2]
            fas.append(np.mean([p == 2 for p in intact]) if intact else np.nan)
            recs.append(np.mean([p == 2 for p in dest]) if dest else np.nan)
        row[f"{name} FA"] = round(float(np.nanmean(fas)), 4) if not np.all(np.isnan(fas)) else ""
        row[f"{name} R"] = round(float(np.nanmean(recs)), 4) if not np.all(np.isnan(recs)) else ""
    row["intact"] = sum(g == 0 for t, g, _ in zs if info[t]["catalog_id"] == c)
    row["destroyed"] = sum(g == 2 for t, g, _ in zs if info[t]["catalog_id"] == c)
    scene_rows.append(row)
with open(D / "per_scene.csv", "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=list(scene_rows[0])); w.writeheader(); w.writerows(scene_rows)
print("\nper scene (test half): false-alarm rate, zero-shot -> k200 frozen / k200 full (mean of 3 draws)")
for r in scene_rows:
    print(f"  {r['scene']} {r['off_nadir']:5.1f} deg  intact {r['intact']:6d}  FA {r['zero-shot FA']:.3f} -> {r['k200 frozen FA']:.3f} / {r['k200 full FA']:.3f}"
          f"   destroyed {r['destroyed']:3d}  R " + (f"{r['zero-shot R']:.2f} -> {r['k200 frozen R']:.2f} / {r['k200 full R']:.2f}" if r['destroyed'] else "-"))

# paired bootstrap over tiles
tiles = sorted({t for t, _, _ in zs}); ti = {t: i for i, t in enumerate(tiles)}
def counts(b):
    X = np.zeros((len(tiles), 5))           # intact, intact->destroyed, destroyed, destroyed found, predicted destroyed
    for t, g, p in b:
        i = ti[t]; X[i, 0] += g == 0; X[i, 1] += (g == 0) & (p == 2); X[i, 2] += g == 2; X[i, 3] += (g == 2) & (p == 2); X[i, 4] += p == 2
    return X
rng = np.random.default_rng(0); idx = rng.integers(0, len(tiles), size=(5000, len(tiles)))
def rates(S):
    return S[..., 1] / S[..., 0], S[..., 3] / S[..., 2], S[..., 3] / np.maximum(S[..., 4], 1)
X0 = counts(zs); boot = {}
for name in ("k200 frozen", "k200 full", "k50 full"):
    for s, b in enumerate(runs[name]):
        X1 = counts(b)
        a = rates(X1[idx].sum(1)); z = rates(X0[idx].sum(1)); pa = rates(X1.sum(0)); pz = rates(X0.sum(0))
        res = {m: dict(diff=float(pa[j] - pz[j]), ci=np.percentile(a[j] - z[j], [2.5, 97.5]).tolist())
               for j, m in enumerate(("false_alarm_rate", "recall_destroyed", "precision_destroyed"))}
        boot[f"{name} draw {s} - zero-shot"] = res
print("\npaired bootstrap over 580 test tiles (fine-tuned minus zero-shot, 95% CI)")
for k, v in boot.items():
    print(f"  {k:28s} " + "  ".join(f"{m.split('_')[0][:4]} {d['diff']*100:+6.1f} [{d['ci'][0]*100:+.1f}, {d['ci'][1]*100:+.1f}]" for m, d in v.items()))
json.dump(boot, open(D / "bootstrap.json", "w"), indent=1)
