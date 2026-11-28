"""Second alignment run (notebook 05 with ours, ours_resampled, own_only): paired bootstrap over tiles.

* ours vs ours_resampled  - effect of the extra bilinear smoothing alone (same run, same pixels)
* scene_median (run 1) vs ours_resampled (run 2) - both smoothed once more, so the alignment is compared
  at equal smoothing (the two runs mask slightly different border pixels; per-tile rates are compared)
* ours vs own_only on the tiles where they differ (unreliable own estimate replaced by neighbours)
Usage: python scripts/alignment_stats2.py  -> results/alignment_ablation_ours_ours_resampled_own_only/bootstrap.json
"""
from __future__ import annotations

import csv
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

R1, R2 = Path("results/alignment_ablation"), Path("results/alignment_ablation_ours_ours_resampled_own_only")
src = {r["tile"]: r["align_source"] for r in csv.DictReader(open("data/kaggle/quake-damage-tr-turkey/tiles.csv"))}


def load(path):
    d = defaultdict(dict)
    for r in csv.DictReader(open(path / "per_tile.csv")):
        d[r["condition"]][r["tile"]] = np.array([float(r[k]) for k in ("intact", "false_alarms", "destroyed", "destroyed_found")])
    return d


a, b = load(R1), load(R2)
rng = np.random.default_rng(0)


def compare(name, A, B, tiles):
    tiles = sorted(tiles)
    XA, XB = np.array([A[t] for t in tiles]), np.array([B[t] for t in tiles])
    idx = rng.integers(0, len(tiles), size=(5000, len(tiles)))
    def rates(X, I=None):
        s = X.sum(0) if I is None else X[I].sum(1)
        return s[..., 1] / s[..., 0], s[..., 3] / np.maximum(s[..., 2], 1)
    fa_a, rec_a = rates(XA); fa_b, rec_b = rates(XB)
    bfa_a, brec_a = rates(XA, idx); bfa_b, brec_b = rates(XB, idx)
    res = dict(tiles=len(tiles), destroyed=int(XA[:, 2].sum()), fa=[float(fa_a), float(fa_b)], recall=[float(rec_a), float(rec_b)],
               d_fa=float(fa_a - fa_b), d_fa_ci=np.percentile(bfa_a - bfa_b, [2.5, 97.5]).tolist(),
               d_recall=float(rec_a - rec_b), d_recall_ci=np.percentile(brec_a - brec_b, [2.5, 97.5]).tolist())
    star = lambda ci: "*" if ci[0] > 0 or ci[1] < 0 else " "
    print(f"{name:52s} {res['tiles']:3d} tiles: FA {fa_a:.1%} vs {fa_b:.1%}  dFA {res['d_fa']*100:+.1f} pts "
          f"[{res['d_fa_ci'][0]*100:+.1f}, {res['d_fa_ci'][1]*100:+.1f}]{star(res['d_fa_ci'])} | recall {rec_a:.3f} vs {rec_b:.3f} "
          f"d {res['d_recall']*100:+.1f} [{res['d_recall_ci'][0]*100:+.1f}, {res['d_recall_ci'][1]*100:+.1f}]{star(res['d_recall_ci'])}")
    return res


T = set(b["ours"])
nb = {t for t in T if src.get(t) != "own"}
out = {
    "ours - ours_resampled (smoothing only)": compare("ours - ours_resampled (smoothing only)", b["ours"], b["ours_resampled"], T),
    "scene_median - ours_resampled (equal smoothing)": compare("scene_median (run 1) - ours_resampled (run 2)", a["scene_median"], b["ours_resampled"], T & set(a["scene_median"])),
    "none - ours_resampled (equal smoothing)": compare("none (run 1) - ours_resampled (run 2)", a["none"], b["ours_resampled"], T & set(a["none"])),
    "ours - own_only (all tiles)": compare("ours - own_only (all tiles)", b["ours"], b["own_only"], T),
    "ours - own_only (neighbour-filled tiles)": compare("ours - own_only (tiles filled from neighbours)", b["ours"], b["own_only"], nb),
}
json.dump(out, open(R2 / "bootstrap.json", "w"), indent=1)
print("* = 95% interval excludes 0")
