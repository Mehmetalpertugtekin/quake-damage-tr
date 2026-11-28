"""Uncertainty of the alignment ablation (notebook 05), from its per-tile counts.

Paired bootstrap over test tiles (the same resampled tiles for every condition): 95% intervals for the
false-alarm rate (intact -> destroyed) and destroyed recall of each condition, and for the differences
between conditions. Tiles are the resampling unit because buildings within a tile are not independent.
Also splits the comparison ours vs scene_median by how far the per-tile shift is from the scene shift.

Usage: python scripts/alignment_stats.py   (reads results/alignment_ablation/per_tile.csv)
"""
from __future__ import annotations

import csv
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

D = Path("results/alignment_ablation")
B, SEED = 5000, 0


def main() -> None:
    rows = list(csv.DictReader(open(D / "per_tile.csv")))
    conds = list(dict.fromkeys(r["condition"] for r in rows))
    tiles = sorted({r["tile"] for r in rows})
    ti = {t: i for i, t in enumerate(tiles)}
    keys = ("intact", "false_alarms", "destroyed", "destroyed_found")
    X = {c: np.zeros((len(tiles), 4)) for c in conds}
    gap = np.zeros(len(tiles))                  # distance between our per-tile shift and the scene shift
    for r in rows:
        X[r["condition"]][ti[r["tile"]]] = [float(r[k]) for k in keys]
        if r["condition"] == "scene_median":
            gap[ti[r["tile"]]] = float(r["shift_px"])

    rng = np.random.default_rng(SEED)
    idx = rng.integers(0, len(tiles), size=(B, len(tiles)))

    def stats(sel=None):
        out = {}
        n = len(tiles) if sel is None else int(sel.sum())
        I = idx if sel is None else rng.integers(0, n, size=(B, n))    # same resample for every condition
        for c in conds:
            M = X[c] if sel is None else X[c][sel]
            s = M[I].sum(1)                                            # (B, 4)
            fa, rec = s[:, 1] / s[:, 0], s[:, 3] / np.maximum(s[:, 2], 1)
            tot = M.sum(0)
            out[c] = dict(fa=tot[1] / tot[0], fa_ci=np.percentile(fa, [2.5, 97.5]).tolist(),
                          recall=tot[3] / max(tot[2], 1), recall_ci=np.percentile(rec, [2.5, 97.5]).tolist(),
                          tiles=int(len(M)), intact=int(tot[0]), destroyed=int(tot[2]), _fa=fa, _rec=rec)
        return out

    def diffs(st, pairs):
        out = {}
        for a, b in pairs:
            dfa, drec = st[a]["_fa"] - st[b]["_fa"], st[a]["_rec"] - st[b]["_rec"]
            out[f"{a} - {b}"] = dict(fa=st[a]["fa"] - st[b]["fa"], fa_ci=np.percentile(dfa, [2.5, 97.5]).tolist(),
                                     recall=st[a]["recall"] - st[b]["recall"],
                                     recall_ci=np.percentile(drec, [2.5, 97.5]).tolist())
        return out

    pairs = [("ours", "none"), ("scene_median", "none"), ("ours", "scene_median"), ("ours+16px", "ours")]
    report = {}
    for name, sel in (("all tiles", None), ("local shift >= 8 px from scene shift", gap >= 8),
                      ("local shift < 8 px from scene shift", gap < 8)):
        st = stats(sel)
        report[name] = dict(conditions={c: {k: v for k, v in s.items() if not k.startswith("_")} for c, s in st.items()},
                            differences=diffs(st, pairs[:3] if sel is not None else pairs))
        print(f"\n== {name}: {st['ours']['tiles']} tiles, {st['ours']['intact']} intact, {st['ours']['destroyed']} destroyed")
        for c in ("none", "scene_median", "ours") + (tuple(c for c in conds if "+" in c) if sel is None else ()):
            s = st[c]
            print(f"  {c:13s} FA {s['fa']:.1%} [{s['fa_ci'][0]:.1%}, {s['fa_ci'][1]:.1%}]   "
                  f"recall {s['recall']:.3f} [{s['recall_ci'][0]:.3f}, {s['recall_ci'][1]:.3f}]")
        for k, d in report[name]["differences"].items():
            sig = lambda ci: "*" if ci[0] > 0 or ci[1] < 0 else " "
            print(f"  {k:22s} dFA {d['fa']*100:+5.1f} pts [{d['fa_ci'][0]*100:+.1f}, {d['fa_ci'][1]*100:+.1f}]{sig(d['fa_ci'])}  "
                  f"drecall {d['recall']*100:+5.1f} pts [{d['recall_ci'][0]*100:+.1f}, {d['recall_ci'][1]*100:+.1f}]{sig(d['recall_ci'])}")
    json.dump(report, open(D / "bootstrap.json", "w"), indent=1, default=float)
    print("\n* = 95% interval excludes 0 | wrote", D / "bootstrap.json")


if __name__ == "__main__":
    main()
