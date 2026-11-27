"""Image conditions behind the Türkiye false alarms, analysed per Maxar scene.

The 1,105 evaluated tiles come from only 10 post-event scenes, and each scene has a single off-nadir
angle, date and snow situation. The off-nadir effect seen in D2 is therefore a comparison between
10 scenes, so it is reported per scene (with tile and building counts) instead of per building.

Outputs (results/scene_conditions/):
* tile_quality.csv  off-nadir and snow fraction per tile (snow = bright colourless share in post minus pre)
* scenes.csv        per scene and split: angle, date, tiles, mean snow, intact buildings, false-alarm
                    rate (intact -> destroyed), destroyed recall, for the given run
* gate_curve.csv    POST-HOC operating curve on the test half: keep only tiles with off-nadir <= T and
                    snow <= S, report coverage and false-alarm rate. The pool half has almost no tiles
                    below 30 deg, so a threshold cannot be tuned on it; the curve shows a trade-off,
                    it is not a validated component.

Usage:  python scripts/scene_conditions.py --run results/d1_siamese_r34   (repeat if it says 'run again')
"""
from __future__ import annotations

import argparse
import collections
import csv
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
from analyze_turkey_errors import white_fraction  # noqa: E402

DATA = Path("data/kaggle/quake-damage-tr-turkey")
OUT = Path("results/scene_conditions")
QUALITY = OUT / "tile_quality.csv"


def tile_quality(tiles: set[str], budget_s: float = 150) -> dict[str, float]:
    """Snow fraction per tile, cached in QUALITY; resumable within a time budget."""
    OUT.mkdir(parents=True, exist_ok=True)
    info = {r["tile"]: r for r in csv.DictReader(open(DATA / "tiles.csv"))}
    q = {r["tile"]: r for r in csv.DictReader(open(QUALITY))} if QUALITY.exists() else {}
    todo, t0 = sorted(tiles - set(q)), time.time()
    with open(QUALITY, "a", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["tile", "off_nadir", "snow_fraction"])
        if not q:
            w.writeheader()
        for i, t in enumerate(todo):
            if time.time() - t0 > budget_s:
                raise SystemExit(f"tile quality: {len(todo) - i} tiles left - run again")
            snow = max(0.0, white_fraction(DATA / "post" / f"{t}_post_disaster.tif")
                       - white_fraction(DATA / "pre" / f"{t}_pre_disaster.tif"))
            q[t] = dict(tile=t, off_nadir=float(info[t]["off_nadir"]), snow_fraction=round(snow, 5))
            w.writerow(q[t]); f.flush()
    return {t: float(r["snow_fraction"]) for t, r in q.items()}


def rate(num: np.ndarray) -> float:
    return float(num.mean()) if num.size else float("nan")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", default="results/d1_siamese_r34")
    a = ap.parse_args()
    rows = list(csv.DictReader(open(Path(a.run) / "turkey_buildings.csv")))
    info = {r["tile"]: r for r in csv.DictReader(open(DATA / "tiles.csv"))}
    snow = tile_quality({r["tile"] for r in rows})
    gt = np.array([int(r["gt"]) for r in rows]); pr = np.array([int(r["pred"]) for r in rows])
    split = np.array([r["split"] for r in rows]); tile = np.array([r["tile"] for r in rows])
    scene = np.array([info[t]["catalog_id"] for t in tile])
    on = np.array([float(info[t]["off_nadir"]) for t in tile]); sn = np.array([snow[t] for t in tile])

    tiles_of = collections.defaultdict(set)
    for t, s, c in zip(tile, split, scene):
        tiles_of[(c, s)].add(t)
    out = []
    for (c, s), ts in sorted(tiles_of.items(), key=lambda x: (float(info[next(iter(x[1]))]["off_nadir"]), x[0][1])):
        m = (scene == c) & (split == s); t0 = next(iter(ts))
        out.append(dict(scene=c, split=s, post_date=info[t0]["post_date"], off_nadir=round(float(np.median(on[m])), 1),
                        tiles=len(ts), mean_snow=round(float(np.mean([snow[t] for t in ts])), 3),
                        intact=int((m & (gt == 0)).sum()), destroyed=int((m & (gt == 2)).sum()),
                        false_alarm_rate=round(rate(pr[m & (gt == 0)] == 2), 4),
                        recall_destroyed=round(rate(pr[m & (gt == 2)] == 2), 4)))
    with open(OUT / "scenes.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(out[0])); w.writeheader(); w.writerows(out)
    print(f"{'scene':17s} {'split':5s} {'date':10s} {'angle':>5s} {'tiles':>5s} {'snow':>5s} {'intact':>6s} {'FA':>6s} {'dest':>5s} {'R_dest':>6s}")
    for r in out:
        print(f"{r['scene']:17s} {r['split']:5s} {r['post_date']:10s} {r['off_nadir']:5.1f} {r['tiles']:5d} {r['mean_snow']:5.2f} "
              f"{r['intact']:6d} {r['false_alarm_rate']:6.1%} {r['destroyed']:5d} {r['recall_destroyed']:6.2f}")

    # scene-level rank correlation between angle and false alarms (scenes with >= 200 intact buildings)
    sc = [r for r in out if r["intact"] >= 200]
    for s in ("pool", "test", "all"):
        rs = sc if s == "all" else [r for r in sc if r["split"] == s]
        x = np.argsort(np.argsort([r["off_nadir"] for r in rs])); y = np.argsort(np.argsort([r["false_alarm_rate"] for r in rs]))
        print(f"Spearman(angle, FA) over {len(rs)} scene/split groups [{s}]: {np.corrcoef(x, y)[0, 1]:.2f}")

    curve, te = [], split == "test"
    for S in (0.05, 1.0):
        for T in sorted(set(np.round(on[te], 1))) + [90.0]:
            k = te & (on <= T) & (sn <= S)
            curve.append(dict(T=T, S=S, coverage=round(float(k.sum() / te.sum()), 4), buildings=int(k.sum()),
                              false_alarm_rate=round(rate(pr[k & (gt == 0)] == 2), 4),
                              recall_destroyed=round(rate(pr[k & (gt == 2)] == 2), 4), destroyed=int((k & (gt == 2)).sum())))
    with open(OUT / "gate_curve.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(curve[0])); w.writeheader(); w.writerows(curve)
    print("wrote", OUT / "scenes.csv", "and", OUT / "gate_curve.csv")


if __name__ == "__main__":
    main()
