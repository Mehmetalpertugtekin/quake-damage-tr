"""Analyse building-level errors of a Turkiye evaluation (notebook 03 output).

Usage:
    python scripts/analyze_turkey_errors.py --run results/d1_siamese_r34

Needs <run>/turkey_buildings.csv (from Drive), the packaged tiles.csv and the local aligned images.
Computes a per-tile snow fraction (bright, colourless pixels in the post image minus those in the pre
image, at 256x256), writes <run>/turkey_tile_snow.csv and prints, for the test split:
false-alarm rate (intact called destroyed) by building area, by snow x off-nadir, confidence
thresholds, tile concentration and per post-event scene.
"""

from __future__ import annotations

import argparse
import collections
import csv
from pathlib import Path

import numpy as np
import rasterio
from rasterio.enums import Resampling


def white_fraction(path: Path) -> float:
    with rasterio.open(path) as s:
        x = s.read([1, 2, 3], out_shape=(3, 256, 256), resampling=Resampling.average).astype(np.int16)
    mn, mx = x.min(0), x.max(0)
    return float(((mn > 190) & (mx - mn < 30)).mean())


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", default="results/d1_siamese_r34")
    ap.add_argument("--tiles-csv", default="data/kaggle/quake-damage-tr-turkey/tiles.csv")
    ap.add_argument("--pre-dir", default="data/raw/bright/pre-event")
    ap.add_argument("--post-dir", default="data/processed/turkey_optical/post-event-optical")
    ap.add_argument("--split", default="test")
    args = ap.parse_args()
    run = Path(args.run)

    rows = [r for r in csv.DictReader(open(run / "turkey_buildings.csv")) if r["split"] == args.split]
    info = {r["tile"]: r for r in csv.DictReader(open(args.tiles_csv))}
    snow_path = run / "turkey_tile_snow.csv"
    if snow_path.exists():
        snow = {r["tile"]: float(r["snow_fraction"]) for r in csv.DictReader(open(snow_path))}
    else:
        snow = {}
    for t in sorted({r["tile"] for r in rows} - set(snow)):
        snow[t] = max(0.0, white_fraction(Path(args.post_dir) / f"{t}_post_disaster.tif")
                      - white_fraction(Path(args.pre_dir) / f"{t}_pre_disaster.tif"))
    with open(snow_path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["tile", "snow_fraction"])
        w.writerows(sorted(snow.items()))

    gt = np.array([int(r["gt"]) for r in rows])
    pr = np.array([int(r["pred"]) for r in rows])
    cf = np.array([float(r["conf"]) for r in rows])
    m2 = np.array([int(r["area_px"]) for r in rows]) * 0.35 ** 2
    sn = np.array([snow[r["tile"]] for r in rows])
    on = np.array([float(info[r["tile"]]["off_nadir"]) for r in rows])
    intact, fp = gt == 0, (gt == 0) & (pr == 2)
    print(f"{args.split}: {len(rows)} buildings, reference intact/damaged/destroyed = {np.bincount(gt, minlength=3)}")
    print(f"false alarms (intact -> destroyed): {fp.sum()} = {fp.sum() / intact.sum():.1%} of intact")

    print("\nby building area (m2): false-alarm rate | destroyed recall")
    for lo, hi in [(0, 50), (50, 100), (100, 200), (200, 400), (400, np.inf)]:
        s = (m2 >= lo) & (m2 < hi)
        d = s & (gt == 2)
        rec = np.mean(pr[d] == 2) if d.any() else float("nan")
        print(f"  {lo:>4.0f}-{hi:<5.0f} FP {fp[s & intact].mean():6.1%}  recall {rec:.2f} (n destroyed {d.sum()})")

    sb = np.where(sn < 0.05, "snow<5%", np.where(sn < 0.25, "snow5-25%", "snow>25%"))
    ob = np.where(on < 25, "<25", np.where(on <= 35, "25-35", ">35"))
    print("\nfalse-alarm rate, rows = snow, cols = off-nadir [n intact]")
    for s in ["snow<5%", "snow5-25%", "snow>25%"]:
        cells = []
        for o in ["<25", "25-35", ">35"]:
            i = intact & (sb == s) & (ob == o)
            cells.append(f"{fp[i].mean():6.1%} [{i.sum():5d}]" if i.any() else f"{'-':>6s} [    0]")
        print(f"  {s:10s} " + "   ".join(cells))

    print("\nconfidence threshold for 'destroyed' (below -> damaged): precision / recall")
    for t in [0, 0.5, 0.6, 0.7, 0.8]:
        call = (pr == 2) & (cf >= t)
        tp = (call & (gt == 2)).sum()
        print(f"  t={t:.1f}: calls {call.sum():6d}  precision {tp / max(call.sum(), 1):.3f}  recall {tp / max((gt == 2).sum(), 1):.3f}")

    per_tile = collections.defaultdict(lambda: [0, 0])
    for k, r in enumerate(rows):
        if intact[k]:
            per_tile[r["tile"]][0] += 1
            per_tile[r["tile"]][1] += fp[k]
    a = np.array([(snow[t], float(info[t]["off_nadir"]), v[1] / v[0]) for t, v in per_tile.items() if v[0] >= 30])
    print(f"\ntile level (>=30 intact, n={len(a)}): corr(off-nadir, FP)={np.corrcoef(a[:, 1], a[:, 2])[0, 1]:.2f} "
          f"corr(snow, FP)={np.corrcoef(a[:, 0], a[:, 2])[0, 1]:.2f} corr(snow, off-nadir)={np.corrcoef(a[:, 0], a[:, 1])[0, 1]:.2f}")

    sc = collections.defaultdict(lambda: [0, 0, []])
    for k, r in enumerate(rows):
        key = (info[r["tile"]]["post_date"], info[r["tile"]]["off_nadir"])
        sc[key][0] += intact[k]
        sc[key][1] += fp[k]
        sc[key][2].append(sn[k])
    print("\nper post-event scene: date, off-nadir, intact, false-alarm rate, mean snow")
    for (d, o), v in sorted(sc.items(), key=lambda kv: -kv[1][0])[:12]:
        print(f"  {d} {o:>5s} deg  {v[0]:6d}  {v[1] / max(v[0], 1):6.1%}  {np.mean(v[2]):.2f}")


if __name__ == "__main__":
    main()
