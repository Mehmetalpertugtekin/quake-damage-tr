"""Diagnose why pre/post alignment fails: wrong georeferencing, or a correlation that picks a wrong peak?

Usage:
    python scripts/diagnose_alignment.py --limit 5

1) Footprint check: if many BRIGHT tiles share the same bounds, the tiles' geotransforms are wrong
   (e.g. every crop kept the parent scene's origin) and post images are read from the wrong place.
2) Visual check: for the first N tiles writes <out>/<tile>.png = [pre | post | 50/50 blend].
   In the blend, the same place shows sharp edges; different places show a double, ghosted scene.
3) Prints the shift found by the current method (cross-correlation) next to a phase-only
   correlation with a Hann window, which is more robust to brightness/season differences.
"""

from __future__ import annotations

import argparse
import csv
import importlib.util
from collections import defaultdict
from pathlib import Path

import numpy as np
from PIL import Image
from skimage.registration import phase_cross_correlation

from quakedmg.registration import ncc_shift_search

ALIGN = Path(__file__).with_name("align_post_event.py")


def _load_align():
    spec = importlib.util.spec_from_file_location("align_post_event", ALIGN)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def footprint_report(rows: list[dict]) -> dict:
    """Count distinct tile origins and typical tile size (metres) from inspect_bright's CSV."""
    origins = {(round(float(r["west"]), 6), round(float(r["north"]), 6)) for r in rows}
    widths_deg = [float(r["east"]) - float(r["west"]) for r in rows]
    return {"tiles": len(rows), "distinct_origins": len(origins),
            "median_width_deg": float(np.median(widths_deg)) if widths_deg else 0.0}


def to_rgb(img: np.ndarray) -> np.ndarray:
    img = np.asarray(img)[:3].transpose(1, 2, 0).astype(np.float32)
    lo, hi = np.percentile(img, (2, 98))
    return (np.clip((img - lo) / max(hi - lo, 1e-6), 0, 1) * 255).astype(np.uint8)


def gray(img: np.ndarray) -> np.ndarray:
    return np.asarray(img, dtype=np.float32)[:3].mean(axis=0)


def windowed_phase_shift(pre: np.ndarray, post: np.ndarray) -> tuple[float, float]:
    a, b = gray(pre), gray(post)
    win = np.outer(np.hanning(a.shape[0]), np.hanning(a.shape[1]))
    a = (a - a.mean()) * win
    b = (b - b.mean()) * win
    shift, _, _ = phase_cross_correlation(a, b, upsample_factor=10, normalization="phase")
    return float(shift[0]), float(shift[1])


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--tiles-csv", default="data/interim/bright_turkey_tiles.csv")
    ap.add_argument("--matches", default="data/interim/tile_to_maxar_post.csv")
    ap.add_argument("--bright-root", default="data/raw/bright")
    ap.add_argument("--out", default="data/interim/diagnose")
    ap.add_argument("--limit", type=int, default=5)
    args = ap.parse_args()

    with open(args.tiles_csv) as f:
        rep = footprint_report(list(csv.DictReader(f)))
    print(f"[footprints] {rep['distinct_origins']}/{rep['tiles']} distinct tile origins; "
          f"median tile width {rep['median_width_deg'] * 111_000:.0f} m (expected ~360 m)")

    best = {}
    with open(args.matches) as f:
        for row in csv.DictReader(f):
            if row["rank"] == "0":
                best[row["tile"]] = row
    align = _load_align()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    for tile in sorted(best)[: args.limit]:
        pre_path = Path(args.bright_root) / "pre-event" / f"{tile}_pre_disaster.tif"
        pre, post, _ = align.resample_onto(pre_path, best[tile]["href"])
        a, b = to_rgb(pre), to_rgb(post)
        blend = ((a.astype(np.uint16) + b) // 2).astype(np.uint8)
        panel = np.concatenate([a, b, blend], axis=1)
        Image.fromarray(panel).resize((panel.shape[1] // 2, panel.shape[0] // 2)).save(out / f"{tile}.png")
        cur = ncc_shift_search(pre, post)
        dy, dx = windowed_phase_shift(pre, post)
        print(f"{tile}: post {best[tile]['datetime'][:10]} off-nadir {best[tile]['off_nadir']} | "
              f"current ({cur.shift[0]:.1f}, {cur.shift[1]:.1f}) | windowed phase ({dy:.1f}, {dx:.1f}) px")
    print(f"PNG panels in {out} (left: pre, middle: post, right: blend)")


if __name__ == "__main__":
    main()
