"""Resample a Maxar post-event image onto a BRIGHT tile grid and refine the alignment.

Usage:
    python scripts/align_post_event.py --matches data/interim/tile_to_maxar_post.csv \
        --bright-root data/raw/bright --out-root data/processed/turkey_optical

For each tile the best-ranked candidate is tried first; if it is rejected (no coverage, weak
correlation, shift too large) the next candidate is tried. Output follows BRIGHT's layout with a
post-event *optical* folder, plus a log CSV of every decision.
"""

from __future__ import annotations

import argparse
import csv
from collections import defaultdict
from pathlib import Path

import numpy as np
import rasterio
from rasterio.enums import Resampling
from rasterio.vrt import WarpedVRT

from quakedmg.registration import apply_shift, estimate_shift, valid_fraction


def resample_onto(pre_path: Path, post_href: str) -> tuple[np.ndarray, np.ndarray, dict]:
    """Read only the part of the post image under the pre tile, on the pre tile's pixel grid.

    WarpedVRT warps on the fly, so for a remote Cloud-Optimized GeoTIFF only the internal blocks
    that overlap the ~360 m tile are fetched, not the whole ~5 km scene.
    """
    with rasterio.open(pre_path) as pre:
        profile = pre.profile.copy()
        pre_img = pre.read()
        with rasterio.open(post_href) as post, WarpedVRT(
                post, crs=pre.crs, transform=pre.transform, width=pre.width, height=pre.height,
                resampling=Resampling.bilinear, nodata=0) as vrt:
            post_img = vrt.read(indexes=[1, 2, 3])
    return pre_img, post_img, profile


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--matches", default="data/interim/tile_to_maxar_post.csv")
    ap.add_argument("--bright-root", default="data/raw/bright")
    ap.add_argument("--out-root", default="data/processed/turkey_optical")
    ap.add_argument("--max-shift", type=float, default=3.0)
    ap.add_argument("--min-valid", type=float, default=0.9)
    ap.add_argument("--limit", type=int, default=None, help="process only the first N tiles")
    args = ap.parse_args()

    cands = defaultdict(list)
    with open(args.matches) as f:
        for row in csv.DictReader(f):
            cands[row["tile"]].append(row)
    tiles = sorted(cands)[: args.limit]

    out_post = Path(args.out_root) / "post-event-optical"
    out_post.mkdir(parents=True, exist_ok=True)
    log = []
    for tile in tiles:
        pre_path = Path(args.bright_root) / "pre-event" / f"{tile}_pre_disaster.tif"
        status = "rejected"
        for cand in sorted(cands[tile], key=lambda r: int(r["rank"])):
            try:
                pre_img, post_img, profile = resample_onto(pre_path, cand["href"])
            except Exception as exc:  # network or read failure: try next candidate
                log.append({"tile": tile, "item_id": cand["item_id"], "decision": f"error: {exc}"})
                continue
            vf = valid_fraction(post_img)
            if vf < args.min_valid:
                log.append({"tile": tile, "item_id": cand["item_id"], "decision": f"coverage {vf:.2f}"})
                continue
            reg = estimate_shift(pre_img, post_img, max_shift_px=args.max_shift)
            log.append({"tile": tile, "item_id": cand["item_id"],
                        "decision": reg.reason, "dy": reg.shift[0], "dx": reg.shift[1], "error": reg.error})
            if not reg.accepted:
                continue
            aligned = np.clip(apply_shift(post_img, reg.shift), 0, 255).astype(np.uint8)
            profile.update(count=3, dtype="uint8")
            with rasterio.open(out_post / f"{tile}_post_disaster.tif", "w", **profile) as dst:
                dst.write(aligned)
            status = "accepted"
            break
        print(f"{tile}: {status}")

    with open(Path(args.out_root) / "alignment_log.csv", "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=["tile", "item_id", "decision", "dy", "dx", "error"])
        writer.writeheader()
        writer.writerows(log)
    accepted = len(list(out_post.glob("*.tif")))
    print(f"{accepted}/{len(tiles)} tiles aligned; log in {args.out_root}/alignment_log.csv")


if __name__ == "__main__":
    main()
