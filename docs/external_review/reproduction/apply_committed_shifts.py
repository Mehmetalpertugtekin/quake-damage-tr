"""Rebuild the registered post-event tiles from the unshifted Maxar crops using the shifts committed in the repo.

The author's pipeline (scripts/align_post_event.py) first saves every post-event crop unshifted
(--stage fetch), then estimates a shift per tile and applies it (--stage finalize). Re-estimating shifts is
slow and its result is already published in results/split/tiles.csv (dy, dx, align_source per tile), so this
script applies those published shifts to the unshifted crops instead, exactly as finalize() does
(quakedmg.registration.apply_shift), and writes the files package_kaggle.py expects.

    python apply_committed_shifts.py --repo ~/quake-damage-tr \
        --raw data/interim/post_raw --out data/processed/turkey_optical

Shifts in tiles.csv are rounded to 2 decimals (the author's alignment_log does the same); the author applied
the unrounded values, so a sub-pixel difference of at most 0.005 px is expected and negligible.
"""
from __future__ import annotations

import argparse
import multiprocessing
from pathlib import Path

import numpy as np
import rasterio

from common import add_repo_to_path, read_csv, write_csv

FINAL_LOG = ["tile", "catalog_id", "est_dy", "est_dx", "ncc", "ambiguity", "reliable",
             "dy", "dx", "source", "decision"]


def work(job):
    from quakedmg.registration import apply_shift
    row, raw_dir, out_dir, allow_mismatch = job
    tile = row["tile"]
    raw = raw_dir / f"{tile}_post_raw.tif"
    log = dict(tile=tile, catalog_id=row["catalog_id"], est_dy="", est_dx="", ncc=row["ncc"],
               ambiguity=row["ambiguity"], reliable=str(row["align_source"] == "own"),
               dy=row["dy"], dx=row["dx"], source=row["align_source"])
    if not raw.exists():
        return {**log, "decision": "missing raw crop"}
    with rasterio.open(raw) as src:
        img, profile, tags = src.read(), src.profile.copy(), src.tags()
    if tags.get("catalog_id") != row["catalog_id"] and not allow_mismatch:
        return {**log, "decision": f"scene mismatch: crop {tags.get('catalog_id')} vs published {row['catalog_id']}"}
    aligned = np.clip(apply_shift(img, (float(row["dy"]), float(row["dx"]))), 0, 255).astype(np.uint8)
    out_dir.mkdir(parents=True, exist_ok=True)
    with rasterio.open(out_dir / f"{tile}_post_disaster.tif", "w", **profile) as dst:
        dst.write(aligned)
        dst.update_tags(catalog_id=row["catalog_id"], dy=row["dy"], dx=row["dx"], source=row["align_source"])
    return {**log, "decision": "accepted"}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--repo", required=True, help="clone of quake-damage-tr at 01e56f8")
    ap.add_argument("--raw", default="data/interim/post_raw")
    ap.add_argument("--out", default="data/processed/turkey_optical")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--allow-mismatch", action="store_true", help="apply the shift even if the crop is another scene")
    a = ap.parse_args()
    add_repo_to_path(a.repo)
    tiles = read_csv(Path(a.repo) / "results" / "split" / "tiles.csv")
    out = Path(a.out)
    jobs = [(r, Path(a.raw), out / "post-event-optical", a.allow_mismatch) for r in tiles]
    if a.workers > 1:
        with multiprocessing.Pool(a.workers) as pool:
            log = list(pool.imap(work, jobs, chunksize=4))
    else:
        log = [work(j) for j in jobs]
    write_csv(out / "alignment_log.csv", log, FINAL_LOG)
    bad = [r for r in log if r["decision"] != "accepted"]
    print(f"{len(log) - len(bad)}/{len(log)} tiles written to {out / 'post-event-optical'}")
    for r in bad[:15]:
        print("  not written:", r["tile"], r["decision"])
    if bad:
        raise SystemExit(f"{len(bad)} tiles not written (see {out / 'alignment_log.csv'})")


if __name__ == "__main__":
    main()
