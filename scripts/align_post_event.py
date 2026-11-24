"""Put a Maxar post-event optical image on every BRIGHT Turkey tile grid, then correct the residual shift.

Two stages, so the (slow, networked) download runs once and the (fast, local) alignment can be
re-run with other settings:

  fetch     For each tile, read the best-ranked Maxar candidate that covers it (window only),
            resample onto the tile grid and save it *unshifted* to data/interim/post_raw/, with the
            scene id stored as a GeoTIFF tag. Re-running skips tiles already fetched.
  finalize  For each fetched tile, find the shift that maximises the gradient NCC with the pre
            image and how ambiguous that peak is (quakedmg.registration.ncc_shift_search).
            Reliable tiles keep their own shift ("own"); unreliable tiles take the median of
            reliable neighbours in the same scene ("neighbours"); the rest are rejected. Writes
            data/processed/turkey_optical/post-event-optical/<tile>_post_disaster.tif and
            alignment_log.csv. Use only "own" tiles for the test split: on the steep off-nadir
            Kahramanmaras scenes the shift can change by ~13 px within 360 m, so a neighbour
            median is a best guess, not a measurement.

Usage:
    python scripts/align_post_event.py --limit 20        # both stages on 20 tiles
    python scripts/align_post_event.py --stage finalize  # re-run only the local stage
"""

from __future__ import annotations

import argparse
import csv
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import rasterio
from rasterio.enums import Resampling
from rasterio.vrt import WarpedVRT

from quakedmg.registration import apply_shift, ncc_shift_search, neighbour_consensus, valid_fraction

FETCH_LOG = ["tile", "catalog_id", "decision"]
FINAL_LOG = ["tile", "catalog_id", "est_dy", "est_dx", "ncc", "ambiguity", "reliable",
             "dy", "dx", "source", "decision"]


def resample_onto(pre_path: Path, post_href: str) -> tuple[np.ndarray, np.ndarray, dict]:
    """Read only the part of the post image under the pre tile, on the pre tile's pixel grid.

    WarpedVRT warps on the fly, so for a remote Cloud-Optimized GeoTIFF only the internal blocks
    that overlap the tile are fetched, not the whole ~5 km scene.
    """
    with rasterio.open(pre_path) as pre:
        profile = pre.profile.copy()
        pre_img = pre.read()
        with rasterio.open(post_href) as post, WarpedVRT(
                post, crs=pre.crs, transform=pre.transform, width=pre.width, height=pre.height,
                resampling=Resampling.bilinear, nodata=0) as vrt:
            post_img = vrt.read(indexes=[1, 2, 3])
    return pre_img, post_img, profile


def fetch_tile(tile: str, pre_path: Path, candidates: list[dict], raw_dir: Path,
               min_valid: float = 0.9) -> tuple[bool, list[dict]]:
    """Save the first candidate with enough coverage (unshifted); try the next one on failure."""
    log = []
    for cand in sorted(candidates, key=lambda r: int(r["rank"])):
        cid = cand["catalog_id"]
        try:
            _, post_img, profile = resample_onto(pre_path, cand["href"])
        except Exception as exc:  # network or read failure: try next candidate
            log.append({"tile": tile, "catalog_id": cid, "decision": f"error: {exc}"})
            continue
        vf = valid_fraction(post_img)
        if vf < min_valid:
            log.append({"tile": tile, "catalog_id": cid, "decision": f"coverage {vf:.2f}"})
            continue
        profile.update(count=3, dtype="uint8", nodata=0)
        raw_dir.mkdir(parents=True, exist_ok=True)
        with rasterio.open(raw_dir / f"{tile}_post_raw.tif", "w", **profile) as dst:
            dst.write(post_img.astype(np.uint8))
            dst.update_tags(catalog_id=cid)
        log.append({"tile": tile, "catalog_id": cid, "decision": "fetched"})
        return True, log
    return False, log


def finalize(raw_dir: Path, pre_dir: Path, out_dir: Path, radius_m: float = 600.0,
             min_neighbours: int = 2, **search_kw) -> list[dict]:
    tiles, cache = {}, {}
    for path in sorted(raw_dir.glob("*_post_raw.tif")):
        tile = path.name.replace("_post_raw.tif", "")
        with rasterio.open(path) as src:
            post, b, cid = src.read(), src.bounds, src.tags()["catalog_id"]
        with rasterio.open(pre_dir / f"{tile}_pre_disaster.tif") as src:
            pre = src.read()
        est = ncc_shift_search(pre, post, **search_kw)
        tiles[tile] = {"scene": cid, "x": (b.left + b.right) / 2, "y": (b.bottom + b.top) / 2,
                       "dy": est.shift[0], "dx": est.shift[1], "reliable": est.reliable}
        cache[tile] = est
    final = neighbour_consensus(tiles, radius_m=radius_m, min_neighbours=min_neighbours)

    out_dir.mkdir(parents=True, exist_ok=True)
    log = []
    for tile, (dy, dx, source) in final.items():
        est = cache[tile]
        row = {"tile": tile, "catalog_id": tiles[tile]["scene"],
               "est_dy": round(est.shift[0], 2), "est_dx": round(est.shift[1], 2),
               "ncc": round(est.ncc, 3), "ambiguity": round(est.ambiguity, 4),
               "reliable": est.reliable, "dy": round(dy, 2), "dx": round(dx, 2), "source": source}
        if source == "rejected":
            row["decision"] = "rejected: unreliable, too few reliable neighbours"
        else:
            with rasterio.open(raw_dir / f"{tile}_post_raw.tif") as src:
                img, profile = src.read(), src.profile.copy()
            aligned = np.clip(apply_shift(img, (dy, dx)), 0, 255).astype(np.uint8)
            with rasterio.open(out_dir / f"{tile}_post_disaster.tif", "w", **profile) as dst:
                dst.write(aligned)
                dst.update_tags(catalog_id=tiles[tile]["scene"], dy=dy, dx=dx, source=source)
            row["decision"] = "accepted"
        log.append(row)
    return log


def _write_csv(path: Path, rows: list[dict], fields: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", choices=["fetch", "finalize", "all"], default="all")
    ap.add_argument("--matches", default="data/interim/tile_to_maxar_post.csv")
    ap.add_argument("--bright-root", default="data/raw/bright")
    ap.add_argument("--raw-root", default="data/interim/post_raw")
    ap.add_argument("--out-root", default="data/processed/turkey_optical")
    ap.add_argument("--min-valid", type=float, default=0.9)
    ap.add_argument("--max-shift", type=int, default=30, help="px; search range")
    ap.add_argument("--max-ambiguity", type=float, default=0.03)
    ap.add_argument("--min-ncc", type=float, default=0.2)
    ap.add_argument("--radius", type=float, default=600.0, help="m; neighbour search radius")
    ap.add_argument("--limit", type=int, default=None, help="fetch only the first N tiles")
    args = ap.parse_args()
    raw_dir, out_root = Path(args.raw_root), Path(args.out_root)
    pre_dir = Path(args.bright_root) / "pre-event"

    if args.stage in ("fetch", "all"):
        cands = defaultdict(list)
        with open(args.matches) as f:
            for row in csv.DictReader(f):
                cands[row["tile"]].append(row)
        tiles = sorted(cands)[: args.limit]
        log, fetched = [], 0
        for i, tile in enumerate(tiles, 1):
            if (raw_dir / f"{tile}_post_raw.tif").exists():
                fetched += 1
                continue
            ok, rows = fetch_tile(tile, pre_dir / f"{tile}_pre_disaster.tif", cands[tile],
                                  raw_dir, args.min_valid)
            fetched += ok
            log.extend(rows)
            print(f"[{i}/{len(tiles)}] {tile}: {rows[-1]['decision'] if rows else 'no candidates'}",
                  flush=True)
        _write_csv(out_root / "fetch_log.csv", log, FETCH_LOG)
        print(f"fetch: {fetched}/{len(tiles)} tiles have a post-event image")

    if args.stage in ("finalize", "all"):
        log = finalize(raw_dir, pre_dir, out_root / "post-event-optical", radius_m=args.radius,
                       max_shift=args.max_shift, max_ambiguity=args.max_ambiguity,
                       min_ncc=args.min_ncc)
        _write_csv(out_root / "alignment_log.csv", log, FINAL_LOG)
        print(f"finalize: {dict(Counter(r['source'] for r in log))} "
              f"(use only 'own' tiles for testing)")
        print(f"log: {out_root / 'alignment_log.csv'}")


if __name__ == "__main__":
    main()
