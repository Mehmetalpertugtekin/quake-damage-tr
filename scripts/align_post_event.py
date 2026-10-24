"""Put a Maxar post-event optical image on every BRIGHT Turkey tile grid, then correct the residual shift.

Two stages, so thresholds can be tuned without downloading again:

  fetch     For each tile, read the best-ranked Maxar candidate that covers it (window only),
            resample onto the tile grid, estimate its shift, and save the *unshifted* image to
            data/interim/post_raw/ with the scene id and shift stored as GeoTIFF tags.
            Re-running skips tiles already fetched, so an interrupted run resumes.
  finalize  Group tiles by scene, replace outlier shifts by the scene median (scene_consensus),
            reject shifts larger than --max-shift, apply the shift and write
            data/processed/turkey_optical/post-event-optical/<tile>_post_disaster.tif.

Usage:
    python scripts/align_post_event.py --limit 20        # both stages on 20 tiles
    python scripts/align_post_event.py --stage finalize  # re-run only the cheap local stage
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

from quakedmg.registration import apply_shift, estimate_shift, scene_consensus, valid_fraction

FETCH_LOG = ["tile", "catalog_id", "decision", "dy", "dx", "error"]
FINAL_LOG = ["tile", "catalog_id", "est_dy", "est_dx", "dy", "dx", "source", "decision"]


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
    """Save the first candidate with enough coverage (unshifted) plus its shift estimate in tags."""
    log = []
    for cand in sorted(candidates, key=lambda r: int(r["rank"])):
        cid = cand["catalog_id"]
        try:
            pre_img, post_img, profile = resample_onto(pre_path, cand["href"])
        except Exception as exc:  # network or read failure: try next candidate
            log.append({"tile": tile, "catalog_id": cid, "decision": f"error: {exc}"})
            continue
        vf = valid_fraction(post_img)
        if vf < min_valid:
            log.append({"tile": tile, "catalog_id": cid, "decision": f"coverage {vf:.2f}"})
            continue
        reg = estimate_shift(pre_img, post_img, max_shift_px=np.inf)
        profile.update(count=3, dtype="uint8", nodata=0)
        raw_dir.mkdir(parents=True, exist_ok=True)
        with rasterio.open(raw_dir / f"{tile}_post_raw.tif", "w", **profile) as dst:
            dst.write(post_img.astype(np.uint8))
            dst.update_tags(catalog_id=cid, dy=reg.shift[0], dx=reg.shift[1], error=reg.error)
        log.append({"tile": tile, "catalog_id": cid, "decision": "fetched",
                    "dy": round(reg.shift[0], 3), "dx": round(reg.shift[1], 3), "error": round(reg.error, 4)})
        return True, log
    return False, log


def finalize(raw_dir: Path, out_dir: Path, max_shift: float = 20.0, tol: float = 3.0,
             min_tiles: int = 3) -> list[dict]:
    estimates = {}
    for path in sorted(raw_dir.glob("*_post_raw.tif")):
        with rasterio.open(path) as src:
            t = src.tags()
        estimates[path.name.replace("_post_raw.tif", "")] = (t["catalog_id"], float(t["dy"]), float(t["dx"]))
    final = scene_consensus(estimates, tol_px=tol, min_tiles=min_tiles)

    out_dir.mkdir(parents=True, exist_ok=True)
    log = []
    for tile, (dy, dx, source) in final.items():
        cid, est_dy, est_dx = estimates[tile]
        row = {"tile": tile, "catalog_id": cid, "est_dy": round(est_dy, 3), "est_dx": round(est_dx, 3),
               "dy": round(dy, 3), "dx": round(dx, 3), "source": source}
        if np.hypot(dy, dx) > max_shift:
            row["decision"] = f"rejected: shift {np.hypot(dy, dx):.1f}px > {max_shift}px"
        else:
            with rasterio.open(raw_dir / f"{tile}_post_raw.tif") as src:
                img, profile = src.read(), src.profile.copy()
            aligned = np.clip(apply_shift(img, (dy, dx)), 0, 255).astype(np.uint8)
            with rasterio.open(out_dir / f"{tile}_post_disaster.tif", "w", **profile) as dst:
                dst.write(aligned)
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
    ap.add_argument("--max-shift", type=float, default=20.0, help="px; reject larger final shifts")
    ap.add_argument("--tol", type=float, default=3.0, help="px; max distance from scene median")
    ap.add_argument("--min-valid", type=float, default=0.9)
    ap.add_argument("--limit", type=int, default=None, help="fetch only the first N tiles")
    args = ap.parse_args()
    raw_dir, out_root = Path(args.raw_root), Path(args.out_root)

    if args.stage in ("fetch", "all"):
        cands = defaultdict(list)
        with open(args.matches) as f:
            for row in csv.DictReader(f):
                cands[row["tile"]].append(row)
        tiles = sorted(cands)[: args.limit]
        log, fetched = [], 0
        for tile in tiles:
            if (raw_dir / f"{tile}_post_raw.tif").exists():
                fetched += 1
                continue
            pre_path = Path(args.bright_root) / "pre-event" / f"{tile}_pre_disaster.tif"
            ok, rows = fetch_tile(tile, pre_path, cands[tile], raw_dir, args.min_valid)
            fetched += ok
            log.extend(rows)
            last = rows[-1] if rows else {}
            print(f"{tile}: {last.get('decision', 'no candidates')} "
                  f"(dy {last.get('dy', '-')}, dx {last.get('dx', '-')})")
        _write_csv(out_root / "fetch_log.csv", log, FETCH_LOG)
        print(f"fetch: {fetched}/{len(tiles)} tiles have a post-event image")

    if args.stage in ("finalize", "all"):
        log = finalize(raw_dir, out_root / "post-event-optical", args.max_shift, args.tol)
        _write_csv(out_root / "alignment_log.csv", log, FINAL_LOG)
        sources = defaultdict(int)
        for r in log:
            sources[r["source"]] += 1
        accepted = sum(r["decision"] == "accepted" for r in log)
        print(f"finalize: {accepted}/{len(log)} accepted; shift source: {dict(sources)}")
        print(f"log: {out_root / 'alignment_log.csv'}")


if __name__ == "__main__":
    main()
