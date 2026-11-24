"""Put a Maxar post-event optical image on every BRIGHT Turkey tile grid, then correct the residual shift.

Two stages, so the (slow, networked) download runs once and the (fast, local) alignment can be
re-run with other settings:

  fetch     For each tile, read the best-ranked Maxar candidate that covers it (window only),
            resample onto the tile grid and save it *unshifted* to data/interim/post_raw/, with the
            scene id stored as a GeoTIFF tag. Re-running skips tiles already fetched.
  finalize  For each fetched tile (in parallel, cached in shift_estimates.csv so an interrupted
            run resumes), find the shift that maximises the gradient NCC with the pre
            image and how ambiguous that peak is (quakedmg.registration.ncc_shift_search).
            Reliability = a sharp peak (low ambiguity), not a high NCC. Reliable tiles keep their
            own shift ("own"); unreliable tiles take the median of reliable neighbours of the same
            scene within 600 m ("neighbours") or 1200 m ("neighbours_far"); the rest are rejected. Writes
            data/processed/turkey_optical/post-event-optical/<tile>_post_disaster.tif and
            alignment_log.csv. Requiring a high NCC would reject 85% of dense urban tiles and
            bias the data towards rural, undamaged areas (destroyed share 1.7% vs 2.9%).

Usage:
    python scripts/align_post_event.py --limit 20        # both stages on 20 tiles
    python scripts/align_post_event.py --stage finalize  # re-run only the local stage
"""

from __future__ import annotations

import argparse
import csv
import multiprocessing
import os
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


CACHE_FIELDS = ["tile", "catalog_id", "x", "y", "max_shift", "dy", "dx", "ncc", "ambiguity"]


def _estimate_one(job: tuple) -> dict:
    """Worker: shift estimate for one tile (top-level so multiprocessing can pickle it)."""
    tile, raw_path, pre_path, max_shift = job
    with rasterio.open(raw_path) as src:
        post, b, cid = src.read(), src.bounds, src.tags()["catalog_id"]
    with rasterio.open(pre_path) as src:
        pre = src.read()
    est = ncc_shift_search(pre, post, max_shift=max_shift)
    return {"tile": tile, "catalog_id": cid, "x": (b.left + b.right) / 2, "y": (b.bottom + b.top) / 2,
            "max_shift": max_shift, "dy": est.shift[0], "dx": est.shift[1], "ncc": est.ncc,
            "ambiguity": est.ambiguity}


def estimate_shifts(raw_dir: Path, pre_dir: Path, cache_path: Path, max_shift: int = 30,
                    workers: int = 1) -> dict[str, dict]:
    """Shift estimate per fetched tile, cached in a CSV so an interrupted run resumes.

    Only the raw measurements are cached (shift, NCC, ambiguity); reliability is decided later,
    so the thresholds can be changed without recomputing.
    """
    done = {}
    if cache_path.exists():
        with open(cache_path) as f:
            for r in csv.DictReader(f):
                if int(r["max_shift"]) == max_shift:
                    done[r["tile"]] = r
    jobs = [(p.name.replace("_post_raw.tif", ""), p,
             pre_dir / (p.name.replace("_post_raw.tif", "") + "_pre_disaster.tif"), max_shift)
            for p in sorted(raw_dir.glob("*_post_raw.tif"))]
    todo = [j for j in jobs if j[0] not in done]
    print(f"shift estimates: {len(jobs) - len(todo)} cached, {len(todo)} to compute "
          f"with {workers} worker(s)", flush=True)
    if todo:
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        new_file = not cache_path.exists()
        with open(cache_path, "a", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=CACHE_FIELDS)
            if new_file:
                writer.writeheader()
            if workers > 1:
                with multiprocessing.Pool(workers) as pool:
                    results = pool.imap_unordered(_estimate_one, todo, chunksize=2)
                    for i, row in enumerate(results, 1):
                        writer.writerow(row)
                        f.flush()
                        done[row["tile"]] = row
                        if i % 25 == 0 or i == len(todo):
                            print(f"  estimated {i}/{len(todo)}", flush=True)
            else:
                for i, job in enumerate(todo, 1):
                    row = _estimate_one(job)
                    writer.writerow(row)
                    f.flush()
                    done[row["tile"]] = row
    return {t: done[t] for t, *_ in jobs}


def finalize(raw_dir: Path, pre_dir: Path, out_dir: Path, radii_m: tuple = (600.0, 1200.0),
             min_neighbours: int = 2, max_shift: int = 30, max_ambiguity: float = 0.03,
             min_ncc: float = 0.05, workers: int = 1, cache_path: Path | None = None) -> list[dict]:
    cache_path = cache_path or out_dir.parent / "shift_estimates.csv"
    est = estimate_shifts(raw_dir, pre_dir, cache_path, max_shift, workers)
    tiles = {}
    for tile, r in est.items():
        ncc, amb = float(r["ncc"]), float(r["ambiguity"])
        tiles[tile] = {"scene": r["catalog_id"], "x": float(r["x"]), "y": float(r["y"]),
                       "dy": float(r["dy"]), "dx": float(r["dx"]), "ncc": ncc, "ambiguity": amb,
                       "reliable": amb <= max_ambiguity and ncc >= min_ncc}
    final = neighbour_consensus(tiles, radii_m=radii_m, min_neighbours=min_neighbours)

    out_dir.mkdir(parents=True, exist_ok=True)
    log = []
    for i, (tile, (dy, dx, source)) in enumerate(final.items(), 1):
        t = tiles[tile]
        row = {"tile": tile, "catalog_id": t["scene"], "est_dy": round(t["dy"], 2),
               "est_dx": round(t["dx"], 2), "ncc": round(t["ncc"], 3),
               "ambiguity": round(t["ambiguity"], 4), "reliable": t["reliable"],
               "dy": round(dy, 2), "dx": round(dx, 2), "source": source}
        if source == "rejected":
            row["decision"] = "rejected: unreliable, too few reliable neighbours"
        else:
            with rasterio.open(raw_dir / f"{tile}_post_raw.tif") as src:
                img, profile = src.read(), src.profile.copy()
            aligned = np.clip(apply_shift(img, (dy, dx)), 0, 255).astype(np.uint8)
            with rasterio.open(out_dir / f"{tile}_post_disaster.tif", "w", **profile) as dst:
                dst.write(aligned)
                dst.update_tags(catalog_id=t["scene"], dy=dy, dx=dx, source=source)
            row["decision"] = "accepted"
        log.append(row)
        if i % 100 == 0 or i == len(final):
            print(f"  written {i}/{len(final)}", flush=True)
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
    ap.add_argument("--min-ncc", type=float, default=0.05)
    ap.add_argument("--radii", type=float, nargs="+", default=[600.0, 1200.0],
                    help="m; neighbour search radii, tried in order")
    ap.add_argument("--limit", type=int, default=None, help="fetch only the first N tiles")
    ap.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 1),
                    help="parallel processes for shift estimation")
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
        log = finalize(raw_dir, pre_dir, out_root / "post-event-optical", radii_m=tuple(args.radii),
                       max_shift=args.max_shift, max_ambiguity=args.max_ambiguity,
                       min_ncc=args.min_ncc, workers=args.workers)
        _write_csv(out_root / "alignment_log.csv", log, FINAL_LOG)
        print(f"finalize: {dict(Counter(r['source'] for r in log))} "
              f"(report test results per source as a robustness check)")
        print(f"log: {out_root / 'alignment_log.csv'}")


if __name__ == "__main__":
    main()
