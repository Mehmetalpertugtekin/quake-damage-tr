"""Package the aligned Turkiye data as one zip for a private Kaggle dataset.

Usage:
    python scripts/package_kaggle.py                 # all accepted tiles
    python scripts/package_kaggle.py --limit 5       # quick test

Writes data/kaggle/quake-damage-tr-turkey/ with
    pre/<tile>_pre_disaster.tif        BRIGHT pre-event RGB
    post/<tile>_post_disaster.tif      Maxar post-event RGB, aligned to the tile grid
    target/<tile>_building_damage.tif  BRIGHT labels (0 bg, 1 intact, 2 damaged, 3 destroyed)
    tiles.csv                          one row per tile: alignment source/shift/quality, Maxar
                                       scene, date, off-nadir angle, clouds, class pixel counts
and zips it to data/kaggle/quake-damage-tr-turkey.zip (upload this file on kaggle.com/datasets).
GeoTIFFs are re-written with DEFLATE compression; georeferencing is kept.
"""

from __future__ import annotations

import argparse
import csv
import shutil
from pathlib import Path

import rasterio

COMPRESS = {"compress": "deflate", "predictor": 2, "tiled": True, "blockxsize": 256, "blockysize": 256}


def copy_compressed(src_path: Path, dst_path: Path) -> None:
    with rasterio.open(src_path) as src:
        profile = src.profile.copy()
        profile.update(COMPRESS)
        with rasterio.open(dst_path, "w", **profile) as dst:
            dst.write(src.read())
            dst.update_tags(**src.tags())


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--bright-root", default="data/raw/bright")
    ap.add_argument("--aligned-root", default="data/processed/turkey_optical")
    ap.add_argument("--tiles-csv", default="data/interim/bright_turkey_tiles.csv")
    ap.add_argument("--matches", default="data/interim/tile_to_maxar_post.csv")
    ap.add_argument("--out", default="data/kaggle/quake-damage-tr-turkey")
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--no-zip", action="store_true")
    args = ap.parse_args()

    out = Path(args.out)
    for sub in ("pre", "post", "target"):
        (out / sub).mkdir(parents=True, exist_ok=True)
    align = {r["tile"]: r for r in csv.DictReader(open(Path(args.aligned_root) / "alignment_log.csv"))}
    info = {r["tile"]: r for r in csv.DictReader(open(args.tiles_csv))}
    scene = {}
    for r in csv.DictReader(open(args.matches)):
        if r["catalog_id"] == align.get(r["tile"], {}).get("catalog_id") and r["tile"] not in scene:
            scene[r["tile"]] = r

    tiles = sorted(t for t, r in align.items() if r["decision"] == "accepted")[: args.limit]
    rows = []
    for i, tile in enumerate(tiles, 1):
        b = Path(args.bright_root)
        copy_compressed(b / "pre-event" / f"{tile}_pre_disaster.tif", out / "pre" / f"{tile}_pre_disaster.tif")
        copy_compressed(b / "target" / f"{tile}_building_damage.tif", out / "target" / f"{tile}_building_damage.tif")
        copy_compressed(Path(args.aligned_root) / "post-event-optical" / f"{tile}_post_disaster.tif",
                        out / "post" / f"{tile}_post_disaster.tif")
        a, t, m = align[tile], info[tile], scene.get(tile, {})
        rows.append({"tile": tile, "align_source": a["source"], "dy": a["dy"], "dx": a["dx"],
                     "ncc": a["ncc"], "ambiguity": a["ambiguity"], "catalog_id": a["catalog_id"],
                     "post_date": m.get("datetime", "")[:10], "off_nadir": m.get("off_nadir", ""),
                     "clouds_percent": m.get("clouds_percent", ""),
                     "px_intact": t["intact"], "px_damaged": t["damaged"], "px_destroyed": t["destroyed"],
                     "west": t["west"], "south": t["south"], "east": t["east"], "north": t["north"]})
        if i % 100 == 0 or i == len(tiles):
            print(f"packaged {i}/{len(tiles)}", flush=True)

    with open(out / "tiles.csv", "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    if not args.no_zip:
        zip_path = shutil.make_archive(str(out), "zip", root_dir=out)
        print(f"wrote {zip_path} ({Path(zip_path).stat().st_size / 1e9:.2f} GB)")


if __name__ == "__main__":
    main()
