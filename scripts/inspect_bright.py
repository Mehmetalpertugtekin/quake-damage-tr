"""Inspect the BRIGHT Turkey-EQ-2023 tiles: CRS, footprint, resolution and class counts.

Usage:
    python scripts/inspect_bright.py --root data/raw/bright --prefix turkey-earthquake \
        --out data/interim/bright_turkey_tiles.csv --geojson data/interim/bright_turkey_footprints.geojson

Expects BRIGHT's layout:
    <root>/pre-event/<name>_pre_disaster.tif
    <root>/target/<name>_building_damage.tif
The footprints GeoJSON is what scripts/find_maxar_post.py uses to look up post-event imagery.
"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import numpy as np
import rasterio
from rasterio.warp import transform_bounds

from quakedmg.labels import class_histogram


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default="data/raw/bright")
    ap.add_argument("--prefix", default="turkey-earthquake")
    ap.add_argument("--out", default="data/interim/bright_turkey_tiles.csv")
    ap.add_argument("--geojson", default="data/interim/bright_turkey_footprints.geojson")
    args = ap.parse_args()

    root = Path(args.root)
    pre_files = sorted((root / "pre-event").glob(f"{args.prefix}*_pre_disaster.tif"))
    if not pre_files:
        raise SystemExit(f"No tiles matching '{args.prefix}' in {root / 'pre-event'}")

    rows, features = [], []
    for pre in pre_files:
        name = pre.name.replace("_pre_disaster.tif", "")
        target = root / "target" / f"{name}_building_damage.tif"
        with rasterio.open(pre) as src:
            crs = src.crs.to_string() if src.crs else "NONE"
            res = src.res
            w, s, e, n = transform_bounds(src.crs, "EPSG:4326", *src.bounds) if src.crs else (np.nan,) * 4
        hist = {}
        if target.exists():
            with rasterio.open(target) as t:
                hist = class_histogram(t.read(1))
        row = {"tile": name, "crs": crs, "res_x": res[0], "res_y": res[1],
               "west": w, "south": s, "east": e, "north": n, "has_label": target.exists(), **hist}
        rows.append(row)
        features.append({
            "type": "Feature",
            "properties": {"tile": name},
            "geometry": {"type": "Polygon", "coordinates": [[[w, s], [e, s], [e, n], [w, n], [w, s]]]},
        })

    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    with open(args.out, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)
    with open(args.geojson, "w") as f:
        json.dump({"type": "FeatureCollection", "features": features}, f)

    labelled = [r for r in rows if r["has_label"]]
    totals = {k: sum(r.get(k, 0) for r in labelled) for k in ("intact", "damaged", "destroyed")}
    building = sum(totals.values()) or 1
    print(f"{len(rows)} tiles ({len(labelled)} with labels); CRS: {sorted({r['crs'] for r in rows})}")
    print("building pixels: " + ", ".join(f"{k} {v / building:.1%}" for k, v in totals.items()))
    print(f"wrote {args.out} and {args.geojson}")


if __name__ == "__main__":
    main()
