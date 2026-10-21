"""Find Maxar Open Data post-event scenes that cover each BRIGHT Turkey tile.

Usage:
    python scripts/find_maxar_post.py --footprints data/interim/bright_turkey_footprints.geojson \
        --out data/interim/tile_to_maxar_post.csv --max-days 10

Reads Maxar's static STAC catalog (no API key needed). For every tile it keeps post-event items
whose footprint fully contains the tile, captured within --max-days after the earthquake
(later images may already show debris clearance). Candidates are ranked by cloud cover, then date.
"""

from __future__ import annotations

import argparse
import csv
import json
from datetime import datetime, timedelta, timezone

import pystac
from shapely.geometry import shape

CATALOG_URL = "https://maxar-opendata.s3.amazonaws.com/events/catalog.json"
COLLECTION_ID = "Kahramanmaras-turkey-earthquake-23"
EVENT_DATE = datetime(2023, 2, 6, tzinfo=timezone.utc)


def load_post_items(max_days: int) -> list[dict]:
    catalog = pystac.Catalog.from_file(CATALOG_URL)
    collection = catalog.get_child(COLLECTION_ID)
    if collection is None:
        raise SystemExit(f"Collection {COLLECTION_ID} not found in Maxar catalog")
    end = EVENT_DATE + timedelta(days=max_days)
    items = []
    for item in collection.get_items(recursive=True):
        dt = item.datetime
        if dt is None or not (EVENT_DATE <= dt <= end):
            continue
        visual = item.assets.get("visual")
        if visual is None:
            continue
        items.append({
            "id": item.id,
            "datetime": dt.isoformat(),
            "cloud": item.properties.get("eo:cloud_cover", item.properties.get("tile:clouds_percent", 0)),
            "geom": shape(item.geometry),
            "href": visual.href,
        })
    return items


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--footprints", default="data/interim/bright_turkey_footprints.geojson")
    ap.add_argument("--out", default="data/interim/tile_to_maxar_post.csv")
    ap.add_argument("--max-days", type=int, default=10)
    ap.add_argument("--top", type=int, default=3, help="candidates kept per tile")
    args = ap.parse_args()

    with open(args.footprints) as f:
        tiles = json.load(f)["features"]
    items = load_post_items(args.max_days)
    print(f"{len(items)} post-event Maxar items within {args.max_days} days")

    rows, unmatched = [], 0
    for feat in tiles:
        tile_geom = shape(feat["geometry"])
        cands = sorted((it for it in items if it["geom"].contains(tile_geom)),
                       key=lambda it: (it["cloud"], it["datetime"]))[: args.top]
        if not cands:
            unmatched += 1
        for rank, it in enumerate(cands):
            rows.append({"tile": feat["properties"]["tile"], "rank": rank, "item_id": it["id"],
                         "datetime": it["datetime"], "cloud": it["cloud"], "href": it["href"]})

    with open(args.out, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=["tile", "rank", "item_id", "datetime", "cloud", "href"])
        writer.writeheader()
        writer.writerows(rows)
    print(f"{len(tiles) - unmatched}/{len(tiles)} tiles have at least one post-event candidate")
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
