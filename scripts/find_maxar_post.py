"""Find Maxar Open Data post-event scenes that cover each BRIGHT Turkey tile.

Usage:
    python scripts/find_maxar_post.py --footprints data/interim/bright_turkey_footprints.geojson \
        --out data/interim/tile_to_maxar_post.csv --max-days 10

Uses the per-event footprint index published by opengeos/maxar-open-data (one GeoJSON with every
Maxar ARD item of the event: date, cloud cover, off-nadir angle, COG URL), instead of walking
thousands of STAC item files. The index is downloaded once and cached under data/raw/maxar/.

For every tile it keeps post-event items whose footprint fully contains the tile, captured within
--max-days after the earthquake (later images may already show debris clearance), ranked by
cloud cover, then off-nadir angle (steep views make buildings lean and hurt alignment), then date.
"""

from __future__ import annotations

import argparse
import csv
import json
import urllib.request
from datetime import datetime, timedelta, timezone
from pathlib import Path

from shapely.geometry import shape
from shapely.strtree import STRtree

INDEX_URL = ("https://github.com/opengeos/maxar-open-data/raw/master/datasets/"
             "Kahramanmaras-turkey-earthquake-23.geojson")
EVENT_DATE = datetime(2023, 2, 6, tzinfo=timezone.utc)
FIELDS = ["tile", "rank", "catalog_id", "datetime", "clouds_percent", "off_nadir", "gsd", "href"]


def load_index(path: Path, url: str = INDEX_URL) -> list[dict]:
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        print(f"downloading footprint index -> {path}")
        urllib.request.urlretrieve(url, path)
    with open(path) as f:
        return json.load(f)["features"]


def parse_dt(value: str) -> datetime:
    return datetime.fromisoformat(value.replace("Z", "+00:00"))


def post_event_items(features: list[dict], max_days: int, event: datetime = EVENT_DATE) -> list[dict]:
    end = event + timedelta(days=max_days)
    items = []
    for feat in features:
        p = feat["properties"]
        dt = parse_dt(p["datetime"])
        if not (event <= dt <= end) or not p.get("visual"):
            continue
        items.append({
            "catalog_id": p.get("catalog_id"),
            "datetime": dt.isoformat(),
            "clouds_percent": float(p.get("tile:clouds_percent") or 0),
            "off_nadir": float(p.get("view:off_nadir") or 0),
            "gsd": p.get("gsd"),
            "href": p["visual"],
            "geom": shape(feat["geometry"]),
        })
    return items


def match_tiles(tiles: list[dict], items: list[dict], top: int = 3) -> tuple[list[dict], int]:
    """Return ranked candidate rows per tile and the number of tiles without any candidate."""
    tree = STRtree([it["geom"] for it in items])
    rows, unmatched = [], 0
    for feat in tiles:
        tile_geom = shape(feat["geometry"])
        hits = [items[i] for i in tree.query(tile_geom, predicate="within")]  # tile within item
        hits.sort(key=lambda it: (it["clouds_percent"], it["off_nadir"], it["datetime"]))
        if not hits:
            unmatched += 1
        for rank, it in enumerate(hits[:top]):
            rows.append({"tile": feat["properties"]["tile"], "rank": rank,
                         **{k: it[k] for k in FIELDS if k in it}})
    return rows, unmatched


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--footprints", default="data/interim/bright_turkey_footprints.geojson")
    ap.add_argument("--index", default="data/raw/maxar/Kahramanmaras-turkey-earthquake-23.geojson")
    ap.add_argument("--out", default="data/interim/tile_to_maxar_post.csv")
    ap.add_argument("--max-days", type=int, default=10)
    ap.add_argument("--top", type=int, default=3, help="candidates kept per tile")
    args = ap.parse_args()

    with open(args.footprints) as f:
        tiles = json.load(f)["features"]
    items = post_event_items(load_index(Path(args.index)), args.max_days)
    print(f"{len(items)} post-event Maxar items within {args.max_days} days")

    rows, unmatched = match_tiles(tiles, items, args.top)
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    with open(args.out, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=FIELDS)
        writer.writeheader()
        writer.writerows(rows)
    print(f"{len(tiles) - unmatched}/{len(tiles)} tiles have at least one post-event candidate")
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
