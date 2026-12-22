"""Experiment design helpers that need no PyTorch: tile positions, draws of fine-tuning tiles, resume bookkeeping.

They sit in their own file so that the tests can run on a machine without a GPU or PyTorch.
"""
from __future__ import annotations

import csv
import math
import random
from pathlib import Path


def repo_results():
    """The results folder of the project clone: QD_REPO_RESULTS, or four folders above this file if the kit sits inside a clone."""
    import os
    if os.environ.get("QD_REPO_RESULTS"):
        return Path(os.environ["QD_REPO_RESULTS"])
    parents = Path(__file__).resolve().parents
    return parents[4] / "results" if len(parents) > 4 else Path("results")


def tile_xy_flat(info):
    """Tile centre in metres with a flat approximation. Used only when PROJ is not available."""
    lat = (float(info["south"]) + float(info["north"])) / 2
    lon = (float(info["west"]) + float(info["east"])) / 2
    return lon * 111320 * math.cos(math.radians(lat)), lat * 110540


def tile_xy(info):
    """Tile centre in metres in UTM zone 37N (EPSG:32637). The tiles lie between 36.1 and 38.4 degrees east, inside the zone (36 to 42)."""
    lat = (float(info["south"]) + float(info["north"])) / 2
    lon = (float(info["west"]) + float(info["east"])) / 2
    try:
        from rasterio.warp import transform
        x, y = transform("EPSG:4326", "EPSG:32637", [lon], [lat])
        return x[0], y[0]
    except Exception:       # rasterio or PROJ is missing
        return tile_xy_flat(info)


def sample_tiles(T, pool, k, draw_seed, design):
    """Draw k tiles from the pool. T must offer destroyed_px(tile). The same seed gives the same draw."""
    rng = random.Random(draw_seed)
    pool = sorted(pool)
    if design == "random":
        return rng.sample(pool, k)
    # stratified by destroyed pixels: none / below median of positives / above (keeps the destroyed content of every draw similar)
    pos = sorted([t for t in pool if T.destroyed_px(t) > 0], key=T.destroyed_px)
    strata = [[t for t in pool if T.destroyed_px(t) == 0], pos[: len(pos) // 2], pos[len(pos) // 2:]]
    out = []
    for s in strata:
        n = round(k * len(s) / len(pool))
        out += rng.sample(s, min(n, len(s)))
    rest = [t for t in pool if t not in set(out)]
    while len(out) < k:
        out.append(rest.pop(rng.randrange(len(rest))))
    return out[:k]


def outside_buffer(tiles, held, xy, metres=600.0):
    """Tiles of `tiles` that lie farther than `metres` from every tile of `held`. `xy` maps a tile to (x, y) in metres."""
    hx = [xy(t) for t in held]
    keep = []
    for t in tiles:
        x, y = xy(t)
        if min(math.hypot(a - x, b - y) for a, b in hx) > metres:
            keep.append(t)
    return keep


def done_tags(path):
    path = Path(path)
    if not path.exists():
        return set()
    with open(path, newline="") as f:
        return {r["tag"] for r in csv.DictReader(f)}


def append(path, rows):
    path = Path(path)
    new = not path.exists()
    with open(path, "a", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        if new:
            w.writeheader()
        w.writerows(rows)
