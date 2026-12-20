"""Rebuild the geographic train/test split of the Türkiye tiles and copy the tile table into results/split/.

Same rule as notebook 03 (cell 8): tiles are grouped into 0.05° blocks by their centre, the blocks are
shuffled with seed 42 and added to the test half until it holds 50% of the tiles. The notebook saved the
split to Google Drive; this script writes the same split into the repository and checks it against the
split column of the zero-shot per-building table when that table is present.

    python scripts/make_split.py [path/to/tiles.csv]     # default: data/kaggle/quake-damage-tr-turkey/tiles.csv
"""
import collections
import csv
import math
import random
import shutil
import sys
from pathlib import Path

BLOCK_DEG, TEST_FRACTION, SEED = 0.05, 0.5, 42
ROOT = Path(__file__).resolve().parents[1]
src = Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT / "data" / "kaggle" / "quake-damage-tr-turkey" / "tiles.csv"
out = ROOT / "results" / "split"

with open(src, encoding="utf-8", newline="") as f:
    tiles = list(csv.DictReader(f))


def block(t):
    return (math.floor((float(t["west"]) + float(t["east"])) / 2 / BLOCK_DEG),
            math.floor((float(t["south"]) + float(t["north"])) / 2 / BLOCK_DEG))


blocks = collections.defaultdict(list)
for t in tiles:
    blocks[block(t)].append(t["tile"])
order = sorted(blocks)
random.Random(SEED).shuffle(order)
split, n_test = {}, 0
for b in order:
    side = "test" if n_test < TEST_FRACTION * len(tiles) else "pool"
    for name in blocks[b]:
        split[name] = side
    n_test += len(blocks[b]) if side == "test" else 0

out.mkdir(parents=True, exist_ok=True)
with open(out / "turkey_split.csv", "w", encoding="utf-8", newline="") as f:
    w = csv.writer(f)
    w.writerow(["tile", "split"])
    w.writerows(sorted(split.items()))
if src.resolve() != (out / "tiles.csv").resolve():
    shutil.copyfile(src, out / "tiles.csv")
count = collections.Counter(split.values())
print(f"{len(tiles)} tiles in {len(blocks)} blocks: {count['test']} test, {count['pool']} pool -> {out}")

check = ROOT / "results" / "d1_siamese_r34" / "turkey_buildings.csv"
if check.exists():
    with open(check, encoding="utf-8", newline="") as f:
        used = {r["tile"]: r["split"] for r in csv.DictReader(f)}
    wrong = [t for t, s in used.items() if split.get(t) != s]
    print(f"checked against {check.name}: {len(used)} tiles with buildings, {len(wrong)} differ")
    if wrong:
        raise SystemExit(f"split differs from the one used in the experiments, e.g. {wrong[:3]}")
