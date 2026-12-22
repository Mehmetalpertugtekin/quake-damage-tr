"""Run the released ONNX models on a tile package and write one row per reference building.

    python rescore_onnx.py --data data/kaggle/quake-damage-tr-turkey --models ~/quake-damage-tr/models \
        --out rescore [--shard 0/2] [--provider auto|CUDAExecutionProvider|CPUExecutionProvider] [--limit N]

--shard i/n processes tiles i, i+n, ... so two GPUs (or two processes) can split the work: start one process
per shard with CUDA_VISIBLE_DEVICES set, then compare_published.py reads all shards.
Verdict rules are those of notebook 03 cell 10 and demo/app.py: renormalise the three damage classes, majority
vote per 4-connected reference component, ties by mean probability.
"""
from __future__ import annotations

import argparse
import time
from pathlib import Path

import numpy as np

from common import MODEL_FILES, building_rows, make_session, probabilities, read_csv, read_ref, read_rgb, write_csv


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True, help="tile package: pre/ post/ target/ tiles.csv")
    ap.add_argument("--models", required=True, help="folder with the released .onnx files (or any model files)")
    ap.add_argument("--out", default="rescore")
    ap.add_argument("--models-list", nargs="+", default=list(MODEL_FILES), help="model names without .onnx")
    ap.add_argument("--shard", default="0/1")
    ap.add_argument("--provider", default="auto")
    ap.add_argument("--limit", type=int, default=None)
    a = ap.parse_args()
    i, n = map(int, a.shard.split("/"))
    data, out = Path(a.data), Path(a.out)
    tiles = [r["tile"] for r in read_csv(data / "tiles.csv")]
    tiles = sorted(tiles)[i::n][: a.limit]
    sessions = {m: make_session(Path(a.models) / f"{m}.onnx", a.provider) for m in a.models_list}
    print("providers:", {m: s.get_providers() for m, s in sessions.items()}, flush=True)
    rows = {m: [] for m in sessions}
    t0 = time.time()
    for k, tile in enumerate(tiles, 1):
        pre = read_rgb(data / "pre" / f"{tile}_pre_disaster.tif")
        post = read_rgb(data / "post" / f"{tile}_post_disaster.tif")
        ref = read_ref(data / "target" / f"{tile}_building_damage.tif")
        valid = post.max(2) > 0                               # same nodata rule as the registration code
        for m, s in sessions.items():
            for r in building_rows(ref, probabilities(s, pre, post), valid):
                rows[m].append(dict(tile=tile, **r))
        if k % 25 == 0 or k == len(tiles):
            print(f"  {k}/{len(tiles)} tiles, {time.time() - t0:.0f}s", flush=True)
    for m, r in rows.items():
        if r:
            write_csv(out / f"predictions_{m}.shard{i}of{n}.csv", r)
    print("wrote", out)


if __name__ == "__main__":
    main()
