"""Experiments on the rebuilt Turkiye tile package, using a retrained D1 (torch) as the base model.

  zeroshot  --ckpt best.pt --tag d1_s42              building verdicts on all tiles, summary per scene
  adabn     --ckpt best.pt --tag d1_s42              label-free BatchNorm adaptation: global (pool images) and per scene
  draws     --ckpt best.pt --design random|stratified --draws 12 [--mode full]   fine-tune on the author's pool, test on the test half
  loso      --ckpt best.pt --scenes S1 S2 ... --draws 3                           leave-one-scene-out fine-tuning (+ 600 m buffer)

All outputs go to --out (rows.csv per experiment + summary.csv). Every run is resumable (finished tags are skipped).
"""
from __future__ import annotations

import argparse
import copy
import math
import zlib
import random
import time
from pathlib import Path

import numpy as np
import torch

from qdlib import Tiles, adapt_bn, evaluate_tiles, finetune, load_model, read_csv, summarize, write_csv


def done_tags(path):
    return {r["tag"] for r in read_csv(path)} if path.exists() else set()


def append(path, rows):
    import csv
    new = not path.exists()
    with open(path, "a", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0])); new and w.writeheader(); w.writerows(rows)


def tile_xy(info):
    """Tile centre in metres (equirectangular, good enough for 600 m buffers)."""
    lat = (float(info["south"]) + float(info["north"])) / 2; lon = (float(info["west"]) + float(info["east"])) / 2
    return lon * 111320 * math.cos(math.radians(lat)), lat * 110540


def sample_tiles(T, pool, k, draw_seed, design):
    rng = random.Random(draw_seed)
    pool = sorted(pool)
    if design == "random":
        return rng.sample(pool, k)
    # stratified by destroyed pixels: none / below median of positives / above (keeps the destroyed content of every draw similar)
    pos = sorted([t for t in pool if T.destroyed_px(t) > 0], key=T.destroyed_px)
    strata = [[t for t in pool if T.destroyed_px(t) == 0], pos[: len(pos) // 2], pos[len(pos) // 2:]]
    out = []
    for s in strata:
        n = round(k * len(s) / len(pool)); out += rng.sample(s, min(n, len(s)))
    rest = [t for t in pool if t not in set(out)]
    while len(out) < k:
        out.append(rest.pop(rng.randrange(len(rest))))
    return out[:k]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["zeroshot", "adabn", "draws", "loso"])
    ap.add_argument("--pkg", required=True, help="tile package folder (pre/ post/ target/ tiles.csv)"); ap.add_argument("--ckpt", required=True)
    ap.add_argument("--tag", default="d1"); ap.add_argument("--out", default="exp")
    ap.add_argument("--mode", default="full"); ap.add_argument("--k", type=int, default=200)
    ap.add_argument("--steps", type=int, default=400); ap.add_argument("--draws", type=int, default=12)
    ap.add_argument("--design", default="random"); ap.add_argument("--scenes", nargs="*")
    ap.add_argument("--first-draw", type=int, default=0); ap.add_argument("--limit", type=int, default=None)
    a = ap.parse_args()
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    T = Tiles(a.pkg)
    all_tiles = sorted(T.info)[: a.limit]
    pool = [t for t in all_tiles if T.split[t] == "pool"]; test = [t for t in all_tiles if T.split[t] == "test"]
    base = load_model(a.ckpt)
    ck = Path(a.ckpt).parent.name or "ckpt"      # run folder of the checkpoint, so tags of different checkpoints never match

    if a.cmd == "zeroshot":
        rows = evaluate_tiles(base, T, all_tiles, dict(tag=a.tag))
        write_csv(out / f"zeroshot_{a.tag}_rows.csv", rows)
        write_csv(out / f"zeroshot_{a.tag}_summary.csv", [dict(tag=a.tag, **s) for s in summarize(rows, ("split", "scene"))])

    elif a.cmd == "adabn":
        res = []
        m = adapt_bn(copy.deepcopy(base), T, pool)                       # global, label-free, pool images only
        rows = evaluate_tiles(m, T, test, dict(tag=a.tag, variant="adabn_pool"))
        res += rows
        for sc in sorted({T.scene[t] for t in all_tiles}):                # per scene, label-free, the scene's own images
            tiles = [t for t in all_tiles if T.scene[t] == sc]
            m = adapt_bn(copy.deepcopy(base), T, tiles)
            res += evaluate_tiles(m, T, [t for t in tiles if T.split[t] == "test"], dict(tag=a.tag, variant="adabn_scene"))
        write_csv(out / f"adabn_{a.tag}_rows.csv", res)
        write_csv(out / f"adabn_{a.tag}_summary.csv", [dict(tag=a.tag, **s) for s in summarize(res, ("variant", "scene"))])

    elif a.cmd == "draws":
        ksuf = "" if a.k == 200 else f"_k{a.k}"
        res_path = out / f"draws_{a.design}_{a.mode}{ksuf}_summary.csv"
        for d in range(a.first_draw, a.first_draw + a.draws):
            tag = f"{ck}_{a.design}_{a.mode}{ksuf}_d{d}"
            if tag in done_tags(res_path):
                continue
            t0 = time.time()
            tiles = sample_tiles(T, pool, a.k, 1000 + d, a.design)
            model = copy.deepcopy(base)
            loss = finetune(model, T, tiles, a.mode, a.steps, seed=5000 + d)
            rows = evaluate_tiles(model, T, test, dict(tag=tag))
            n_des = sum(T.destroyed_px(t) > 0 for t in tiles); des_px = sum(T.destroyed_px(t) for t in tiles)
            overall = summarize([dict(r, all="all") for r in rows], ("all",))[0]
            per_scene = {s["scene"]: s for s in summarize(rows, ("scene",))}
            append(res_path, [dict(tag=tag, design=a.design, mode=a.mode, draw=d, tiles_with_destroyed=n_des, destroyed_px=des_px,
                                   train_loss=loss, **{k: overall[k] for k in ("buildings", "false_alarm_rate", "recall", "precision")},
                                   **{f"fa_{sc[:12]}": s["false_alarm_rate"] for sc, s in per_scene.items()},
                                   **{f"rec_{sc[:12]}": s["recall"] for sc, s in per_scene.items()})])
            append(out / f"draws_{a.design}_{a.mode}{ksuf}_rows.csv", [dict(r) for r in rows]) if d < 3 else None   # keep per-building rows for the first 3 draws
            print(f"{tag}: FA {overall['false_alarm_rate']:.3f} recall {overall['recall']:.3f} ({time.time() - t0:.0f}s)", flush=True)
            del model; torch.cuda.empty_cache()

    elif a.cmd == "loso":
        res_path = out / f"loso_{a.mode}_summary.csv"
        scenes = a.scenes or sorted({T.scene[t] for t in all_tiles})
        for sc in scenes:
            held = [t for t in all_tiles if T.scene[t] == sc]
            hxy = np.array([tile_xy(T.info[t]) for t in held])
            ok = []
            for t in all_tiles:
                if T.scene[t] == sc:
                    continue
                x, y = tile_xy(T.info[t])
                if np.min(np.hypot(hxy[:, 0] - x, hxy[:, 1] - y)) > 600:   # 600 m buffer around the held-out scene
                    ok.append(t)
            for d in range(a.first_draw, a.first_draw + a.draws):
                tag = f"{ck}_loso_{a.mode}_{sc[:12]}_d{d}"
                if tag in done_tags(res_path):
                    continue
                t0 = time.time()
                tiles = sample_tiles(T, ok, a.k, zlib.crc32(f'{sc}-{d}'.encode()) % 100000, a.design)
                model = copy.deepcopy(base)
                loss = finetune(model, T, tiles, a.mode, a.steps, seed=7000 + d)
                rows = evaluate_tiles(model, T, held, dict(tag=tag))
                s = summarize([dict(r, all="all") for r in rows], ("all",))[0]
                n_des = sum(T.destroyed_px(t) > 0 for t in tiles)
                append(res_path, [dict(tag=tag, scene=sc, mode=a.mode, draw=d, design=a.design, train_tiles=len(tiles), buffer_pool=len(ok),
                                       tiles_with_destroyed=n_des, train_loss=loss, buildings=s["buildings"], intact=s["intact"], destroyed=s["destroyed"],
                                       false_alarm_rate=s["false_alarm_rate"], recall=s["recall"], precision=s["precision"])])
                print(f"{tag}: FA {s['false_alarm_rate']:.3f} recall {s['recall']:.3f} ({time.time() - t0:.0f}s)", flush=True)
                del model; torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
