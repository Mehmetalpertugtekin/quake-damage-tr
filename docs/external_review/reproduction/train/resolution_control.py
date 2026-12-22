"""Does zero-shot behaviour change when the tiles are resampled to a coarser pixel size, closer to xBD's delivered 0.45-0.50 m?

Uses the released ONNX models (no retraining). For each scale s the pre and post images are resized (area interpolation) to a size
divisible by 32, the model is run, the probabilities are resized back to 1024 px (bilinear) and the building verdicts are computed on the
original label raster exactly as in the main evaluation.

    python resolution_control.py --pkg ~/quake_work/pkg --models ~/quake-damage-tr/models --repo ~/quake-damage-tr --out res_ctrl [--scales 1.0 0.625 0.5]
"""
from __future__ import annotations

import argparse
import collections
from pathlib import Path

import cv2
import numpy as np

import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from common import MODEL_FILES, building_rows, make_session, rates, read_csv, read_ref, read_rgb, to_input, write_csv  # noqa: E402


def run(session, pre, post, size):
    if size != 1024:
        pre = cv2.resize(pre, (size, size), interpolation=cv2.INTER_AREA); post = cv2.resize(post, (size, size), interpolation=cv2.INTER_AREA)
    lg = session.run(None, {"pre": to_input(pre), "post": to_input(post)})[0][0]
    e = np.exp(lg - lg.max(0, keepdims=True)); p = (e / e.sum(0, keepdims=True)).astype(np.float32)
    if size != 1024:
        p = np.stack([cv2.resize(c, (1024, 1024), interpolation=cv2.INTER_LINEAR) for c in p])
    return p


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pkg", required=True); ap.add_argument("--models", required=True); ap.add_argument("--repo", required=True)
    ap.add_argument("--out", default="res_ctrl"); ap.add_argument("--scales", nargs="+", type=float, default=[1.0, 0.625, 0.5])
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--model-spec", nargs="*", help="name=path.pt or name=path.onnx")
    a = ap.parse_args()
    pkg, out = Path(a.pkg), Path(a.out)
    tiles = {r["tile"]: r for r in read_csv(Path(a.repo) / "results/split/tiles.csv")}
    split = {r["tile"]: r["split"] for r in read_csv(Path(a.repo) / "results/split/turkey_split.csv")}
    spec = dict(x.split("=", 1) for x in a.model_spec) if a.model_spec else {m: str(Path(a.models) / f"{m}.onnx") for m in MODEL_FILES}
    sessions = {m: make_session(Path(p)) for m, p in spec.items()}
    rows = []
    for k, t in enumerate(sorted(tiles)[: a.limit], 1):
        pre = read_rgb(pkg / "pre" / f"{t}_pre_disaster.tif"); post = read_rgb(pkg / "post" / f"{t}_post_disaster.tif")
        ref = read_ref(pkg / "target" / f"{t}_building_damage.tif")
        for s in a.scales:
            size = int(round(1024 * s / 32) * 32)
            for m, sess in sessions.items():
                for r in building_rows(ref, run(sess, pre, post, size), None):
                    rows.append(dict(tile=t, scene=tiles[t]["catalog_id"], split=split[t], model=m, scale=s, **{x: r[x] for x in ("building", "gt", "pred", "p_destroyed", "p_building")}))
        if k % 100 == 0:
            print(f"  {k} tiles", flush=True)
    write_csv(out / "rows.csv", rows)
    groups = collections.defaultdict(list)
    for r in rows:
        groups[(r["model"], r["scale"], r["split"], r["scene"])].append(r)
    write_csv(out / "summary.csv", [dict(model=m, scale=s, split=sp, scene=sc, **rates(rs)) for (m, s, sp, sc), rs in sorted(groups.items())])
    print("wrote", out)


if __name__ == "__main__":
    main()
