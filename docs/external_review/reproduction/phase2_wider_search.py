"""Phase 2: does a wider registration search change the verdicts on the tiles that sit at the search limit?

For every tile whose published shift has a component of at least --min-shift px (default 32; the author's
search allows about 32.5), estimate the shift again with max_shift=--max-shift (default 60) on the same
unshifted Maxar crop, warp the crop with it, and score the released models on both versions.

    python phase2_wider_search.py --repo ~/quake-damage-tr --data data/kaggle/quake-damage-tr-turkey \
        --raw data/interim/post_raw --models ~/quake-damage-tr/models --out phase2 --workers 16

Output: phase2/shifts.csv (old vs new shift, gradient NCC of both on the same central box), phase2/buildings.csv
(one row per building, both versions), phase2/summary.json (per model and per scene, only buildings fully
covered by both versions, as in the audit that suggested this check). Each tile's own estimate is used, whether or
not it passes the reliability test, so this measures the search window, not the full pipeline.
Caveat: a higher NCC does not prove a better ground alignment at steep off-nadir angles (relief displacement).
"""
from __future__ import annotations

import argparse
import collections
import json
import multiprocessing
from pathlib import Path

import numpy as np
import rasterio

from common import MODEL_FILES, add_repo_to_path, building_rows, make_session, probabilities, rates, read_csv, read_ref, read_rgb, write_csv

MARGIN = 65          # same central box for every candidate shift, so NCC values are comparable


def estimate(job):
    from quakedmg.registration import _ncc_at, gradient_magnitude, ncc_shift_search
    tile, pre_path, raw_path, old_dy, old_dx, max_shift = job
    with rasterio.open(pre_path) as s:
        pre = s.read()
    with rasterio.open(raw_path) as s:
        raw = s.read()
    est = ncc_shift_search(pre, raw, max_shift=max_shift)
    a = gradient_magnitude(pre)
    valid = raw.max(0) > 0
    b = gradient_magnitude(raw) * valid
    same_box = lambda dy, dx: _ncc_at(a, b, valid, int(round(dy)), int(round(dx)), MARGIN)
    return dict(tile=tile, old_dy=old_dy, old_dx=old_dx, new_dy=est.shift[0], new_dx=est.shift[1],
                new_search_ncc=est.ncc, new_ambiguity=est.ambiguity,
                old_ncc_same_box=same_box(old_dy, old_dx), new_ncc_same_box=same_box(*est.shift))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--repo", required=True)
    ap.add_argument("--data", required=True, help="rebuilt tile package (pre/ post/ target/)")
    ap.add_argument("--raw", required=True, help="unshifted Maxar crops (*_post_raw.tif)")
    ap.add_argument("--models", required=True)
    ap.add_argument("--out", default="phase2")
    ap.add_argument("--min-shift", type=float, default=32.0)
    ap.add_argument("--max-shift", type=int, default=60)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--provider", default="auto")
    ap.add_argument("--limit", type=int, default=None)
    a = ap.parse_args()
    add_repo_to_path(a.repo)
    from quakedmg.registration import apply_shift
    data, raw_dir, out = Path(a.data), Path(a.raw), Path(a.out)
    tiles = {r["tile"]: r for r in read_csv(Path(a.repo) / "results/split/tiles.csv")}
    split = {r["tile"]: r["split"] for r in read_csv(Path(a.repo) / "results/split/turkey_split.csv")}
    chosen = [t for t, r in sorted(tiles.items()) if max(abs(float(r["dy"])), abs(float(r["dx"]))) >= a.min_shift][: a.limit]
    print(f"{len(chosen)} tiles with a shift component >= {a.min_shift} px", flush=True)
    jobs = [(t, data / "pre" / f"{t}_pre_disaster.tif", raw_dir / f"{t}_post_raw.tif",
             float(tiles[t]["dy"]), float(tiles[t]["dx"]), a.max_shift) for t in chosen]
    with multiprocessing.Pool(a.workers) as pool:
        shifts = pool.map(estimate, jobs, chunksize=1)
    write_csv(out / "shifts.csv", shifts)

    sessions = {m: make_session(Path(a.models) / f"{m}.onnx", a.provider) for m in MODEL_FILES}
    rows = []
    for k, s in enumerate(shifts, 1):
        t = s["tile"]
        pre = read_rgb(data / "pre" / f"{t}_pre_disaster.tif")
        ref = read_ref(data / "target" / f"{t}_building_damage.tif")
        with rasterio.open(raw_dir / f"{t}_post_raw.tif") as src:
            raw = src.read()
        versions = {"old": read_rgb(data / "post" / f"{t}_post_disaster.tif"),
                    "new": np.clip(apply_shift(raw, (s["new_dy"], s["new_dx"])), 0, 255).astype(np.uint8).transpose(1, 2, 0)[:, :, :3]}
        per = {}
        for v, post in versions.items():
            valid = post.max(2) > 0
            for m, sess in sessions.items():
                per[(v, m)] = building_rows(ref, probabilities(sess, pre, post), valid)
        for m in sessions:
            for o, n in zip(per[("old", m)], per[("new", m)]):
                rows.append(dict(tile=t, model=m, building=o["building"], gt=o["gt"], area_px=o["area_px"],
                                 scene=tiles[t]["catalog_id"], split=split.get(t, ""),
                                 pred_old=o["pred"], pred_new=n["pred"], cov_old=o["coverage"], cov_new=n["coverage"]))
        if k % 10 == 0 or k == len(shifts):
            print(f"  scored {k}/{len(shifts)} tiles", flush=True)
    write_csv(out / "buildings.csv", rows)

    summary = {}
    for m in sessions:
        for scope in ("all", "test"):
            sel = [r for r in rows if r["model"] == m and r["cov_old"] == 1.0 and r["cov_new"] == 1.0
                   and (scope == "all" or r["split"] == "test")]
            by_scene = collections.defaultdict(list)
            for r in sel:
                by_scene[r["scene"]].append(r)
            f = lambda rs, key: rates([dict(gt=r["gt"], pred=r[key]) for r in rs])
            summary[f"{m}/{scope}"] = dict(
                old=f(sel, "pred_old"), new=f(sel, "pred_new"),
                changed_verdicts=sum(r["pred_old"] != r["pred_new"] for r in sel),
                per_scene={sc: dict(old=f(rs, "pred_old"), new=f(rs, "pred_new")) for sc, rs in sorted(by_scene.items())})
    (out / "summary.json").write_text(json.dumps(summary, indent=1))
    for key, v in summary.items():
        if key.endswith("/all"):
            print(f"{key}: FA {v['old']['false_alarm_rate']:.3%} -> {v['new']['false_alarm_rate']:.3%}, "
                  f"recall {v['old']['recall']:.3f} -> {v['new']['recall']:.3f}, "
                  f"{v['changed_verdicts']} verdicts changed (fully covered buildings only)")
    gain = np.mean([float(s["new_ncc_same_box"]) > float(s["old_ncc_same_box"]) for s in shifts]) if shifts else 0
    print(f"same-box NCC improved on {gain:.0%} of {len(shifts)} tiles; see {out}")


if __name__ == "__main__":
    main()
