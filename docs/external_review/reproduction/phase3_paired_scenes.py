"""Phase 3: same tile, different post-event acquisition. Does the false-alarm rate change with the image?

For every tile, the published pipeline used one Maxar scene (the first candidate). The Maxar catalogue lists other
scenes (other angles, other days) that also contain the tile. This script scores the released models on the tile with the
chosen scene AND with each alternative scene, so building footprints, labels and the pre-event image are identical and
only the post-event acquisition changes.

Both versions are registered the same way (own shift estimate, +/-60 px search, no neighbour consensus), so registration
policy does not differ between them. Nothing is written to disk except result rows (crops are held in memory).

    python phase3_paired_scenes.py --repo ~/quake-damage-tr --data ~/quake_work/pkg \
        --raw ~/quake_work/data/interim/post_raw --cands ~/quake_work/data/interim/tile_to_maxar_post_top30.csv \
        --models ~/quake-damage-tr/models --out phase3 --workers 12

Limits: alternative scenes differ in date (damage visible, snow, aftershocks), so this isolates angle/sensor only as far as
date is held constant; the labels come from a different source and date than any of these images.
"""
from __future__ import annotations

import argparse
import collections
import json
import multiprocessing
from pathlib import Path

import numpy as np
import rasterio
from rasterio.enums import Resampling
from rasterio.vrt import WarpedVRT

from common import MODEL_FILES, add_repo_to_path, building_rows, make_session, probabilities, read_csv, read_ref, read_rgb, write_csv

CAND = None


def fetch_crop(pre_path: Path, href: str):
    with rasterio.open(pre_path) as pre:
        with rasterio.open(href) as post, WarpedVRT(post, crs=pre.crs, transform=pre.transform, width=pre.width,
                                                    height=pre.height, resampling=Resampling.bilinear, nodata=0) as vrt:
            return vrt.read(indexes=[1, 2, 3])


def register(pre: np.ndarray, raw: np.ndarray, max_shift: int):
    from quakedmg.registration import apply_shift, ncc_shift_search
    est = ncc_shift_search(pre, raw, max_shift=max_shift)
    aligned = np.clip(apply_shift(raw, est.shift), 0, 255).astype(np.uint8)
    return aligned.transpose(1, 2, 0)[:, :, :3], dict(dy=est.shift[0], dx=est.shift[1], ncc=est.ncc,
                                                      ambiguity=est.ambiguity, reliable=bool(est.reliable))


def work(job):
    tile, pre_path, chosen_raw, chosen_id, alts, max_shift = job
    try:
        with rasterio.open(pre_path) as s:
            pre = s.read()
        out = {}
        with rasterio.open(chosen_raw) as s:
            raw = s.read()
        out[chosen_id] = register(pre, raw, max_shift) + ({"fetch": "disk"},)
        for cid, href in alts:
            try:
                crop = fetch_crop(pre_path, href)
            except Exception as exc:                       # network failure: skip this alternative
                out[cid] = (None, None, {"fetch": f"error: {exc}"}); continue
            if float((crop.max(0) > 0).mean()) < 0.9:
                out[cid] = (None, None, {"fetch": "coverage < 0.9"}); continue
            out[cid] = register(pre, crop, max_shift) + ({"fetch": "ok"},)
        return tile, out
    except Exception as exc:
        return tile, {"error": str(exc)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--repo", required=True); ap.add_argument("--data", required=True)
    ap.add_argument("--raw", required=True); ap.add_argument("--cands", required=True)
    ap.add_argument("--models", required=True); ap.add_argument("--out", default="phase3")
    ap.add_argument("--max-shift", type=int, default=60); ap.add_argument("--workers", type=int, default=12)
    ap.add_argument("--limit", type=int, default=None); ap.add_argument("--provider", default="auto")
    ap.add_argument("--model-spec", nargs="*", help="name=path.pt or name=path.onnx; default: the three released models in --models")
    a = ap.parse_args()
    add_repo_to_path(a.repo)
    data, out = Path(a.data), Path(a.out)
    tiles = {r["tile"]: r for r in read_csv(Path(a.repo) / "results/split/tiles.csv")}
    split = {r["tile"]: r["split"] for r in read_csv(Path(a.repo) / "results/split/turkey_split.csv")}
    cands = collections.defaultdict(list)
    for r in read_csv(Path(a.cands)):
        cands[r["tile"]].append(r)
    done = set()
    res_path = out / "pairs.csv"
    done_path = out / "done_tiles.txt"      # a tile is listed here only after all of its rows are written
    if done_path.exists():
        done = set(done_path.read_text().split())
    if res_path.exists():        # a run that stopped inside a tile leaves partial rows. Drop them, the tile is done again below.
        keep = [r for r in read_csv(res_path) if r["tile"] in done]
        if len(keep) != len(read_csv(res_path)):
            import csv as _csv
            with open(res_path, "w", newline="", encoding="utf-8") as _f:
                _w = _csv.DictWriter(_f, fieldnames=list(read_csv(res_path)[0]))
                _w.writeheader(); _w.writerows(keep)
    jobs = []
    for t in sorted(tiles):
        chosen = tiles[t]["catalog_id"]
        alts = [(c["catalog_id"], c["href"]) for c in cands[t] if c["catalog_id"] != chosen]
        if alts and t not in done:
            jobs.append((t, data / "pre" / f"{t}_pre_disaster.tif", Path(a.raw) / f"{t}_post_raw.tif", chosen, alts, a.max_shift))
    jobs = jobs[: a.limit]
    print(f"{len(jobs)} tiles with at least one alternative scene ({len(done)} already done)", flush=True)
    out.mkdir(parents=True, exist_ok=True)
    fields = ["tile", "split", "model", "scene_a", "scene_b", "building", "gt", "area_px", "pred_a", "pred_b", "pd_a", "pd_b",
              "pb_a", "pb_b", "cov_a", "cov_b", "rel_a", "rel_b", "dx_a", "dy_a", "dx_b", "dy_b"]
    import csv
    new = not res_path.exists()
    f = open(res_path, "a", newline="", encoding="utf-8")
    w = csv.DictWriter(f, fieldnames=fields)
    if new:
        w.writeheader()
    with multiprocessing.Pool(a.workers) as pool:
        spec = dict(x.split("=", 1) for x in a.model_spec) if a.model_spec else {m: str(Path(a.models) / f"{m}.onnx") for m in MODEL_FILES}
        sessions = {m: make_session(Path(p), a.provider) for m, p in spec.items()}
        for k, (tile, res) in enumerate(pool.imap_unordered(work, jobs, chunksize=1), 1):
            if "error" in res:
                print("  error", tile, res["error"], flush=True); continue
            pre = read_rgb(data / "pre" / f"{tile}_pre_disaster.tif"); ref = read_ref(data / "target" / f"{tile}_building_damage.tif")
            chosen = tiles[tile]["catalog_id"]
            if res[chosen][0] is None:
                continue
            preds = {}
            for cid, (img, info, _) in res.items():
                if img is None:
                    continue
                valid = img.max(2) > 0
                for m, s in sessions.items():
                    preds[(cid, m)] = building_rows(ref, probabilities(s, pre, img), valid)
            for cid, (img, info, _) in res.items():
                if img is None or cid == chosen:
                    continue
                for m in sessions:
                    for ra, rb in zip(preds[(chosen, m)], preds[(cid, m)]):
                        w.writerow(dict(tile=tile, split=split[tile], model=m, scene_a=chosen, scene_b=cid, building=ra["building"],
                                        gt=ra["gt"], area_px=ra["area_px"], pred_a=ra["pred"], pred_b=rb["pred"],
                                        pd_a=ra["p_destroyed"], pd_b=rb["p_destroyed"], pb_a=ra["p_building"], pb_b=rb["p_building"],
                                        cov_a=ra["coverage"], cov_b=rb["coverage"], rel_a=res[chosen][1]["reliable"], rel_b=info["reliable"],
                                        dx_a=res[chosen][1]["dx"], dy_a=res[chosen][1]["dy"], dx_b=info["dx"], dy_b=info["dy"]))
            f.flush()
            with open(done_path, "a") as dp:
                dp.write(tile + "\n")
            if k % 10 == 0 or k == len(jobs):
                print(f"  {k}/{len(jobs)} tiles", flush=True)
    f.close()
    summarize(out)


def rates(rows, key):
    i = [r for r in rows if r["gt"] == "0"]; d = [r for r in rows if r["gt"] == "2"]
    return (sum(r[key] == "2" for r in i) / len(i) if i else float("nan"), sum(r[key] == "2" for r in d) / len(d) if d else float("nan"), len(i), len(d))


def summarize(out: Path):
    import random
    rows = read_csv(out / "pairs.csv")
    lab = {}
    labels = next((p for p in (Path(__file__).resolve().parent / "scene_labels.csv", out.parent / "scene_labels.csv") if p.exists()), None)
    for r in read_csv(labels) if labels else []:
        lab[r["catalog_id"]] = r["label"]
    groups = collections.defaultdict(list)
    for r in rows:
        if float(r["cov_a"]) == 1.0 and float(r["cov_b"]) == 1.0:
            groups[(r["model"], r["scene_a"], r["scene_b"], r["split"])].append(r)
    summ = []
    for (m, a, b, sp), rs in sorted(groups.items()):
        fa_a, rc_a, ni, nd = rates(rs, "pred_a"); fa_b, rc_b, _, _ = rates(rs, "pred_b")
        per = collections.defaultdict(lambda: [0, 0, 0])
        for r in rs:
            if r["gt"] == "0":
                t = per[r["tile"]]; t[0] += 1; t[1] += r["pred_a"] == "2"; t[2] += r["pred_b"] == "2"
        ts = list(per); random.seed(0); diffs = []
        for _ in range(1000):
            s = [per[random.choice(ts)] for _ in ts]; n = sum(x[0] for x in s)
            if n:
                diffs.append((sum(x[2] for x in s) - sum(x[1] for x in s)) / n)
        diffs.sort()
        summ.append(dict(model=m, split=sp, scene_a=a, label_a=lab.get(a, ""), scene_b=b, label_b=lab.get(b, ""), tiles=len(ts),
                         intact=ni, destroyed=nd, fa_a=fa_a, fa_b=fa_b, fa_change_lo=diffs[25] if diffs else "", fa_change_hi=diffs[974] if diffs else "",
                         recall_a=rc_a, recall_b=rc_b))
    write_csv(out / "summary.csv", summ)
    for s in summ:
        if s["intact"] >= 300:
            print(f"{s['model'][:6]} {s['split']:4s} {s['label_a']:>14s} -> {s['label_b']:<14s} tiles {s['tiles']:3d} intact {s['intact']:5d} "
                  f"FA {s['fa_a']:.3f}->{s['fa_b']:.3f} [{s['fa_change_lo']:+.3f},{s['fa_change_hi']:+.3f}] recall {s['recall_a']:.2f}->{s['recall_b']:.2f} (n_des {s['destroyed']})")


if __name__ == "__main__":
    main()
