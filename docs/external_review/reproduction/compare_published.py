"""Compare rescore_onnx.py output with the per-building tables published in the repo.

    python compare_published.py --repo ~/quake-damage-tr --rescore rescore --out compare

Checks, per model: (1) the reference buildings are the same (count, gt class, area) tile by tile, which
verifies that the rebuilt label rasters and components equal the author's; (2) agreement of the verdicts;
(3) headline rates on the test half and per scene, recomputed from the published table and from the rebuilt
run side by side. Exit status 0 only if the buildings match and verdict agreement is at least --min-agreement.
"""
from __future__ import annotations

import argparse
import collections
import glob
import json
from pathlib import Path

from common import MODEL_FILES, rates, read_csv, write_csv


def load_predictions(rescore: Path, model: str) -> dict[str, list[dict]]:
    by_tile = collections.defaultdict(list)
    for f in sorted(glob.glob(str(rescore / f"predictions_{model}.shard*.csv"))):
        for r in read_csv(Path(f)):
            by_tile[r["tile"]].append(r)
    for rows in by_tile.values():
        rows.sort(key=lambda r: int(r["building"]))
    return by_tile


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--repo", required=True)
    ap.add_argument("--rescore", default="rescore")
    ap.add_argument("--out", default="compare")
    ap.add_argument("--min-agreement", type=float, default=0.99)
    a = ap.parse_args()
    repo, out = Path(a.repo), Path(a.out)
    tiles = {r["tile"]: r for r in read_csv(repo / "results/split/tiles.csv")}
    split = {r["tile"]: r["split"] for r in read_csv(repo / "results/split/turkey_split.csv")}
    ok_all, summary = True, {}
    for model, (table, col) in MODEL_FILES.items():
        mine = load_predictions(Path(a.rescore), model)
        if not mine:
            print(f"{model}: no rebuilt predictions found. This is a failure."); ok_all = False; continue
        pub = collections.defaultdict(list)
        for r in read_csv(repo / table):
            pub[r["tile"]].append(r)
        n_tiles = n_bld = same_geom = agree = 0
        gt_bad, count_bad, diffs = [], [], []
        mine_rows, pub_rows = [], []
        for tile, rows in mine.items():
            p = pub.get(tile, [])
            n_tiles += 1
            if len(p) != len(rows):
                count_bad.append((tile, len(rows), len(p))); continue
            for q, r in zip(p, rows):
                n_bld += 1
                if int(q["gt"]) == int(r["gt"]) and int(q["area_px"]) == int(r["area_px"]):
                    same_geom += 1
                else:
                    gt_bad.append(tile)
                if int(q[col]) == int(r["pred"]):
                    agree += 1
                else:
                    diffs.append(dict(tile=tile, building=r["building"], published=q[col], rebuilt=r["pred"],
                                      p_destroyed=r["p_destroyed"], coverage=r.get("coverage", "")))
                pub_rows.append(dict(tile=tile, gt=q["gt"], pred=q[col]))
                mine_rows.append(dict(tile=tile, gt=r["gt"], pred=r["pred"]))
        agreement = agree / n_bld if n_bld else 0.0
        test = lambda rows: [r for r in rows if split.get(r["tile"]) == "test"]
        per_scene = {}
        for scene in sorted({t["catalog_id"] for t in tiles.values()}):
            sel = lambda rows: [r for r in test(rows) if tiles[r["tile"]]["catalog_id"] == scene]
            if sel(mine_rows):
                per_scene[scene] = dict(published=rates(sel(pub_rows)), rebuilt=rates(sel(mine_rows)))
        summary[model] = dict(tiles=n_tiles, buildings=n_bld, buildings_with_same_gt_and_area=same_geom,
                              tiles_with_different_building_count=len(count_bad), verdict_agreement=agreement,
                              test_published=rates(test(pub_rows)), test_rebuilt=rates(test(mine_rows)),
                              per_scene_test=per_scene)
        write_csv(out / f"disagreements_{model}.csv", diffs, ["tile", "building", "published", "rebuilt", "p_destroyed", "coverage"]) if diffs else None
        expected = sum(len(v) for v in pub.values())      # buildings in the published table of this model
        ok = (not count_bad) and n_bld == expected and same_geom == n_bld and agreement >= a.min_agreement
        ok_all &= ok
        t1, t2 = summary[model]["test_published"], summary[model]["test_rebuilt"]
        print(f"\n{model}: {n_tiles} tiles, {n_bld} of {expected} published buildings | same gt+area {same_geom / max(n_bld, 1):.4%} | "
              f"verdict agreement {agreement:.4%} ({len(diffs)} differ) | {'OK' if ok else 'CHECK'}")
        print(f"  test half published: FA {t1['false_alarm_rate']:.3%} recall {t1['recall']:.3f} precision {t1['precision']:.3f}")
        print(f"  test half rebuilt  : FA {t2['false_alarm_rate']:.3%} recall {t2['recall']:.3f} precision {t2['precision']:.3f}")
        if count_bad:
            print("  tiles with a different building count (first 5):", count_bad[:5])
    out.mkdir(parents=True, exist_ok=True)
    (out / "summary.json").write_text(json.dumps(summary, indent=1))
    print("\nwrote", out / "summary.json")
    raise SystemExit(0 if ok_all else 1)


if __name__ == "__main__":
    main()
