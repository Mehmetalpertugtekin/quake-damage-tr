"""Sensitivity check: building scores with and without the test buildings that have no post-event image.

1,971 of the 38,951 test buildings lie mostly outside the post-event image or in its zero-filled border
(their change features are NaN in results/rule_baseline/building_features.csv). The main results score
them as the model sees them, the rule baseline calls them intact and the alignment ablation leaves them
out. This script scores every model both ways on the same buildings, from the saved per-building tables,
so no model is re-run.

    python scripts/coverage_sensitivity.py            # writes results/coverage_sensitivity/summary.json

Per-building tables are matched row by row; tile, reference class and footprint area are checked.
"""
import csv
import json
import math
import sys
from pathlib import Path


def rows(path):
    with open(path, encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def scores(pairs):
    """pairs: (reference, prediction) with 0 intact, 1 damaged, 2 destroyed -> building-level scores."""
    cm = [[0] * 3 for _ in range(3)]
    for g, p in pairs:
        cm[g][p] += 1
    f1s = []
    for i in range(3):
        tp = cm[i][i]; fp = sum(cm[r][i] for r in range(3)) - tp; fn = sum(cm[i]) - tp
        f1s.append(2 * tp / (2 * tp + fp + fn) if tp else 0.0)
    intact, destroyed = sum(cm[0]), sum(cm[2])
    called = sum(cm[r][2] for r in range(3))
    return dict(buildings=sum(map(sum, cm)), intact=intact, destroyed=destroyed,
                false_alarm_rate=round(cm[0][2] / intact, 4),
                destroyed_recall=round(cm[2][2] / destroyed, 4),
                destroyed_precision=round(cm[2][2] / called, 4) if called else 0.0,
                damage_f1=round(0.0 if min(f1s) == 0 else 3 / sum(1 / x for x in f1s), 4))


def compute(root):
    """Scores every model on all test buildings and on the covered ones only; returns the summary dict."""
    res = Path(root) / "results"
    feats = rows(res / "rule_baseline" / "building_features.csv")
    no_cov = [r["diff"] == "nan" or math.isnan(float(r["diff"])) for r in feats]
    test_idx = [i for i, r in enumerate(feats) if r["split"] == "test"]

    def check(table, idx_map, name):
        for k, r in enumerate(table):
            f = feats[idx_map[k]]
            if (r["tile"], int(r["gt"]), int(r["area_px"])) != (f["tile"], int(f["gt"]), int(f["area_px"])):
                raise ValueError(f"{name}: row {k} does not match building_features.csv")

    def both_ways(pred_of):
        all_ = scores((int(feats[i]["gt"]), pred_of(i)) for i in test_idx)
        covered = scores((int(feats[i]["gt"]), pred_of(i)) for i in test_idx if not no_cov[i])
        return dict(all=all_, covered_only=covered)

    out = dict(test_buildings=len(test_idx), no_post_image=sum(no_cov[i] for i in test_idx),
               no_post_image_destroyed=sum(no_cov[i] and feats[i]["gt"] == "2" for i in test_idx),
               no_post_image_intact=sum(no_cov[i] and feats[i]["gt"] == "0" for i in test_idx), models={})

    for name, folder in (("D2 zero-shot (xBD model)", "d1_siamese_r34"),
                         ("D4 minor damage as intact", "d4_minor_intact")):
        t = rows(res / folder / "turkey_buildings.csv")
        check(t, list(range(len(t))), name)
        out["models"][name] = both_ways(lambda i, t=t: int(t[i]["pred"]))

    for mode in ("full", "frozen"):
        runs = []
        for s in range(3):
            t = rows(res / "d3_finetune" / f"buildings_k200_{mode}_s{s}.csv")
            check(t, test_idx, f"D3 {mode} s{s}")
            pred = {test_idx[k]: int(r["pred"]) for k, r in enumerate(t)}
            runs.append(both_ways(lambda i, pred=pred: pred[i]))
        out["models"][f"D3 k=200 {mode} (mean of 3 draws)"] = {
            side: {k: round(sum(r[side][k] for r in runs) / 3, 4) for k in runs[0][side]}
            for side in ("all", "covered_only")}

    out["rule_baseline_note"] = ("results/rule_baseline/results.json scores the rules on all test buildings and calls "
                                 "buildings without a post-event image intact")
    return out


def main():
    root = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(__file__).resolve().parents[1]
    out = compute(root)
    folder = root / "results" / "coverage_sensitivity"
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "summary.json").write_text(json.dumps(out, indent=1, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(out, indent=1, ensure_ascii=False))


if __name__ == "__main__":
    main()
