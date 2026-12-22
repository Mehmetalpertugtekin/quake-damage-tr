"""Building scores per post-event scene, without the largest scene, and with scenes as the bootstrap unit.

The test half has 580 tiles but only 7 post-event scenes, and one of them holds 340 of the 501 destroyed
buildings. This script recomputes, from the saved per-building tables (no model is run):
  - false alarms and destroyed recall per scene, for D2 (zero-shot), D3 (k = 200, full, mean of 3 draws) and D4;
  - the same scores without that scene, and their mean over the scenes;
  - the change D3 - D2 and D4 - D2 with an interval that resamples scenes instead of tiles. All 7^7 resamples
    are enumerated, so there is no random seed. With 7 scenes it is a sensitivity range, not a calibrated CI;
  - how many tiles have a registration shift at the limit of the search window.

    python scripts/scene_sensitivity.py [repository root]
"""
import collections
import itertools
import json
import math
import statistics
import sys
from pathlib import Path

from coverage_sensitivity import rows

LIMIT_PX = 32.0        # the refined search reaches 32.5 px


def interval(per_scene, lo=0.025, hi=0.975):
    """Quantiles of sum(num) / sum(den) over all resamples of the scenes; per_scene = [(num, den), ...]."""
    n, dist = len(per_scene), []
    for combo in itertools.combinations_with_replacement(range(n), n):
        num = sum(per_scene[i][0] for i in combo); den = sum(per_scene[i][1] for i in combo)
        weight = math.factorial(n)
        for c in collections.Counter(combo).values():
            weight //= math.factorial(c)
        if den:
            dist.append((num / den, weight))
    dist.sort()
    total, cum, out = sum(w for _, w in dist), 0, []
    targets = [lo * total, hi * total]
    for value, w in dist:
        cum += w
        while targets and cum >= targets[0]:
            out.append(round(value, 4)); targets.pop(0)
    return out


def compute(root):
    res = Path(root) / "results"
    tiles = {r["tile"]: r for r in rows(res / "split" / "tiles.csv")}
    split = {r["tile"]: r["split"] for r in rows(res / "split" / "turkey_split.csv")}
    d1 = [r for r in rows(res / "d1_siamese_r34" / "turkey_buildings.csv") if r["split"] == "test"]
    d4 = [r for r in rows(res / "d4_minor_intact" / "turkey_buildings.csv") if r["split"] == "test"]
    d3 = [rows(res / "d3_finetune" / f"buildings_k200_full_s{s}.csv") for s in range(3)]
    key = [(r["tile"], r["gt"], r["area_px"]) for r in d1]
    for t in [d4, *d3]:
        if [(r["tile"], r["gt"], r["area_px"]) for r in t] != key:
            raise ValueError("the per-building tables do not list the same buildings")
    models = {"D2": [d1], "D3": d3, "D4": [d4]}

    # per scene: number of intact / destroyed buildings and how many of them each model calls destroyed
    size = collections.defaultdict(lambda: {"0": 0, "1": 0, "2": 0})
    hits = {m: collections.defaultdict(lambda: {"0": 0.0, "1": 0.0, "2": 0.0}) for m in models}
    for i, r in enumerate(d1):
        scene = tiles[r["tile"]]["catalog_id"]
        size[scene][r["gt"]] += 1
        for m, runs in models.items():
            hits[m][scene][r["gt"]] += sum(t[i]["pred"] == "2" for t in runs) / len(runs)
    angle = {s: statistics.median(float(t["off_nadir"]) for t in tiles.values() if t["catalog_id"] == s) for s in size}
    order = sorted(size, key=angle.get)
    largest = max(order, key=lambda s: size[s]["2"])

    def pooled(m, scenes):
        return dict(false_alarm_rate=round(sum(hits[m][s]["0"] for s in scenes) / sum(size[s]["0"] for s in scenes), 4),
                    destroyed_recall=round(sum(hits[m][s]["2"] for s in scenes) / sum(size[s]["2"] for s in scenes), 4))

    def change(m, cls):
        per = [(hits[m][s][cls] - hits["D2"][s][cls], size[s][cls]) for s in order]
        return dict(difference=round(sum(a for a, _ in per) / sum(b for _, b in per), 4), scene_interval=interval(per))

    per_scene = {s: dict(off_nadir=round(angle[s], 1), intact=size[s]["0"], destroyed=size[s]["2"],
                         **{m: pooled(m, [s]) for m in models}) for s in order}
    at_limit = [t for t, r in tiles.items() if max(abs(float(r["dy"])), abs(float(r["dx"]))) >= LIMIT_PX]
    return dict(
        test_scenes=len(order), largest_scene=largest, per_scene=per_scene,
        all_scenes={m: pooled(m, order) for m in models},
        without_largest_scene={m: pooled(m, [s for s in order if s != largest]) for m in models},
        mean_over_scenes_false_alarm_rate={
            m: round(statistics.mean(per_scene[s][m]["false_alarm_rate"] for s in order), 4) for m in models},
        change_from_zero_shot={m: dict(false_alarm_rate=change(m, "0"), destroyed_recall=change(m, "2"))
                               for m in ("D3", "D4")},
        registration_at_search_limit=dict(tiles=len(at_limit), test_tiles=sum(split[t] == "test" for t in at_limit),
                                          in_largest_scene=sum(tiles[t]["catalog_id"] == largest for t in at_limit)))


def main():
    root = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(__file__).resolve().parents[1]
    out = compute(root)
    folder = root / "results" / "scene_sensitivity"
    folder.mkdir(parents=True, exist_ok=True)
    text = json.dumps(out, indent=1, ensure_ascii=False)
    (folder / "summary.json").write_text(text, encoding="utf-8", newline="\n")
    print(text)


if __name__ == "__main__":
    main()
