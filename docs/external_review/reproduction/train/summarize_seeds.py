"""Summarize zero-shot runs of several seeds. It reads only the small summary files, so it needs no GPU.

    python summarize_seeds.py --dir DIR [--arms d1 d4] [--oblique-scene 10300500D9F8] [--csv out.csv]

It expects the files `zeroshot_<arm>_s<seed>_summary.csv` that `run_experiments.py zeroshot --tag <arm>_s<seed>` writes.
For each arm it prints the false alarm rate and recall of each seed, the mean and the range.
For two arms it also prints two exact tests on the difference of the mean false alarm rate:
the pooled test (all runs are exchangeable under the null) and the paired test (runs with the same seed are a pair).
Both tests assume that the runs are a random sample of all possible runs. Neither test shows that two arms are equal.
"""
from __future__ import annotations

import argparse
import csv
import glob
import itertools
import os
import re
import statistics


def read_run(path, oblique="10300500D9F8"):
    """False alarm rate and recall of the test half, pooled over buildings. Also the false alarm rate of one scene."""
    n_int = fa = n_des = tp = 0
    scene_fa = float("nan")
    with open(path, newline="") as f:
        for r in csv.DictReader(f):
            if r["split"] != "test":
                continue
            i, d = int(r["intact"]), int(r["destroyed"])
            rate = float(r["false_alarm_rate"])
            rec = 0.0 if r["recall"] in ("", "nan") else float(r["recall"])
            n_int += i; fa += rate * i; n_des += d; tp += rec * d
            if r["scene"].startswith(oblique):
                scene_fa = rate
    return dict(fa=fa / n_int, recall=tp / n_des, scene_fa=scene_fa, intact=n_int, destroyed=n_des)


def find_runs(folder, arm, oblique):
    runs = {}
    for p in sorted(glob.glob(os.path.join(folder, f"zeroshot_{arm}_s*_summary.csv"))):
        m = re.search(rf"zeroshot_{re.escape(arm)}_s(\d+)_summary\.csv$", p)
        if m:
            runs[int(m.group(1))] = read_run(p, oblique)
    return runs


def pooled_test(a, b):
    """Exact permutation test on the difference of means (b minus a). Returns (one-sided p, two-sided p, count, total)."""
    x = list(a) + list(b)
    n, k = len(x), len(b)
    obs = statistics.mean(b) - statistics.mean(a)
    ge = both = tot = 0
    for idx in itertools.combinations(range(n), k):
        sel = set(idx)
        gb = [x[i] for i in sel]; ga = [x[i] for i in range(n) if i not in sel]
        diff = statistics.mean(gb) - statistics.mean(ga)
        tot += 1
        ge += diff >= obs - 1e-12
        both += abs(diff) >= abs(obs) - 1e-12
    return ge / tot, both / tot, both, tot


def paired_test(diffs):
    """Exact sign-flip test on paired differences. Returns (two-sided p, count, total)."""
    obs = abs(statistics.mean(diffs))
    cnt = tot = 0
    for signs in itertools.product((1, -1), repeat=len(diffs)):
        tot += 1
        cnt += abs(statistics.mean(s * d for s, d in zip(signs, diffs))) >= obs - 1e-12
    return cnt / tot, cnt, tot


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dir", required=True); ap.add_argument("--arms", nargs="+", default=["d1", "d4"])
    ap.add_argument("--oblique-scene", default="10300500D9F8"); ap.add_argument("--csv", default=None)
    a = ap.parse_args()
    table, out_rows = {}, []
    for arm in a.arms:
        runs = find_runs(a.dir, arm, a.oblique_scene)
        table[arm] = runs
        print(f"\n{arm.upper()}: {len(runs)} runs, zero-shot, test half")
        for s, r in runs.items():
            print(f"  seed {s}: false alarms {r['fa']:.3f}  recall {r['recall']:.3f}  oblique scene false alarms {r['scene_fa']:.3f}")
            out_rows.append(dict(arm=arm, seed=s, **r))
        if runs:
            fas = [r["fa"] for r in runs.values()]; rcs = [r["recall"] for r in runs.values()]
            print(f"  false alarms: mean {statistics.mean(fas):.3f}, range [{min(fas):.3f}, {max(fas):.3f}]")
            print(f"  recall: mean {statistics.mean(rcs):.3f}, range [{min(rcs):.3f}, {max(rcs):.3f}]")
    if len(a.arms) == 2 and all(table[x] for x in a.arms):
        x, y = a.arms
        fx = [r["fa"] for r in table[x].values()]; fy = [r["fa"] for r in table[y].values()]
        p1, p2, c, t = pooled_test(fx, fy)
        print(f"\n{y.upper()} minus {x.upper()}, false alarms: {statistics.mean(fy) - statistics.mean(fx):+.3f}")
        print(f"  pooled test ({len(fx)} against {len(fy)} runs): one-sided p = {p1:.3f}, two-sided p = {c}/{t} = {p2:.3f}")
        shared = sorted(set(table[x]) & set(table[y]))
        if len(shared) >= 2:
            d = [table[y][s]["fa"] - table[x][s]["fa"] for s in shared]
            pp, c2, t2 = paired_test(d)
            print(f"  paired test ({len(shared)} shared seeds, mean {statistics.mean(d):+.3f}): two-sided p = {c2}/{t2} = {pp:.3f}")
        print("  Both tests assume that the runs are a random sample. They do not show that the arms are equal.")
    if a.csv and out_rows:
        with open(a.csv, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(out_rows[0])); w.writeheader(); w.writerows(out_rows)


if __name__ == "__main__":
    main()
