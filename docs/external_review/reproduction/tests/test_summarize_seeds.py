"""The seed summary reproduces the numbers of the review from the committed result tables."""
import math
from pathlib import Path

import summarize_seeds as ss

RUN3 = Path(__file__).resolve().parents[1] / "results" / "results_run3"


def test_d1_and_d4_ranges():
    d1 = ss.find_runs(str(RUN3), "d1", "10300500D9F8")
    d4 = ss.find_runs(str(RUN3), "d4", "10300500D9F8")
    assert sorted(d1) == [42, 43, 44, 45, 46] and sorted(d4) == [42, 43, 44, 45]
    fa1 = [r["fa"] for r in d1.values()]
    assert math.isclose(min(fa1), 0.203, abs_tol=0.0006) and math.isclose(max(fa1), 0.329, abs_tol=0.0006)
    assert math.isclose(sum(fa1) / 5, 0.2604, abs_tol=0.0006)
    assert math.isclose(sum(r["fa"] for r in d4.values()) / 4, 0.3563, abs_tol=0.0006)


def test_exact_tests_match_the_review():
    d1 = ss.find_runs(str(RUN3), "d1", "10300500D9F8"); d4 = ss.find_runs(str(RUN3), "d4", "10300500D9F8")
    p1, p2, count, total = ss.pooled_test([r["fa"] for r in d1.values()], [r["fa"] for r in d4.values()])
    assert (count, total) == (9, 126) and math.isclose(p2, 9 / 126) and math.isclose(p1, 5 / 126)
    diffs = [d4[s]["fa"] - d1[s]["fa"] for s in (42, 43, 44, 45)]
    p, count, total = ss.paired_test(diffs)
    assert (count, total) == (4, 16) and math.isclose(p, 0.25)


def test_paired_test_of_identical_runs_is_one():
    p, count, total = ss.paired_test([0.0, 0.0, 0.0])
    assert p == 1.0 and count == total == 8
