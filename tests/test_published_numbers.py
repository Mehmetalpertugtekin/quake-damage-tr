"""The numbers quoted in README.md and MODEL_CARD.md must follow from the per-building tables in results/.

Each test recomputes a figure from the saved predictions (no model is run) and checks that the
documents quote it, so a document edited by hand or a table regenerated without updating the
documents fails CI instead of drifting silently.
"""
import csv
import importlib.util
import json
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
RES = ROOT / "results"
DOCS = {name: (ROOT / name).read_text(encoding="utf-8") for name in ("README.md", "MODEL_CARD.md")}

_spec = importlib.util.spec_from_file_location("coverage_sensitivity", ROOT / "scripts" / "coverage_sensitivity.py")
cs = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(cs)


def rows(path):
    with open(path, encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def pct(x):
    return f"{100 * x:.1f}%"


def mean_sd(values):
    """Mean and population SD, as reported (n = 3 draws)."""
    m = sum(values) / len(values)
    return m, (sum((v - m) ** 2 for v in values) / len(values)) ** 0.5


def quoted(text, *docs):
    for name in docs or DOCS:
        assert text in DOCS[name], f"{name} should quote {text!r}"


@pytest.fixture(scope="module")
def sensitivity():
    return cs.compute(ROOT)


@pytest.fixture(scope="module")
def zero_shot():
    t = [r for r in rows(RES / "d1_siamese_r34" / "turkey_buildings.csv") if r["split"] == "test"]
    return cs.scores((int(r["gt"]), int(r["pred"])) for r in t)


@pytest.fixture(scope="module")
def k200_full():
    return [cs.scores((int(r["gt"]), int(r["pred"])) for r in rows(RES / "d3_finetune" / f"buildings_k200_full_s{s}.csv"))
            for s in range(3)]


def test_saved_sensitivity_summary_is_current(sensitivity):
    saved = json.loads((RES / "coverage_sensitivity" / "summary.json").read_text(encoding="utf-8"))
    assert saved == sensitivity, "rerun scripts/coverage_sensitivity.py"


def test_d3_tables_reproduce_the_run_table():
    """Every fine-tuning run's building scores in results.csv follow from its per-building table."""
    for r in rows(RES / "d3_finetune" / "results.csv"):
        if r["mode"] == "zero-shot":
            continue
        s = cs.scores((int(b["gt"]), int(b["pred"]))
                      for b in rows(RES / "d3_finetune" / f"buildings_k{r['k']}_{r['mode']}_s{r['seed']}.csv"))
        for ours, theirs in (("destroyed_recall", "bld_recall_destroyed"), ("destroyed_precision", "bld_precision_destroyed"),
                             ("false_alarm_rate", "false_alarm_rate"), ("damage_f1", "bld_f1_dmg")):
            assert s[ours] == pytest.approx(float(r[theirs]), abs=5e-5), (r["k"], r["mode"], r["seed"], ours)


def test_test_half_size(zero_shot, sensitivity):
    assert zero_shot["buildings"] == sensitivity["test_buildings"] == 38951
    quoted("38,951")
    quoted(f"{zero_shot['destroyed']} of 38,951", "MODEL_CARD.md")
    quoted(f"{sensitivity['no_post_image']:,} test buildings")


def test_split_file_matches_the_experiments():
    split = {r["tile"]: r["split"] for r in rows(RES / "split" / "turkey_split.csv")}
    used = {r["tile"]: r["split"] for r in rows(RES / "d1_siamese_r34" / "turkey_buildings.csv")}
    assert all(split[t] == s for t, s in used.items())
    assert sum(s == "test" for s in split.values()) == 580
    quoted("580 tiles")


def test_zero_shot_headline(zero_shot):
    quoted(pct(zero_shot["false_alarm_rate"]))
    quoted(f"{zero_shot['destroyed_precision']:.3f}", "README.md")
    quoted(f"{zero_shot['destroyed_recall']:.2f} to", "README.md")


def test_fine_tuned_headline(k200_full):
    fa, fa_sd = mean_sd([s["false_alarm_rate"] for s in k200_full])
    quoted(f"{100 * fa:.1f} ± {100 * fa_sd:.1f}%")
    recall, _ = mean_sd([s["destroyed_recall"] for s in k200_full])
    f1, _ = mean_sd([s["damage_f1"] for s in k200_full])
    quoted(f"to {recall:.2f}")
    quoted(f"→ {f1:.3f}", "README.md")


def test_coverage_sensitivity_in_readme(sensitivity):
    d2 = sensitivity["models"]["D2 zero-shot (xBD model)"]
    d3 = sensitivity["models"]["D3 k=200 full (mean of 3 draws)"]
    quoted(f"{pct(d2['all']['false_alarm_rate'])} → {pct(d2['covered_only']['false_alarm_rate'])}", "README.md")
    quoted(f"{pct(d3['all']['false_alarm_rate'])} → {pct(d3['covered_only']['false_alarm_rate'])}", "README.md")
    quoted(f"{d2['all']['destroyed_recall']:.2f} → {d2['covered_only']['destroyed_recall']:.2f}", "README.md")
    quoted(f"{d3['all']['destroyed_recall']:.2f} → {d3['covered_only']['destroyed_recall']:.2f}", "README.md")
