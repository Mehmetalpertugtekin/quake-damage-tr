from types import SimpleNamespace

import run_seeds as rs


def args(tmp_path):
    return SimpleNamespace(xbd="xbd", pkg="pkg", out=str(tmp_path), epochs=20, workers=8)


def test_jobs_run_seed_by_seed_so_both_arms_pair_up():
    assert rs.jobs_for(["d1", "d4"], [47, 48]) == [("d1", 47), ("d4", 47), ("d1", 48), ("d4", 48)]


def test_d4_counts_minor_damage_as_intact_and_d1_does_not(tmp_path):
    _, _, _, t1, _ = rs.commands_for(("d1", 47), args(tmp_path))
    _, _, _, t4, _ = rs.commands_for(("d4", 47), args(tmp_path))
    assert "--minor-to" not in t1 and t4[t4.index("--minor-to") + 1] == "intact"
    assert t1[t1.index("--seed") + 1] == "47"


def test_score_step_uses_the_best_checkpoint_and_the_summary_name_that_the_summary_script_reads(tmp_path):
    tag, run, summary, _, score = rs.commands_for(("d4", 48), args(tmp_path))
    assert tag == "d4_s48" and summary.name == "zeroshot_d4_s48_summary.csv"
    assert score[score.index("--ckpt") + 1] == str(run / "best.pt") and score[score.index("--tag") + 1] == tag


def test_finished_job_is_skipped(tmp_path):
    _, _, summary, _, _ = rs.commands_for(("d1", 47), args(tmp_path))
    summary.parent.mkdir(parents=True); summary.write_text("tag\n")
    msgs = []
    assert rs.run_job(("d1", 47), 0, args(tmp_path), msgs.append) is True and "skipped" in msgs[0]
