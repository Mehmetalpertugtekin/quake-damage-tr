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


def test_inputs_check_names_every_missing_folder(tmp_path, monkeypatch):
    monkeypatch.setenv("QD_REPO_RESULTS", str(tmp_path / "nowhere"))
    a = SimpleNamespace(xbd=str(tmp_path / "xbd"), pkg=str(tmp_path / "pkg"))
    problems = rs.check_inputs(a)
    assert len(problems) == 3 and "QD_REPO_RESULTS" in problems[0]
    (tmp_path / "nowhere/split").mkdir(parents=True); (tmp_path / "nowhere/split/tiles.csv").write_text("tile\n")
    (tmp_path / "xbd/train").mkdir(parents=True); (tmp_path / "pkg/pre").mkdir(parents=True)
    assert rs.check_inputs(a) == []


def test_stop_ends_the_running_job_and_starts_no_new_one(tmp_path, monkeypatch):
    import sys
    import threading
    import time
    sleeper = [sys.executable, "-c", "import time; time.sleep(60)"]
    monkeypatch.setattr(rs, "commands_for", lambda job, a: ("t", tmp_path / "run", tmp_path / "exp" / "s.csv", sleeper, sleeper))
    rs.STOP.clear(); msgs = []
    result = []
    t = threading.Thread(target=lambda: result.append(rs.run_job(("d1", 1), 0, args(tmp_path), msgs.append)))
    t.start()
    for _ in range(50):
        if rs.RUNNING:
            break
        time.sleep(0.1)
    rs.STOP.set()
    for p in list(rs.RUNNING):
        p.terminate()
    t.join(timeout=10)
    rs.STOP.clear()
    assert not t.is_alive() and result == [False] and any("stopped" in m for m in msgs)
