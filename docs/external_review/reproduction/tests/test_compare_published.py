"""compare_published.py must fail on empty, partial and wrong runs, and pass on a full match."""
import csv
import subprocess
import sys
from pathlib import Path

import pytest

KIT = Path(__file__).resolve().parents[1]
MODELS = {"d1_xbd_zero_shot": ("results/d1_siamese_r34/turkey_buildings.csv", "pred"),
          "d3_turkey_k200_full": ("results/calibration/buildings_k200_full.csv", "pred_vote"),
          "d4_minor_intact": ("results/d4_minor_intact/turkey_buildings.csv", "pred")}
BUILDINGS = [("t1", 1, 0, 0, 100), ("t1", 2, 2, 2, 200), ("t2", 1, 0, 2, 300), ("t2", 2, 2, 2, 400)]    # tile, building, gt, pred, area


def write(path, header, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="") as f:
        w = csv.writer(f); w.writerow(header); w.writerows(rows)


@pytest.fixture
def repo(tmp_path):
    r = tmp_path / "repo"
    write(r / "results/split/tiles.csv", ["tile", "catalog_id"], [("t1", "S1"), ("t2", "S1")])
    write(r / "results/split/turkey_split.csv", ["tile", "split"], [("t1", "test"), ("t2", "test")])
    for table, col in MODELS.values():
        write(r / table, ["tile", "building", "gt", col, "area_px"], [(t, b, g, p, a) for t, b, g, p, a in BUILDINGS])
    return r


def rescore(folder, models, rows=BUILDINGS, flip=None):
    for m in models:
        out = [(t, b, g, (2 - p if (t, b) == flip else p), a) for t, b, g, p, a in rows]
        write(folder / f"predictions_{m}.shard0of1.csv", ["tile", "building", "gt", "pred", "area_px", "p_destroyed", "coverage"],
              [(t, b, g, p, a, 0.5, 1.0) for t, b, g, p, a in out])


def run(repo, folder, tmp_path):
    return subprocess.run([sys.executable, str(KIT / "compare_published.py"), "--repo", str(repo), "--rescore", str(folder),
                           "--out", str(tmp_path / "cmp")], capture_output=True, text=True, cwd=KIT)


def test_empty_run_fails(repo, tmp_path):
    (tmp_path / "empty").mkdir()
    assert run(repo, tmp_path / "empty", tmp_path).returncode == 1


def test_only_one_model_fails(repo, tmp_path):
    rescore(tmp_path / "r", ["d1_xbd_zero_shot"])
    assert run(repo, tmp_path / "r", tmp_path).returncode == 1


def test_missing_tile_fails(repo, tmp_path):
    rescore(tmp_path / "r", MODELS, rows=[b for b in BUILDINGS if b[0] == "t1"])
    assert run(repo, tmp_path / "r", tmp_path).returncode == 1


def test_one_wrong_verdict_in_four_fails_the_agreement_limit(repo, tmp_path):
    rescore(tmp_path / "r", MODELS, flip=("t1", 1))
    assert run(repo, tmp_path / "r", tmp_path).returncode == 1


def test_full_match_passes(repo, tmp_path):
    rescore(tmp_path / "r", MODELS)
    res = run(repo, tmp_path / "r", tmp_path)
    assert res.returncode == 0, res.stdout + res.stderr
