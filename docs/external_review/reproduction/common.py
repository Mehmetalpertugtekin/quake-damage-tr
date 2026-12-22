"""Shared helpers for the rebuild scripts (building verdicts identical to notebook 03 cell 10 / demo/app.py)."""
from __future__ import annotations

import csv
import os
import sys
from pathlib import Path

import numpy as np
import rasterio
from scipy import ndimage

MEAN = np.array([0.485, 0.456, 0.406], np.float32) * 255
STD = np.array([0.229, 0.224, 0.225], np.float32) * 255
MODEL_FILES = {
    # model file -> (published per-building table relative to the repo, column holding its verdict)
    "d1_xbd_zero_shot": ("results/d1_siamese_r34/turkey_buildings.csv", "pred"),
    "d3_turkey_k200_full": ("results/calibration/buildings_k200_full.csv", "pred_vote"),
    "d4_minor_intact": ("results/d4_minor_intact/turkey_buildings.csv", "pred"),
}


def add_repo_to_path(repo: str | Path) -> None:
    sys.path.insert(0, str(Path(repo) / "src"))


def read_rgb(path: Path) -> np.ndarray:
    with rasterio.open(path) as s:
        return s.read([1, 2, 3]).transpose(1, 2, 0)


def read_ref(path: Path) -> np.ndarray:
    with rasterio.open(path) as s:
        return s.read(1)


def to_input(img: np.ndarray) -> np.ndarray:
    return ((img.astype(np.float32) - MEAN) / STD).transpose(2, 0, 1)[None].copy()


class TorchRunner:
    """Gives a retrained PyTorch checkpoint the same .run(None, {"pre", "post"}) interface as an ONNX session."""
    def __init__(self, ckpt):
        import sys, torch
        sys.path.insert(0, str(Path(__file__).resolve().parent / "train"))
        from qdlib import load_model
        self.torch = torch
        self.model = load_model(ckpt)

    def run(self, _outputs, feed):
        torch = self.torch
        a = torch.from_numpy(feed["pre"]).cuda(); b = torch.from_numpy(feed["post"]).cuda()
        with torch.no_grad(), torch.autocast("cuda", dtype=torch.float16):
            out = self.model(a, b)
        return [out.float().cpu().numpy()]

    def get_providers(self):
        return ["TorchCUDA"]


def make_session(model_path: Path, provider: str = "auto"):
    if str(model_path).endswith(".pt"):
        return TorchRunner(str(model_path))
    import onnxruntime as ort
    avail = ort.get_available_providers()
    if provider == "auto":
        providers = [p for p in ("CUDAExecutionProvider", "CPUExecutionProvider") if p in avail]
    else:
        providers = [provider]
    return ort.InferenceSession(str(model_path), providers=providers)


def probabilities(session, pre: np.ndarray, post: np.ndarray) -> np.ndarray:
    logits = session.run(None, {"pre": to_input(pre), "post": to_input(post)})[0][0]
    e = np.exp(logits - logits.max(0, keepdims=True))
    return (e / e.sum(0, keepdims=True)).astype(np.float32)


def building_rows(ref: np.ndarray, prob: np.ndarray, valid: np.ndarray | None = None) -> list[dict]:
    """One row per 4-connected reference component, same rules as the evaluation.

    gt / pred: 0 intact, 1 damaged, 2 destroyed. `valid` (bool HxW, optional) adds the share of footprint
    pixels where it is True (post-image coverage).
    """
    ref = ref.astype(np.int64)
    dmg = prob[1:] / np.clip(prob[1:].sum(0, keepdims=True), 1e-6, None)
    votes = dmg.argmax(0)
    p_building = prob[1:].sum(0)
    comp, _ = ndimage.label(ref > 0)
    rows = []
    for k, sl in enumerate(ndimage.find_objects(comp), 1):
        m = comp[sl] == k
        gt = int(np.bincount(ref[sl][m], minlength=4)[1:].argmax())
        v = np.bincount(votes[sl][m], minlength=3)
        top = np.flatnonzero(v == v.max())
        means = dmg[:, sl[0], sl[1]][:, m].mean(1)
        pred = int(top[np.argmax(means[top])])
        row = dict(building=k, gt=gt, pred=pred, conf=float(means[pred]), area_px=int(m.sum()),
                   p_intact=float(means[0]), p_damaged=float(means[1]), p_destroyed=float(means[2]),
                   p_building=float(p_building[sl][m].mean()))
        if valid is not None:
            row["coverage"] = float(valid[sl][m].mean())
        rows.append(row)
    return rows


def read_csv(path: Path) -> list[dict]:
    with open(path, newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def write_csv(path: Path, rows: list[dict], fields: list[str] | None = None) -> None:
    """Write a CSV file in one step. A run that is killed during the write leaves the old file or no file, never half a file."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    with open(tmp, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fields or list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    os.replace(tmp, path)


def keep_rows_of_tiles(path: Path, tiles: set) -> int:
    """Keep only the rows whose `tile` is in `tiles`. Returns the number of rows removed. A missing or empty file is left alone."""
    path = Path(path)
    if not path.exists():
        return 0
    with open(path, newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    if not rows:
        return 0
    keep = [r for r in rows if r["tile"] in tiles]
    if len(keep) != len(rows):
        write_csv(path, keep, list(rows[0])) if keep else path.write_text(",".join(rows[0]) + "\n", encoding="utf-8")
    return len(rows) - len(keep)


def rates(rows: list[dict]) -> dict:
    """False-alarm rate (intact called destroyed), destroyed recall and precision on building rows."""
    gt = np.array([int(r["gt"]) for r in rows]); pred = np.array([int(r["pred"]) for r in rows])
    n_int, n_des, n_alert = int((gt == 0).sum()), int((gt == 2).sum()), int((pred == 2).sum())
    tp = int(((gt == 2) & (pred == 2)).sum()); fa = int(((gt == 0) & (pred == 2)).sum())
    return dict(buildings=len(rows), intact=n_int, destroyed=n_des, false_alarm_rate=fa / n_int if n_int else float("nan"),
                recall=tp / n_des if n_des else float("nan"), precision=tp / n_alert if n_alert else float("nan"))
