"""Shared code for the retraining experiments: model, xBD and Turkiye datasets, fine-tuning, BN adaptation, evaluation.

The model, losses, augmentation and settings follow notebooks 02 and 04 of the author's repo. Differences, all deliberate:
class weights for fine-tuning come from the tiles actually used (the notebook used the whole pool), DataLoader workers are
seeded here by hand (new versions of PyTorch also seed NumPy in the workers), and the draw seed and the training seed are separate.
"""
from __future__ import annotations

import collections
import csv
import inspect
import json
import os
import random
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import rasterio
import segmentation_models_pytorch as smp
import torch
import torch.nn as nn

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))   # folder with common.py
from common import building_rows, rates, read_csv, write_csv  # noqa: E402

MEAN = np.array([0.485, 0.456, 0.406], np.float32) * 255
STD = np.array([0.229, 0.224, 0.225], np.float32) * 255
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
# results/ of the project clone. This kit lives in docs/external_review/reproduction/train/ of that clone.
def _default_repo_results():
    """The results folder of the project: QD_REPO_RESULTS, or four folders above this file if the kit sits inside a clone."""
    if os.environ.get("QD_REPO_RESULTS"):
        return Path(os.environ["QD_REPO_RESULTS"])
    parents = Path(__file__).resolve().parents
    return parents[4] / "results" if len(parents) > 4 else Path("results")


REPO_RESULTS = _default_repo_results()


def to_tensor(img):
    return torch.from_numpy(((img.astype(np.float32) - MEAN) / STD).transpose(2, 0, 1).copy())


class SiameseUNet(nn.Module):
    def __init__(self, encoder="resnet34", classes=4, imagenet=False):
        super().__init__()
        base = smp.Unet(encoder_name=encoder, encoder_weights="imagenet" if imagenet else None, in_channels=3, classes=classes)
        self.encoder, self.decoder, self.head = base.encoder, base.decoder, base.segmentation_head
        self.fuse = nn.ModuleList(nn.Sequential(nn.Conv2d(2 * c, c, 1, bias=False), nn.BatchNorm2d(c), nn.ReLU(inplace=True))
                                  for c in self.encoder.out_channels)
        params = inspect.signature(self.decoder.forward).parameters.values()
        self.varargs = any(p.kind == p.VAR_POSITIONAL for p in params)

    def forward(self, pre, post):
        feats = [f(torch.cat([a, b], 1)) for f, a, b in zip(self.fuse, self.encoder(pre), self.encoder(post))]
        return self.head(self.decoder(*feats) if self.varargs else self.decoder(feats))


def load_checkpoint(path, device=DEVICE):
    """Load a checkpoint with the restricted unpickler of PyTorch (tensors, numbers and plain containers only).

    A file that needs full unpickling is refused. If you trust the file, set QD_TRUST_CHECKPOINTS=1 and try again.
    """
    try:
        return torch.load(path, map_location=device, weights_only=True)
    except Exception as err:
        if os.environ.get("QD_TRUST_CHECKPOINTS") != "1":
            raise RuntimeError(f"{path}: the restricted loader refused this file ({err}). "
                               "If you trust the file, set QD_TRUST_CHECKPOINTS=1.") from err
        return torch.load(path, map_location=device, weights_only=False)


def load_model(path, device=DEVICE):
    m = SiameseUNet().to(device)
    sd = load_checkpoint(path, device)
    m.load_state_dict(sd["model"] if isinstance(sd, dict) and "model" in sd else sd)
    return m.eval()


def worker_init(_):
    s = torch.initial_seed() % 2**32
    np.random.seed(s); random.seed(s)


# ------------------------------------------------------------------ xBD (notebook 02)
def xbd_lut(minor_to="damaged"):
    lut = np.full(256, 255, np.uint8)
    lut[0], lut[1], lut[2], lut[3], lut[4] = 0, 1, (2 if minor_to == "damaged" else 1), 2, 3
    return lut


def xbd_items(root, split):
    return sorted(str(p)[: -len("_mask.png")] for p in (Path(root) / split).glob("*_mask.png"))


def xbd_load(stem, lut):
    pre = cv2.cvtColor(cv2.imread(stem + "_pre.png"), cv2.COLOR_BGR2RGB)
    post = cv2.cvtColor(cv2.imread(stem + "_post.png"), cv2.COLOR_BGR2RGB)
    return pre, post, lut[cv2.imread(stem + "_mask.png", cv2.IMREAD_UNCHANGED)]


class CropSet(torch.utils.data.Dataset):
    """Items are (pre, post, label) arrays from `loader(i)`; returns CROPS random crops, same flip/rotation for all three."""
    def __init__(self, n, loader, crops=2, crop=512):
        self.n, self.loader, self.crops, self.crop = n, loader, crops, crop

    def __len__(self):
        return self.n

    def __getitem__(self, i):
        pre, post, mask = self.loader(i); H, W = mask.shape
        A, B, M = [], [], []
        for _ in range(self.crops):
            y, x = np.random.randint(0, H - self.crop + 1), np.random.randint(0, W - self.crop + 1)
            a, b, m = pre[y:y+self.crop, x:x+self.crop], post[y:y+self.crop, x:x+self.crop], mask[y:y+self.crop, x:x+self.crop]
            k = np.random.randint(4); a, b, m = np.rot90(a, k), np.rot90(b, k), np.rot90(m, k)
            if np.random.rand() < 0.5:
                a, b, m = a[:, ::-1], b[:, ::-1], m[:, ::-1]
            A.append(to_tensor(a)); B.append(to_tensor(b)); M.append(torch.from_numpy(m.astype(np.int64).copy()))
        return torch.stack(A), torch.stack(B), torch.stack(M)


def confusion(t, p, n=4):
    t, p = t.ravel(), p.ravel(); k = t != 255
    return np.bincount(t[k] * n + p[k], minlength=n * n).reshape(n, n)


def pixel_scores(cm):
    f1 = lambda tp, fp, fn: 2 * tp / (2 * tp + fp + fn) if (2 * tp + fp + fn) else 0.0
    loc = f1(cm[1:, 1:].sum(), cm[0, 1:].sum(), cm[1:, 0].sum())
    per = {}
    for c in (1, 2, 3):
        tp = cm[c, c]; fp = cm[1:, c].sum() - tp; fn = cm[c, :].sum() - tp
        per[c] = dict(f1=f1(tp, fp, fn), recall=tp / (tp + fn) if tp + fn else 0.0,
                      precision=tp / (tp + fp) if tp + fp else 0.0, support=int(cm[c, :].sum()))
    f1s = [v["f1"] for v in per.values() if v["support"] > 0]
    dmg = 0.0 if not f1s or min(f1s) == 0 else len(f1s) / sum(1 / f for f in f1s)
    return dict(f1_loc=loc, f1_dmg=dmg, xview2=0.3 * loc + 0.7 * dmg, recall_destroyed=per[3]["recall"],
                precision_destroyed=per[3]["precision"], f1_intact=per[1]["f1"], f1_damaged=per[2]["f1"], f1_destroyed=per[3]["f1"])


# ------------------------------------------------------------------ Turkiye tiles (notebooks 03, 04)
class Tiles:
    def __init__(self, pkg, repo_results=REPO_RESULTS):
        self.pkg = Path(pkg)
        if not (Path(repo_results) / "split" / "tiles.csv").exists():
            raise FileNotFoundError(f"{Path(repo_results) / 'split' / 'tiles.csv'} not found. Set QD_REPO_RESULTS to the results folder of the project clone.")
        info = read_csv(Path(repo_results) / "split" / "tiles.csv")
        self.info = {r["tile"]: r for r in info}
        self.split = {r["tile"]: r["split"] for r in read_csv(Path(repo_results) / "split" / "turkey_split.csv")}
        self.scene = {t: r["catalog_id"] for t, r in self.info.items()}

    def read(self, tile):
        def rgb(kind, suffix):
            with rasterio.open(self.pkg / kind / f"{tile}_{suffix}.tif") as s:
                return s.read([1, 2, 3]).transpose(1, 2, 0)
        with rasterio.open(self.pkg / "target" / f"{tile}_building_damage.tif") as s:
            ref = s.read(1)
        return rgb("pre", "pre_disaster"), rgb("post", "post_disaster"), ref

    def class_weights(self, tiles):
        px = np.array([[float(self.info[t]["px_intact"]), float(self.info[t]["px_damaged"]), float(self.info[t]["px_destroyed"])]
                       for t in tiles]).sum(0)
        counts = np.array([len(tiles) * 1024 ** 2 - px.sum(), *px])
        w = 1 / np.sqrt(counts / counts.sum())
        return w / w.mean()

    def destroyed_px(self, tile):
        return float(self.info[tile]["px_destroyed"])


@torch.no_grad()
def probs(model, pre, post):
    model.eval()
    a, b = to_tensor(pre)[None].to(DEVICE), to_tensor(post)[None].to(DEVICE)
    with torch.autocast("cuda", dtype=torch.float16, enabled=DEVICE == "cuda"):
        out = model(a, b)
    return torch.softmax(out.float(), 1)[0].cpu().numpy()


def evaluate_tiles(model, tiles_obj, tiles, extra=None):
    """Building rows (author's rules) for each tile; `extra` is a dict added to every row."""
    rows = []
    for t in tiles:
        pre, post, ref = tiles_obj.read(t)
        valid = post.max(2) > 0
        for r in building_rows(ref, probs(model, pre, post), valid):
            rows.append(dict(tile=t, scene=tiles_obj.scene[t], split=tiles_obj.split[t], **r, **(extra or {})))
    return rows


def finetune(model, tiles_obj, tiles, mode="full", steps=400, seed=0, lr=None, wd=5e-3, tiles_per_batch=4, workers=4):
    """Notebook 04 fine-tuning: CE (class weights from `tiles`) + Lovasz, 512 crops, AdamW, AMP."""
    lr = lr or {"full": 3e-5, "frozen": 1e-4}[mode]
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    if mode == "frozen":
        for p in model.encoder.parameters():
            p.requires_grad = False
    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=lr, weight_decay=wd)
    scaler = torch.amp.GradScaler("cuda", enabled=DEVICE == "cuda")
    w = tiles_obj.class_weights(tiles)
    ce = nn.CrossEntropyLoss(weight=torch.tensor(w, dtype=torch.float32, device=DEVICE), ignore_index=255)
    lovasz = smp.losses.LovaszLoss(mode="multiclass", ignore_index=255)
    ds = CropSet(len(tiles), lambda i: tiles_obj.read(tiles[i]))
    g = torch.Generator(); g.manual_seed(seed)
    dl = torch.utils.data.DataLoader(ds, batch_size=min(tiles_per_batch, len(tiles)), shuffle=True, num_workers=workers,
                                     drop_last=True, persistent_workers=workers > 0, worker_init_fn=worker_init, generator=g)
    step, run = 0, 0.0
    while step < steps:
        for a, b, m in dl:
            model.train()
            if mode == "frozen":
                model.encoder.eval()
            a, b, m = (x.flatten(0, 1).to(DEVICE, non_blocking=True) for x in (a, b, m))
            with torch.autocast("cuda", dtype=torch.float16, enabled=DEVICE == "cuda"):
                out = model(a, b)
                loss = ce(out, m) + lovasz(out.float(), m)
            opt.zero_grad(set_to_none=True); scaler.scale(loss).backward(); scaler.step(opt); scaler.update()
            run += loss.item(); step += 1
            if step >= steps:
                break
    del dl
    return run / steps


@torch.no_grad()
def adapt_bn(model, tiles_obj, tiles, batch=2):
    """Label-free adaptation: re-estimate every BatchNorm running statistic on the images of `tiles` (no labels, no weights change)."""
    bns = [m for m in model.modules() if isinstance(m, nn.modules.batchnorm._BatchNorm)]
    for m in bns:
        m.reset_running_stats(); m.momentum = None            # cumulative average over all batches
    model.train()
    for i in range(0, len(tiles), batch):
        pre, post = zip(*[tiles_obj.read(t)[:2] for t in tiles[i:i + batch]])
        a = torch.stack([to_tensor(x) for x in pre]).to(DEVICE); b = torch.stack([to_tensor(x) for x in post]).to(DEVICE)
        with torch.autocast("cuda", dtype=torch.float16, enabled=DEVICE == "cuda"):
            model(a, b)
    model.eval()
    return model


def summarize(rows, key=("scene",)):
    """FA / recall / precision per group on building rows (tile, scene, split, gt, pred, ...)."""
    groups = collections.defaultdict(list)
    for r in rows:
        groups[tuple(r[k] for k in key)].append(r)
    out = []
    for g, rs in sorted(groups.items()):
        out.append(dict(zip(key, g), **rates(rs)))
    return out
