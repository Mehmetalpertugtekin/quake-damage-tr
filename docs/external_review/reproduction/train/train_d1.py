"""Retrain D1 as in notebook 02 (xBD train + tier3, Siamese U-Net ResNet-34, 20 epochs, AdamW 1e-4, cosine, CE+Lovasz).

    CUDA_VISIBLE_DEVICES=0 python train_d1.py --xbd ./xbd --out ./runs/d1_s42 --seed 42 [--minor-to intact] [--epochs 20]
Resumable (last.pt). Model selection on 200 hold tiles by xView2-style score, as in the notebook; final xBD test per event.
"""
from __future__ import annotations

import argparse
import collections
import csv
import json
import random
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import segmentation_models_pytorch as smp

from qdlib import (DEVICE, CropSet, SiameseUNet, confusion, load_checkpoint, pixel_scores, save_atomic, to_tensor, worker_init, xbd_items, xbd_load,
                   xbd_lut)


@torch.no_grad()
def evaluate(model, stems, lut, per_event=False, workers=4):
    model.eval(); total = np.zeros((4, 4), np.int64); ev = collections.defaultdict(lambda: np.zeros((4, 4), np.int64))

    class Ev(torch.utils.data.Dataset):
        def __len__(self): return len(stems)
        def __getitem__(self, i):
            pre, post, mask = xbd_load(stems[i], lut)
            return to_tensor(pre), to_tensor(post), torch.from_numpy(mask.astype(np.int64)), i
    for a, b, m, idx in torch.utils.data.DataLoader(Ev(), batch_size=2, num_workers=workers):
        with torch.autocast("cuda", dtype=torch.float16, enabled=DEVICE == "cuda"):
            p = model(a.to(DEVICE), b.to(DEVICE)).argmax(1).cpu().numpy()
        for j in range(len(idx)):
            cm = confusion(m[j].numpy(), p[j]); total += cm
            if per_event:
                ev[Path(stems[int(idx[j])]).name.rsplit("_", 1)[0]] += cm
    return (pixel_scores(total), {k: pixel_scores(v) for k, v in ev.items()}) if per_event else pixel_scores(total)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--xbd", default="./xbd"); ap.add_argument("--out", required=True)
    ap.add_argument("--seed", type=int, default=42); ap.add_argument("--minor-to", default="damaged")
    ap.add_argument("--epochs", type=int, default=20); ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--val-tiles", type=int, default=200); ap.add_argument("--max-train", type=int, default=None); ap.add_argument("--max-test", type=int, default=None)
    a = ap.parse_args()
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    random.seed(a.seed); np.random.seed(a.seed); torch.manual_seed(a.seed)
    lut = xbd_lut(a.minor_to)
    train = xbd_items(a.xbd, "train") + xbd_items(a.xbd, "tier3"); hold = xbd_items(a.xbd, "hold"); test = xbd_items(a.xbd, "test")
    train = train[: a.max_train]; test = test[: a.max_test]
    val = random.Random(42).sample(hold, min(a.val_tiles, len(hold)))        # same validation tiles as the notebook (seed 42)
    print(len(train), "train |", len(val), "val |", len(test), "test", flush=True)
    cnt = np.zeros(4)
    for s in random.Random(42).sample(train, min(300, len(train))):
        m = xbd_load(s, lut)[2]; cnt += np.bincount(m[m != 255].ravel(), minlength=4)[:4]
    w = 1 / np.sqrt(cnt / cnt.sum()); w = w / w.mean()
    print("class weights", np.round(w, 2), flush=True)
    model = SiameseUNet(imagenet=True).to(DEVICE)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-4, weight_decay=5e-3)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=a.epochs)
    scaler = torch.amp.GradScaler("cuda", enabled=DEVICE == "cuda")
    ce = nn.CrossEntropyLoss(weight=torch.tensor(w, dtype=torch.float32, device=DEVICE), ignore_index=255)
    lovasz = smp.losses.LovaszLoss(mode="multiclass", ignore_index=255)
    start, best = 0, -1.0
    if (out / "last.pt").exists():
        ck = load_checkpoint(out / "last.pt")
        model.load_state_dict(ck["model"]); opt.load_state_dict(ck["opt"]); sched.load_state_dict(ck["sched"])
        scaler.load_state_dict(ck["scaler"]); start, best = ck["epoch"] + 1, ck["best"]
        print(f"resumed at epoch {start}", flush=True)
    json.dump(dict(vars(a), n_train=len(train)), open(out / "config.json", "w"), indent=1)
    ds = CropSet(len(train), lambda i: xbd_load(train[i], lut))
    g = torch.Generator(); g.manual_seed(a.seed + start)
    dl = torch.utils.data.DataLoader(ds, batch_size=4, shuffle=True, num_workers=a.workers, drop_last=True,
                                     persistent_workers=True, worker_init_fn=worker_init, generator=g)
    for epoch in range(start, a.epochs):
        model.train(); t0, run = time.time(), 0.0
        for step, (x, y, m) in enumerate(dl, 1):
            x, y, m = (t.flatten(0, 1).to(DEVICE, non_blocking=True) for t in (x, y, m))
            with torch.autocast("cuda", dtype=torch.float16, enabled=DEVICE == "cuda"):
                o = model(x, y); loss = ce(o, m) + lovasz(o.float(), m)
            opt.zero_grad(set_to_none=True); scaler.scale(loss).backward(); scaler.step(opt); scaler.update(); run += loss.item()
            if step % 200 == 0:
                print(f"  epoch {epoch} step {step}/{len(dl)} loss {run / step:.4f} ({time.time() - t0:.0f}s)", flush=True)
        sched.step()
        val_s = evaluate(model, val, lut)
        print(f"epoch {epoch}: loss {run / len(dl):.4f} | val " + " ".join(f"{k} {v:.3f}" for k, v in val_s.items()) + f" | {time.time() - t0:.0f}s", flush=True)
        if val_s["xview2"] > best:
            best = float(val_s["xview2"]); save_atomic(model.state_dict(), out / "best.pt")      # a plain float, so that the restricted loader accepts last.pt
        save_atomic(dict(model=model.state_dict(), opt=opt.state_dict(), sched=sched.state_dict(), scaler=scaler.state_dict(), epoch=epoch, best=float(best)), out / "last.pt")
        new = not (out / "history.csv").exists()
        with open(out / "history.csv", "a", newline="") as f:
            wr = csv.DictWriter(f, fieldnames=["epoch", "loss", *val_s]); new and wr.writeheader()
            wr.writerow(dict(epoch=epoch, loss=run / len(dl), **val_s))
    model.load_state_dict(load_checkpoint(out / "best.pt"))
    overall, per_event = evaluate(model, test, lut, per_event=True)
    print("xBD test:", " ".join(f"{k} {v:.3f}" for k, v in overall.items()), flush=True)
    n_ev = collections.Counter(Path(s).name.rsplit("_", 1)[0] for s in test)
    rows = [dict(event="ALL", n=len(test), **overall)] + [dict(event=e, n=n_ev[e], **s) for e, s in sorted(per_event.items(), key=lambda kv: -n_ev[kv[0]])]
    with open(out / "test_xbd.csv", "w", newline="") as f:
        wr = csv.DictWriter(f, fieldnames=list(rows[0])); wr.writeheader(); wr.writerows(rows)
    print("done", flush=True)


if __name__ == "__main__":
    main()
