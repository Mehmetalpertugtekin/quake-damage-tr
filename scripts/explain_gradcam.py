"""Where does the model look when it calls a building destroyed? Grad-CAM for the Siamese U-Net.

For a target set of buildings, Grad-CAM weights the activations of a decoder block (stride 4) by the
gradient of the summed *destroyed* logit over those buildings' footprints, keeps the positive part
and resizes it to the tile. Two outputs:

1. figure 16: three gallery buildings (correct detection, snow false alarm, oblique false alarm),
   attention of the xBD model (D1) and of the fine-tuned model (D3, k = 200 full, draw 0)
2. a test of the oblique-view explanation: on tiles of the snow-free 43.6° scene and of the 6.0°
   scene, for every building the xBD model calls destroyed, the offset from the footprint's centre to
   the centre of its own attention (one Grad-CAM per building on a 320 px crop; window = footprint
   box + 40 px; at most 15 buildings per tile). If attention follows the
   leaning facades of an oblique view, the offsets of one scene point the same way (mean resultant
   length R near 1, Rayleigh test) and sit outside the footprint; in a near-vertical view they should not.

Needs PyTorch (CPU is enough) and the checkpoints; run from the repository root:
    python scripts/explain_gradcam.py --d1 models/best.pt --d3 results/d3_finetune/model_k200_full_s0.pt
Writes results/figures/fig16_gradcam.png and results/explain/offsets.json (+ offsets_per_building.csv).
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

import numpy as np
import rasterio
import torch
import torch.nn.functional as F
from scipy import ndimage

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from quakedmg.model import MEAN, STD, SiameseUNet  # noqa: E402

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

OBLIQUE = ["0211", "0227", "0229", "0214", "0193", "0215", "0212", "0320", "0210", "0245"]   # 43.6°, snow-free
VERTICAL = ["0918", "0930", "0898", "0929", "0923", "0913", "0907", "0925", "0917", "0915"]  # 6.0°
CASES = [("correct", "Correct detection (6.0°)"), ("snow", "Snow false alarm (44.0°)"), ("oblique", "Oblique false alarm (43.6°)")]
CROP = 288
MAX_PER_TILE = 15            # buildings per tile in the offset test (one Grad-CAM each)


def load_model(path):
    m = SiameseUNet(); sd = torch.load(path, map_location="cpu", weights_only=False)
    m.load_state_dict(sd.get("model", sd) if isinstance(sd, dict) and "model" in sd else sd); m.eval()
    return m


def read(data, tile):
    def rgb(kind, suffix):
        with rasterio.open(data / kind / f"{tile}_{suffix}.tif") as s:
            return s.read([1, 2, 3]).transpose(1, 2, 0)
    with rasterio.open(data / "target" / f"{tile}_building_damage.tif") as s:
        ref = s.read(1)
    return rgb("pre", "pre_disaster"), rgb("post", "post_disaster"), ref


def tensor(img):
    x = (img.astype(np.float32) - np.array(MEAN, np.float32)) / np.array(STD, np.float32)
    return torch.from_numpy(x.transpose(2, 0, 1).copy())[None]


class GradCAM:
    def __init__(self, model):
        self.model, self.acts = model, None
        model.decoder.blocks[2].register_forward_hook(lambda m, i, o: setattr(self, "acts", o))

    def logits(self, pre, post):
        with torch.no_grad():
            return self.model(tensor(pre), tensor(post))[0]

    def __call__(self, pre, post, mask):
        self.model.zero_grad()
        out = self.model(tensor(pre), tensor(post))
        self.acts.retain_grad()
        target = (out[0, 3] * torch.from_numpy(mask.astype(np.float32))).sum()
        target.backward()
        a, g = self.acts[0], self.acts.grad[0]
        cam = F.relu((g.mean((1, 2), keepdim=True) * a).sum(0))
        cam = F.interpolate(cam[None, None], size=mask.shape, mode="bilinear", align_corners=False)[0, 0]
        cam = cam.detach().numpy()
        return cam / cam.max() if cam.max() > 0 else cam


def verdicts(ref, logits):
    p = torch.softmax(logits, 0).numpy()
    dmg = p[1:] / np.clip(p[1:].sum(0, keepdims=True), 1e-6, None); votes = dmg.argmax(0)
    comp, _ = ndimage.label(ref > 0); out = []
    for k, sl in enumerate(ndimage.find_objects(comp), 1):
        m = comp[sl] == k
        v = np.bincount(votes[sl][m], minlength=3); top = np.flatnonzero(v == v.max())
        out.append(int(top[np.argmax(dmg[:, sl[0], sl[1]][:, m].mean(1)[top])]))
    return comp, out


def offsets(gc, pre, post, comp, ids, pad=40, ctx=320):
    """One Grad-CAM per building, on a ctx x ctx crop centred on it (the network is fully convolutional),
    so the attention of neighbouring buildings does not mix in."""
    rows = []
    h, w = comp.shape
    for k in ids:
        ys, xs = np.nonzero(comp == k)
        cy0 = int(np.clip(ys.mean() - ctx // 2, 0, h - ctx)); cx0 = int(np.clip(xs.mean() - ctx // 2, 0, w - ctx))
        crop = (slice(cy0, cy0 + ctx), slice(cx0, cx0 + ctx))
        target = comp[crop] == k
        if target.sum() < 20:
            continue
        cam = gc(pre[crop], post[crop], target)
        ty, tx = np.nonzero(target)
        y0, y1 = max(ty.min() - pad, 0), min(ty.max() + pad + 1, ctx)
        x0, x1 = max(tx.min() - pad, 0), min(tx.max() + pad + 1, ctx)
        win = cam[y0:y1, x0:x1]
        if win.sum() <= 0:
            continue
        gy, gx = np.mgrid[y0:y1, x0:x1]
        cy, cx = (win * gy).sum() / win.sum(), (win * gx).sum() / win.sum()
        inside = (win * target[y0:y1, x0:x1]).sum() / win.sum()
        rows.append(dict(building=int(k), dy=float(cy - ty.mean()), dx=float(cx - tx.mean()),
                         inside_share=float(inside), area_px=int(len(ty))))
    return rows


def scene_stats(rows):
    if not rows:
        return None
    v = np.array([[r["dy"], r["dx"]] for r in rows]); mag = np.hypot(v[:, 0], v[:, 1])
    unit = v / np.clip(mag[:, None], 1e-6, None); R = float(np.hypot(*unit.mean(0))); n = len(rows)
    z = n * R ** 2
    p = float(np.exp(np.sqrt(1 + 4 * n + 4 * (n ** 2 - (n * R) ** 2)) - (1 + 2 * n)))   # Rayleigh test (Zar)
    ang = float(np.degrees(np.arctan2(-unit.mean(0)[0], unit.mean(0)[1])) % 360)       # 0° = east, counter-clockwise
    return dict(buildings=n, median_offset_px=float(np.median(mag)), mean_resultant_length=R, rayleigh_z=float(z),
                rayleigh_p=min(p, 1.0), mean_direction_deg=ang,
                median_attention_inside_footprint=float(np.median([r["inside_share"] for r in rows])))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data/kaggle/quake-damage-tr-turkey")
    ap.add_argument("--results", default="results")
    ap.add_argument("--d1", default="models/best.pt")
    ap.add_argument("--d3", default="results/d3_finetune/model_k200_full_s0.pt")
    a = ap.parse_args()
    data, results = Path(a.data), Path(a.results)
    torch.set_grad_enabled(True)
    d1, d3 = GradCAM(load_model(a.d1)), GradCAM(load_model(a.d3))
    out_dir = results / "explain"; out_dir.mkdir(parents=True, exist_ok=True)

    # 2. offset test with the xBD model
    stats, per_building = {}, []
    for scene, tiles in (("43.6° snow-free", OBLIQUE), ("6.0° near-vertical", VERTICAL)):
        rows = []
        for n in tiles:
            tile = f"turkey-earthquake_0000{n}"
            pre, post, ref = read(data, tile)
            comp, cls = verdicts(ref, d1.logits(pre, post))
            ids = [k + 1 for k, c in enumerate(cls) if c == 2][:MAX_PER_TILE]
            if not ids:
                continue
            for r in offsets(d1, pre, post, comp, ids):
                r.update(scene=scene, tile=tile); rows.append(r)
            print(scene, tile, len(ids), flush=True)
        stats[scene] = scene_stats(rows); per_building += rows
    json.dump(stats, open(out_dir / "offsets.json", "w"), indent=1)
    with open(out_dir / "offsets_per_building.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(per_building[0])); w.writeheader(); w.writerows(per_building)
    for k, v in stats.items():
        print(k, json.dumps(v))

    # 1. figure: single-building attention for three gallery cases, D1 vs D3
    cases = {r["case"]: r for r in csv.DictReader(open(results / "error_gallery" / "cases.csv"))}
    fig, axes = plt.subplots(len(CASES), 3, figsize=(7.2, 2.5 * len(CASES) + 0.3), dpi=200,
                             gridspec_kw=dict(wspace=0.04, hspace=0.32))
    for i, (key, title) in enumerate(CASES):
        r = cases[key]; tile, k = r["tile"], int(r["building"])
        pre, post, ref = read(data, tile)
        comp, _ = ndimage.label(ref > 0); target = comp == k
        ys, xs = np.nonzero(target); cy, cx = int(ys.mean()), int(xs.mean())
        y0 = int(np.clip(cy - CROP // 2, 0, 1024 - CROP)); x0 = int(np.clip(cx - CROP // 2, 0, 1024 - CROP))
        sl = (slice(y0, y0 + CROP), slice(x0, x0 + CROP))
        edge = target & ~ndimage.binary_erosion(target, iterations=2)
        cams = [d1(pre, post, target), d3(pre, post, target)]
        panels = [None] + cams
        labels = ["Post-event image, building outlined", f"xBD model: {r['zero_shot']}", f"Fine-tuned: {r['fine_tuned']}"]
        for j, cam in enumerate(panels):
            ax = axes[i, j]; img = post[sl].astype(np.float32) / 255
            if cam is not None:
                heat = plt.cm.magma(cam[sl])[..., :3]
                img = 0.45 * img + 0.55 * heat
            img[edge[sl]] = (0.25, 0.85, 1.0)
            ax.imshow(np.clip(img, 0, 1)); ax.set_xticks([]); ax.set_yticks([])
            for s in ax.spines.values(): s.set_visible(False)
            ax.set_title(labels[j], fontsize=7.5, loc="left", color="#191919")
        axes[i, 0].text(0, 1.16, f"{i + 1}  {title} · reference: {r['reference']}", transform=axes[i, 0].transAxes,
                        fontsize=8.5, fontweight="bold", color="#191919")
    fig.text(0.5, 0.005, "Bright = pixels that raise the 'destroyed' score most (Grad-CAM, decoder block at stride 4). "
             "Imagery: Maxar Open Data (CC BY-NC 4.0); labels: BRIGHT.", ha="center", fontsize=6.5, color="#666666")
    fig.savefig(results / "figures" / "fig16_gradcam.png", bbox_inches="tight")
    print("wrote", results / "figures" / "fig16_gradcam.png")


if __name__ == "__main__":
    main()
