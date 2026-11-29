"""Error gallery: real test-half buildings that show where the model is right, where it fails and
what local fine-tuning changes (report figure 10).

Each case is picked by a fixed rule from the saved per-building results, so the figure is not
hand-picked:

  1 correct      near-vertical image (< 28 deg), destroyed in the reference, both models say destroyed
  2 snow         snowy image (snow fraction >= 0.30), intact in the reference, xBD model says destroyed,
                 fine-tuned model says intact (the false alarm that fine-tuning removes)
  3 oblique      oblique image (> 35 deg) without snow (< 0.05), intact, BOTH models say destroyed
                 (a false alarm that fine-tuning does not remove)
  4 missed       destroyed in the reference, both models say intact
  5 lost         destroyed in the reference, xBD model says destroyed, fine-tuned model says intact
                 (the price of fine-tuning: destroyed recall 0.70 -> 0.53)

Within each rule the median-sized building (footprint pixels) is shown, from a tile with at least
20 buildings so the crop has context. The two models are then run on those tiles with ONNX on the
CPU (the same code path as the demo, which reproduces the saved confusion matrices exactly).

    python scripts/error_gallery.py                                  # defaults below
    python scripts/error_gallery.py --data <turkey package> --models models --results results
Writes results/figures/fig10_error_gallery.png and results/error_gallery/cases.csv.
"""
from __future__ import annotations

import argparse
import csv
from pathlib import Path

import numpy as np
import onnxruntime as ort
import pandas as pd
import rasterio
from scipy import ndimage

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.patches import Patch  # noqa: E402

MEAN = np.array([0.485, 0.456, 0.406], np.float32) * 255
STD = np.array([0.229, 0.224, 0.225], np.float32) * 255
CLASS_RGB = {0: (46, 158, 143), 1: (233, 162, 59), 2: (210, 55, 60)}     # intact, damaged, destroyed
NAMES = ["intact", "damaged", "destroyed"]
CROP = 288                                                                # px, 90-100 m (pixel size 0.30-0.35 m)
MODELS = {"zs": "d1_xbd_zero_shot", "ft": "d3_turkey_k200_full"}

CASES = [
    ("correct", "Correct detection", "near-vertical image; both models find the collapse"),
    ("snow", "Snow false alarm, fixed by fine-tuning", "snow on the post image reads as debris to the xBD model"),
    ("oblique", "Oblique-view false alarm", "snow-free but oblique; fine-tuning does not remove it"),
    ("missed", "Missed collapse", "destroyed in the reference; neither model sees it"),
    ("lost", "Found zero-shot, lost after fine-tuning", "the cost of fine-tuning: fewer destroyed calls"),
]


def load_buildings(results: Path) -> pd.DataFrame:
    z = pd.read_csv(results / "d1_siamese_r34" / "turkey_buildings.csv")
    z = z[z["split"] == "test"].reset_index(drop=True)
    k = pd.read_csv(results / "d3_finetune" / "buildings_k200_full_s0.csv")
    # both files list the buildings of a tile in the same (connected-component) order; check, then join by position
    z["idx"] = z.groupby("tile").cumcount(); k["idx"] = k.groupby("tile").cumcount()
    m = z.merge(k[["tile", "idx", "pred", "area_px"]], on=["tile", "idx"], suffixes=("", "_ft"))
    assert len(m) == len(z) == len(k) and (m["area_px"] == m["area_px_ft"]).all(), "building order differs"
    snow = pd.read_csv(results / "scene_conditions" / "tile_quality.csv")[["tile", "snow_fraction"]]
    m = m.merge(snow, on="tile", how="left").rename(columns={"pred": "zs", "pred_ft": "ft"})
    m["off_nadir_deg"] = m["tile"].map(TILE_ANGLE)
    m["n_tile"] = m.groupby("tile")["idx"].transform("size")
    return m


def pick(b: pd.DataFrame) -> dict:
    ctx = b[b["n_tile"] >= 20]
    rules = {
        "correct": (ctx["off_nadir_deg"] < 28) & (ctx["gt"] == 2) & (ctx["zs"] == 2) & (ctx["ft"] == 2),
        "snow": (ctx["snow_fraction"] >= 0.30) & (ctx["gt"] == 0) & (ctx["zs"] == 2) & (ctx["ft"] == 0),
        "oblique": (ctx["off_nadir_deg"] > 35) & (ctx["snow_fraction"] < 0.05) & (ctx["gt"] == 0)
                   & (ctx["zs"] == 2) & (ctx["ft"] == 2),
        "missed": (ctx["gt"] == 2) & (ctx["zs"] == 0) & (ctx["ft"] == 0),
        "lost": (ctx["gt"] == 2) & (ctx["zs"] == 2) & (ctx["ft"] == 0),
    }
    out = {}
    for key, mask in rules.items():
        cand = ctx[mask]
        if cand.empty:
            raise SystemExit(f"no building matches rule {key}")
        # the median-sized candidate: a typical building, not the largest hall or a fragment
        gap = (cand["area_px"] - cand["area_px"].median()).abs()
        r = cand.assign(gap=gap).sort_values(["gap", "tile", "idx"]).iloc[0]
        out[key] = dict(r, candidates=int(mask.sum()))
    return out


def read_rgb(data: Path, tile: str, kind: str) -> np.ndarray:
    suffix = {"pre": "pre_disaster", "post": "post_disaster"}[kind]
    with rasterio.open(data / kind / f"{tile}_{suffix}.tif") as s:
        return s.read([1, 2, 3]).transpose(1, 2, 0)


def read_reference(data: Path, tile: str) -> np.ndarray:
    with rasterio.open(data / "target" / f"{tile}_building_damage.tif") as s:
        return s.read(1)


def verdicts(ref: np.ndarray, prob: np.ndarray | None) -> tuple[np.ndarray, list[int]]:
    """Component map and per-building class (reference class if prob is None); same rule as the evaluation."""
    comp, _ = ndimage.label(ref > 0)
    cls = []
    dmg = None if prob is None else prob[1:] / np.clip(prob[1:].sum(0, keepdims=True), 1e-6, None)
    votes = None if dmg is None else dmg.argmax(0)
    for k, sl in enumerate(ndimage.find_objects(comp), 1):
        m = comp[sl] == k
        if dmg is None:
            cls.append(int(np.bincount(ref[sl][m], minlength=4)[1:4].argmax()))
        else:
            v = np.bincount(votes[sl][m], minlength=3); top = np.flatnonzero(v == v.max())
            cls.append(int(top[np.argmax(dmg[:, sl[0], sl[1]][:, m].mean(1)[top])]))
    return comp, cls


def run(sess: ort.InferenceSession, pre: np.ndarray, post: np.ndarray) -> np.ndarray:
    x = lambda im: ((im.astype(np.float32) - MEAN) / STD).transpose(2, 0, 1)[None].copy()
    logits = sess.run(None, {"pre": x(pre), "post": x(post)})[0][0]
    e = np.exp(logits - logits.max(0, keepdims=True))
    return e / e.sum(0, keepdims=True)


def paint(img: np.ndarray, comp: np.ndarray, cls: list[int], target: int) -> np.ndarray:
    out = img.astype(np.float32).copy()
    lab = np.zeros(comp.shape, np.int16) - 1
    lab[comp > 0] = np.asarray(cls)[comp[comp > 0] - 1]
    for c, rgb in CLASS_RGB.items():
        m = lab == c
        out[m] = 0.45 * out[m] + 0.55 * np.array(rgb, np.float32)
    # outline of the building the row is about
    t = comp == target
    edge = t & ~ndimage.binary_erosion(t, iterations=3)
    out[edge] = (255, 255, 255)
    return out.clip(0, 255).astype(np.uint8)


def crop_box(comp: np.ndarray, target: int) -> tuple[slice, slice]:
    ys, xs = np.nonzero(comp == target)
    cy, cx = int(ys.mean()), int(xs.mean()); h, w = comp.shape
    y0 = int(np.clip(cy - CROP // 2, 0, h - CROP)); x0 = int(np.clip(cx - CROP // 2, 0, w - CROP))
    return slice(y0, y0 + CROP), slice(x0, x0 + CROP)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data/kaggle/quake-damage-tr-turkey")
    ap.add_argument("--models", default="models")
    ap.add_argument("--results", default="results")
    a = ap.parse_args()
    data, results = Path(a.data), Path(a.results)
    global TILE_ANGLE
    tiles = pd.read_csv(data / "tiles.csv")
    TILE_ANGLE = dict(zip(tiles["tile"], tiles["off_nadir"]))
    date = dict(zip(tiles["tile"], tiles["post_date"]))

    b = load_buildings(results)
    chosen = pick(b)
    sess = {k: ort.InferenceSession(str(Path(a.models) / f"{v}.onnx"), providers=["CPUExecutionProvider"])
            for k, v in MODELS.items()}

    panels, rows = [], []
    for key, title, why in CASES:
        r = chosen[key]; tile = r["tile"]
        pre, post, ref = read_rgb(data, tile, "pre"), read_rgb(data, tile, "post"), read_reference(data, tile)
        comp, gt_cls = verdicts(ref, None)
        target = int(r["idx"]) + 1
        preds = {k: verdicts(ref, run(s, pre, post))[1] for k, s in sess.items()}
        # the recomputed verdicts must match the saved evaluation
        assert gt_cls[target - 1] == r["gt"] and preds["zs"][target - 1] == r["zs"] and preds["ft"][target - 1] == r["ft"], key
        sl = crop_box(comp, target)
        panels.append(dict(
            title=title, why=why,
            meta=f"Tile {int(tile.rsplit('_', 1)[1])} · {r['off_nadir_deg']:.0f}° · snow {r['snow_fraction']:.0%} · {date[tile]}",
            imgs=[pre[sl], post[sl], paint(post, comp, gt_cls, target)[sl],
                  paint(post, comp, preds["zs"], target)[sl], paint(post, comp, preds["ft"], target)[sl]],
            verdicts=[NAMES[int(r["gt"])], NAMES[int(r["zs"])], NAMES[int(r["ft"])]]))
        rows.append(dict(case=key, tile=tile, building=target, area_px=int(r["area_px"]), off_nadir=r["off_nadir_deg"],
                         snow_fraction=round(float(r["snow_fraction"]), 3), reference=NAMES[int(r["gt"])],
                         zero_shot=NAMES[int(r["zs"])], fine_tuned=NAMES[int(r["ft"])],
                         buildings_matching_rule=r["candidates"]))
        print(key, tile, target, r["candidates"])

    out = results / "error_gallery"; out.mkdir(parents=True, exist_ok=True)
    with open(out / "cases.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)

    cols = ["Pre-event", "Post-event", "Reference (BRIGHT)", "xBD model, zero-shot", "Fine-tuned, k = 200"]
    fig, axes = plt.subplots(len(panels), 5, figsize=(10.2, 2.2 * len(panels) + 0.3), dpi=200,
                             gridspec_kw=dict(wspace=0.04, hspace=0.42))
    for i, p in enumerate(panels):
        for j, im in enumerate(p["imgs"]):
            ax = axes[i, j]; ax.imshow(im); ax.set_xticks([]); ax.set_yticks([])
            for s in ax.spines.values(): s.set_visible(False)
            if i == 0: ax.set_title(cols[j], fontsize=8.5, color="#191919", pad=20)
            if j >= 2: ax.text(4, CROP - 6, p["verdicts"][j - 2], fontsize=7, color="white", va="bottom",
                               bbox=dict(boxstyle="square,pad=0.25", fc=(0, 0, 0, 0.55), ec="none"))
        axes[i, 0].text(0, 1.035, f"{i + 1}  {p['title']}", transform=axes[i, 0].transAxes, fontsize=8.5,
                        fontweight="bold", color="#191919", va="bottom")
        axes[i, 2].text(0, 1.035, f"{p['why']}   ({p['meta']})", transform=axes[i, 2].transAxes, fontsize=7,
                        color="#666666", va="bottom")
    handles = [Patch(fc=np.array(c) / 255, label=n) for c, n in zip(CLASS_RGB.values(), NAMES)]
    handles.append(Patch(fc="white", ec="#666666", label="building the row is about (outline)"))
    fig.legend(handles=handles, loc="lower center", ncol=4, fontsize=7.5, frameon=False, bbox_to_anchor=(0.5, 0.045))
    fig.savefig(results / "figures" / "fig10_error_gallery.png", bbox_inches="tight")
    print("wrote", results / "figures" / "fig10_error_gallery.png")


TILE_ANGLE: dict = {}

if __name__ == "__main__":
    main()
