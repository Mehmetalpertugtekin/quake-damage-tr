"""Three questions a damage-assessment team would ask, answered from the saved per-building results
(test half, 38,951 buildings, 501 destroyed). No images or GPU needed.

1. capacity: a team can inspect N buildings; if it visits the N buildings with the highest predicted
   probability of *destroyed*, how many destroyed buildings does it find? (notebook 06 probabilities)
2. size: are false alarms and missed collapses tied to footprint area? (D1, D4 and D3 votes; D3 as the
   mean of its 3 draws; area in m² from each tile's pixel size in its label GeoTIFF; needs the tile package)
3. review: people check the buildings the model is least sure of (1 - probability of its own verdict);
   their verdict replaces the model's. False alarms and destroyed recall against the share reviewed.

Usage: python scripts/operational_analysis.py
Writes results/operational/{capacity,size,review}.json, capacity_ranking.json (first 2,000 buildings of
each ranking, for the demo) and figures 13-15 in results/figures/.
"""
from __future__ import annotations

import csv
import json
from collections import defaultdict
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

R = Path("results"); OUT = R / "operational"; FIG = R / "figures"
DATA = Path("data/kaggle/quake-damage-tr-turkey")
GREY, BLUE, ORANGE, AQUA = "#9aa5b1", "#257de0", "#f47230", "#00a383"
INK, INK2, GRID = "#191919", "#666666", "#e6e6e6"
plt.rcParams.update({"font.size": 9, "axes.edgecolor": INK2, "axes.labelcolor": INK, "xtick.color": INK2,
                     "ytick.color": INK2, "text.color": INK, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6, "axes.axisbelow": True,
                     "legend.frameon": False, "figure.dpi": 200, "savefig.bbox": "tight"})
PROB = {"zero_shot": ("xBD model, zero-shot", GREY), "k200_full": ("fine-tuned, k = 200, full", BLUE),
        "k200_frozen": ("fine-tuned, k = 200, frozen encoder", ORANGE)}


def prob_rows(name):
    rows = [r for r in csv.DictReader(open(R / "calibration" / f"buildings_{name}.csv")) if r["split"] == "test"]
    p = np.array([[float(r["p_intact"]), float(r["p_damaged"]), float(r["p_destroyed"])] for r in rows])
    return dict(tile=np.array([r["tile"] for r in rows]), gt=np.array([int(r["gt"]) for r in rows]),
                vote=np.array([int(r["pred_vote"]) for r in rows]), p=p, area=np.array([int(r["area_px"]) for r in rows]))


def capacity():
    out, curves = {}, {}
    steps = [50, 100, 200, 500, 1000, 2000, 5000]
    for name in PROB:
        d = prob_rows(name)
        order = np.argsort(-d["p"][:, 2], kind="mergesort")
        found = np.cumsum(d["gt"][order] == 2)
        curves[name] = found
        out[name] = {str(n): int(found[n - 1]) for n in steps}
    total, n_all = int((d["gt"] == 2).sum()), len(d["gt"])
    out["perfect"] = {str(n): min(n, total) for n in steps}
    out["random"] = {str(n): round(n * total / n_all, 1) for n in steps}
    out["destroyed_total"], out["buildings"] = total, n_all
    json.dump(out, open(OUT / "capacity.json", "w"), indent=1)

    fig, ax = plt.subplots(figsize=(5.2, 3.3))
    x = np.arange(1, n_all + 1)
    ax.plot(x, np.minimum(x, total), color=INK2, lw=1, ls=(0, (2, 2)), label="perfect ranking")
    for name, (lab, col) in PROB.items():
        ax.plot(x, curves[name], color=col, lw=2, label=lab)
    ax.plot(x, x * total / n_all, color=INK2, lw=1, ls=":", label="random order")
    ax.axvline(500, color=INK2, lw=0.7)
    ax.annotate(f"500 buildings checked:\nzero-shot finds {out['zero_shot']['500']},\nfine-tuned {out['k200_full']['500']}",
                (500, out["k200_full"]["500"]), xytext=(1150, 40), fontsize=7.2,
                arrowprops=dict(arrowstyle="-", color=INK2, lw=0.7))
    ax.set_xlim(0, 5000); ax.set_ylim(0, total * 1.05)
    ax.set_xlabel("buildings a team checks, most likely destroyed first"); ax.set_ylabel("destroyed buildings found")
    ax.set_title(f"Team capacity: destroyed found among the first N buildings (test half, {total} destroyed)", loc="left", fontsize=8.8)
    ax.legend(fontsize=6.8, loc="upper center", bbox_to_anchor=(0.5, -0.17), ncol=3)
    fig.savefig(FIG / "fig13_capacity.png"); plt.close(fig)
    return out


def ranking(top=2000):
    """For the demo's capacity slider: the first `top` buildings of each model's ranking (tile, building,
    reference destroyed or not), so the slider works without the large per-building CSVs."""
    out = {}
    for name in PROB:
        d = prob_rows(name)
        rows = [r for r in csv.DictReader(open(R / "calibration" / f"buildings_{name}.csv")) if r["split"] == "test"]
        order = np.argsort(-d["p"][:, 2], kind="mergesort")[:top]
        tiles = sorted({d["tile"][i] for i in order})
        idx = {t: k for k, t in enumerate(tiles)}
        out[name] = dict(tiles=tiles, rank=[[idx[d["tile"][i]], int(rows[i]["building"]), int(d["gt"][i] == 2),
                                             round(float(d["p"][i, 2]), 4)] for i in order])
    d = prob_rows("zero_shot")
    out["destroyed_total"], out["buildings"] = int((d["gt"] == 2).sum()), len(d["gt"])
    json.dump(out, open(OUT / "capacity_ranking.json", "w"), separators=(",", ":"))
    return out


def pixel_m():
    """Pixel size in metres from each label GeoTIFF's own grid (UTM). An earlier version derived it from the
    lat/lon bounding box in tiles.csv, which is 1-3% too large because the UTM tile is rotated in lat/lon."""
    import rasterio
    out = {}
    for r in csv.DictReader(open(DATA / "tiles.csv")):
        with rasterio.open(DATA / "target" / f"{r['tile']}_building_damage.tif") as s:
            out[r["tile"]] = abs(s.transform.a)
    return out


def votes(path, test_only=True):
    rows = [r for r in csv.DictReader(open(path)) if not test_only or r.get("split", "test") == "test"]
    return np.array([r["tile"] for r in rows]), np.array([int(r["gt"]) for r in rows]), \
        np.array([int(r["pred"]) for r in rows]), np.array([int(r["area_px"]) for r in rows])


BINS = [(0, 100, "< 100"), (100, 250, "100–250"), (250, 500, "250–500"), (500, 1000, "500–1,000"), (1000, 1e9, "≥ 1,000")]


def size():
    pm = pixel_m()
    models = {"D1 zero-shot": [R / "d1_siamese_r34" / "turkey_buildings.csv"],
              "D4 minor as intact": [R / "d4_minor_intact" / "turkey_buildings.csv"],
              "D3 fine-tuned, k = 200": [R / "d3_finetune" / f"buildings_k200_full_s{s}.csv" for s in range(3)]}
    out = {}
    for name, paths in models.items():
        per_draw = []
        for p in paths:
            tile, gt, pred, area = votes(p)
            m2 = area * np.array([pm[t] for t in tile]) ** 2
            rows = []
            for lo, hi, lab in BINS:
                b = (m2 >= lo) & (m2 < hi)
                it, de = b & (gt == 0), b & (gt == 2)
                rows.append(dict(bin=lab, intact=int(it.sum()), destroyed=int(de.sum()),
                                 false_alarm_rate=float((pred[it] == 2).mean()) if it.any() else None,
                                 recall_destroyed=float((pred[de] == 2).mean()) if de.any() else None))
            per_draw.append(rows)
        out[name] = [dict(r, **{k: (float(np.mean([d[i][k] for d in per_draw])) if r[k] is not None else None)
                                for k in ("false_alarm_rate", "recall_destroyed")}) for i, r in enumerate(per_draw[0])]
    json.dump(out, open(OUT / "size.json", "w"), indent=1)

    cols = {"D1 zero-shot": GREY, "D4 minor as intact": AQUA, "D3 fine-tuned, k = 200": BLUE}
    fig, axes = plt.subplots(1, 2, figsize=(8.4, 3.0)); x = np.arange(len(BINS)); w = 0.26
    for j, (key, title) in enumerate([("false_alarm_rate", "Intact buildings called destroyed"),
                                      ("recall_destroyed", "Destroyed buildings found")]):
        ax = axes[j]
        for i, (name, col) in enumerate(cols.items()):
            v = [r[key] if r[key] is not None else 0 for r in out[name]]
            ax.bar(x + (i - 1) * (w + 0.02), v, w, color=col, label=name)
        ax.set_xticks(x, [b[2] for b in BINS], fontsize=7); ax.set_ylim(0, 1)
        ax.yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0, decimals=0)); ax.grid(axis="x", visible=False)
        ax.set_title(title, loc="left", fontsize=8.8); ax.set_xlabel("footprint area (m²)")
    n_d = [r["destroyed"] for r in out["D1 zero-shot"]]
    axes[1].set_xticks(x, [f"{b[2]}\n({n})" for b, n in zip(BINS, n_d)], fontsize=7)
    axes[1].set_title("Destroyed buildings found (destroyed in the bin)", loc="left", fontsize=8.8)
    axes[0].legend(fontsize=7, loc="upper left")
    fig.subplots_adjust(wspace=0.28)
    fig.savefig(FIG / "fig14_size.png"); plt.close(fig)
    return out


def review():
    shares = np.round(np.arange(0, 0.51, 0.01), 2)
    out, curves = {}, {}
    for name in PROB:
        d = prob_rows(name)
        conf = d["p"][np.arange(len(d["vote"])), d["vote"]]
        order = np.argsort(conf, kind="mergesort")             # least sure first
        intact, dest = d["gt"] == 0, d["gt"] == 2
        fa, rec = [], []
        for s in shares:
            k = int(round(s * len(order))); reviewed = np.zeros(len(order), bool); reviewed[order[:k]] = True
            auto_called = (d["vote"] == 2) & ~reviewed
            fa.append(float(auto_called[intact].sum() / intact.sum()))
            rec.append(float(((auto_called | reviewed) & dest).sum() / dest.sum()))
        curves[name] = (fa, rec)
        out[name] = {f"{int(s * 100)}%": dict(false_alarm_rate=round(fa[i], 4), recall_destroyed=round(rec[i], 4))
                     for i, s in enumerate(shares) if int(round(s * 100)) % 10 == 0}
    json.dump(out, open(OUT / "review.json", "w"), indent=1)

    fig, axes = plt.subplots(1, 2, figsize=(8.4, 3.0))
    for name, (lab, col) in PROB.items():
        fa, rec = curves[name]
        axes[0].plot(shares, fa, color=col, lw=2, label=lab); axes[1].plot(shares, rec, color=col, lw=2, label=lab)
    for ax, t in zip(axes, ["Intact buildings still called destroyed", "Destroyed buildings found (model + people)"]):
        ax.set_title(t, loc="left", fontsize=8.8); ax.set_xlabel("checked by people, least sure first")
        ax.xaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0, decimals=0))
        ax.yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0, decimals=0)); ax.set_xlim(0, 0.5)
    axes[0].set_ylim(0, 0.4); axes[1].set_ylim(0, 1)
    axes[1].legend(fontsize=7, loc="lower right")
    fig.subplots_adjust(wspace=0.32)
    fig.savefig(FIG / "fig15_review.png"); plt.close(fig)
    return out


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    c = capacity()
    ranking()
    print("capacity: destroyed found among the first N buildings")
    for k in ["zero_shot", "k200_full", "k200_frozen", "perfect", "random"]:
        print(f"  {k:12s}", "  ".join(f"N={n}:{v}" for n, v in c[k].items()))
    s = size()
    print("size: false alarms / destroyed recall by footprint area")
    for name, rows in s.items():
        print(f"  {name:24s}", "  ".join(f"{r['bin']}: {r['false_alarm_rate']:.1%}/{(r['recall_destroyed'] or 0):.2f} (n_d={r['destroyed']})" for r in rows))
    v = review()
    print("review: false alarms / destroyed recall when people check the least-sure share")
    for name, rows in v.items():
        print(f"  {name:12s}", "  ".join(f"{k}: {x['false_alarm_rate']:.1%}/{x['recall_destroyed']:.2f}" for k, x in rows.items()))
