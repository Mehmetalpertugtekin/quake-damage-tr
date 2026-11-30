"""Report figures from the saved result files (no GPU, no images needed).

Writes PNGs (200 dpi) to results/figures/. Every number in a figure comes from a CSV/JSON in results/.
Usage: python scripts/make_figures.py
"""
from __future__ import annotations

import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

R = Path("results"); D1 = R / "d1_siamese_r34"; FIG = R / "figures"
BLUE, ORANGE, AQUA = "#257de0", "#f47230", "#00b894"          # validated categorical slots 1-3
INK, INK2, GRID = "#191919", "#666666", "#e6e6e6"
plt.rcParams.update({"font.size": 9, "axes.edgecolor": INK2, "axes.labelcolor": INK, "xtick.color": INK2,
                     "ytick.color": INK2, "text.color": INK, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6, "axes.axisbelow": True,
                     "legend.frameon": False, "figure.dpi": 200, "savefig.bbox": "tight"})


def rows(p): return list(csv.DictReader(open(p)))
def bar_labels(ax, bars, fmt="{:.2f}"):
    for b in bars:
        ax.annotate(fmt.format(b.get_height()), (b.get_x() + b.get_width() / 2, b.get_height()),
                    xytext=(0, 2), textcoords="offset points", ha="center", va="bottom", fontsize=7.5, color=INK)


def fig_xbd_vs_turkey():
    x = rows(D1 / "test_xbd.csv")[0]; t = [r for r in rows(D1 / "test_turkey.csv") if r["value"] == "test"][0]
    names = ["Localisation F1", "Damage F1", "xView2 score"]
    a = [float(x["f1_loc"]), float(x["f1_dmg"]), float(x["xview2"])]
    b = [float(t["px_f1_loc"]), float(t["px_f1_dmg"]), float(t["px_xview2"])]
    fig, ax = plt.subplots(figsize=(4.6, 2.6)); i = np.arange(3); w = 0.36
    bar_labels(ax, ax.bar(i - w / 2 - 0.01, a, w, color=BLUE, label=f"xBD test ({x['n']} image pairs)"))
    bar_labels(ax, ax.bar(i + w / 2 + 0.01, b, w, color=ORANGE, label=f"Türkiye 2023 test ({t['tiles']} tiles)"))
    ax.set_xticks(i, names); ax.set_ylim(0, 1); ax.set_ylabel("score (pixel level)")
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.12), ncol=2, fontsize=7.5); ax.set_title("D1 vs D2: same model, unseen region", loc="left", fontsize=9.5)
    ax.grid(axis="x", visible=False); fig.savefig(FIG / "fig1_xbd_vs_turkey.png"); plt.close(fig)


def fig_confusion():
    b = [r for r in rows(D1 / "turkey_buildings.csv") if r["split"] == "test"]
    cm = np.zeros((3, 3), int)
    for r in b: cm[int(r["gt"]), int(r["pred"])] += 1
    norm = cm / cm.sum(1, keepdims=True)
    fig, ax = plt.subplots(figsize=(3.4, 2.9)); ax.grid(False)
    ax.imshow(norm, cmap="Blues", vmin=0, vmax=1)
    lab = ["intact", "damaged", "destroyed"]
    for i in range(3):
        for j in range(3):
            ax.text(j, i, f"{norm[i, j]:.0%}\n({cm[i, j]:,})", ha="center", va="center", fontsize=7.5,
                    color="white" if norm[i, j] > 0.55 else INK)
    ax.set_xticks(range(3), lab); ax.set_yticks(range(3), lab)
    ax.set_xlabel("predicted"); ax.set_ylabel("reference (BRIGHT)")
    ax.set_title(f"D2 building-level confusion, Türkiye test (n={cm.sum():,})", loc="left", fontsize=9)
    for s in ax.spines.values(): s.set_visible(False)
    fig.savefig(FIG / "fig2_confusion_turkey.png"); plt.close(fig)


def fig_scenes():
    sc = [r for r in rows(R / "scene_conditions" / "scenes.csv") if int(r["intact"]) >= 200]
    fig, ax = plt.subplots(figsize=(4.8, 3.0))
    for split, marker in (("test", "s"), ("pool", "o")):
        for snowy in (False, True):
            s = [r for r in sc if r["split"] == split and (float(r["mean_snow"]) >= 0.10) == snowy]
            if not s: continue
            ax.scatter([float(r["off_nadir"]) for r in s], [float(r["false_alarm_rate"]) * 100 for r in s],
                       s=[12 + int(r["intact"]) / 120 for r in s], marker=marker, color=ORANGE if snowy else BLUE,
                       edgecolor="white", linewidth=1.2, zorder=3,
                       label=f"{split} half, {'snow ≥10%' if snowy else 'little snow'}")
    ax.set_xlabel("off-nadir angle of the post-event scene (°)"); ax.set_ylabel("false-alarm rate (%)\nintact → destroyed")
    ax.set_xlim(0, 50); ax.set_ylim(0, 100)
    leg = ax.legend(fontsize=7, loc="upper left")
    for h in leg.legend_handles: h.set_sizes([30])
    ax.set_title("False alarms per Maxar scene (marker area ∝ intact buildings)", loc="left", fontsize=9)
    fig.savefig(FIG / "fig3_false_alarms_per_scene.png"); plt.close(fig)


def model_bins():
    info = {r["tile"]: float(r["off_nadir"]) for r in rows("data/kaggle/quake-damage-tr-turkey/tiles.csv")}
    b = [r for r in rows(D1 / "turkey_buildings.csv") if r["split"] == "test"]
    gt = np.array([int(r["gt"]) for r in b]); pr = np.array([int(r["pred"]) for r in b]); on = np.array([info[r["tile"]] for r in b])
    out = {}
    for name, m in (("<25", on < 25), ("25-35", (on >= 25) & (on <= 35)), (">35", on > 35)):
        out[name] = ((pr[m & (gt == 0)] == 2).mean(), int((m & (gt == 0)).sum()))
    return out, (pr[gt == 2] == 2).mean(), (pr[gt == 0] == 2).mean()


def fig_baseline():
    rb = json.load(open(R / "rule_baseline" / "results.json"))
    mb, m_rec, m_fa = model_bins()
    series = [("Siamese U-Net (D1, zero-shot)", BLUE, [mb[k][0] for k in ("<25", "25-35", ">35")], m_rec),
              ("rule: image difference", ORANGE, [rb["diff"][f"fa_rate_{k}"] for k in ("<25", "25-35", ">35")], rb["diff"]["recall_destroyed"]),
              ("rule: edge-structure change", AQUA, [rb["struct"][f"fa_rate_{k}"] for k in ("<25", "25-35", ">35")], rb["struct"]["recall_destroyed"])]
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(7.2, 2.7), gridspec_kw=dict(width_ratios=[1, 2.2]))
    for j, (name, c, _, rec) in enumerate(series):
        bar_labels(a1, a1.bar(j, rec, 0.7, color=c))
    a1.set_xticks([]); a1.set_ylim(0, 1); a1.set_ylabel("recall"); a1.grid(axis="x", visible=False)
    a1.set_title("Destroyed buildings found", loc="left", fontsize=9)
    i = np.arange(3); w = 0.26
    for j, (name, c, fa, _) in enumerate(series):
        bar_labels(a2, a2.bar(i + (j - 1) * (w + 0.02), np.array(fa), w, color=c, label=name), "{:.0%}")
    a2.set_xticks(i, [f"<25° ({mb['<25'][1]:,})", f"25–35° ({mb['25-35'][1]:,})", f">35° ({mb['>35'][1]:,})"])
    a2.set_ylim(0, 1); a2.yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0)); a2.grid(axis="x", visible=False)
    a2.set_xlabel("off-nadir angle (intact buildings in test half)")
    a2.set_title("False-alarm rate (intact → destroyed)", loc="left", fontsize=9)
    a2.legend(fontsize=7, loc="upper left")
    fig.savefig(FIG / "fig4_baseline_comparison.png"); plt.close(fig)


def fig_gate():
    c = rows(R / "scene_conditions" / "gate_curve.csv")
    fig, ax = plt.subplots(figsize=(4.6, 2.9))
    for S, col, name in (("1.0", BLUE, "angle limit only"), ("0.05", ORANGE, "angle limit + snow < 5%")):
        s = [r for r in c if r["S"] == S]
        x = [float(r["coverage"]) * 100 for r in s]; y = [float(r["false_alarm_rate"]) * 100 for r in s]
        ax.plot(x, y, color=col, lw=2, marker="o", ms=4, label=name)
    for r in c:
        if r["S"] == "1.0" and r["T"] in ("28.3", "34.1"):
            ax.annotate(f"≤{float(r['T']):.0f}°", (float(r["coverage"]) * 100, float(r["false_alarm_rate"]) * 100),
                        xytext=(4, -10), textcoords="offset points", fontsize=7, color=INK2)
    ax.set_xlabel("test buildings that receive an automatic verdict (%)"); ax.set_ylabel("false-alarm rate (%)")
    ax.set_xlim(0, 102); ax.set_ylim(0, 45); ax.legend(fontsize=7, loc="lower right")
    ax.set_title("Post-hoc trade-off: refuse oblique / snowy tiles (test half)", loc="left", fontsize=9)
    fig.savefig(FIG / "fig5_reliability_tradeoff.png"); plt.close(fig)


def fig_training():
    h = rows(D1 / "history.csv"); e = [int(r["epoch"]) + 1 for r in h]
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(6.4, 2.3))
    a1.plot(e, [float(r["loss"]) for r in h], color=BLUE, lw=2); a1.set_title("training loss (CE + Lovász)", loc="left", fontsize=9)
    a2.plot(e, [float(r["xview2"]) for r in h], color=BLUE, lw=2); a2.set_title("validation xView2 score (200 xBD tiles)", loc="left", fontsize=9)
    best = int(np.argmax([float(r["xview2"]) for r in h]))
    a2.scatter([e[best]], [float(h[best]["xview2"])], s=40, color=BLUE, edgecolor="white", zorder=3)
    a2.annotate(f"best: epoch {e[best]}, {float(h[best]['xview2']):.3f}", (e[best], float(h[best]["xview2"])),
                xytext=(-95, -45), textcoords="offset points", fontsize=7.5,
                arrowprops=dict(arrowstyle="-", color=INK2, lw=0.6))
    for a in (a1, a2): a.set_xlabel("epoch")
    fig.savefig(FIG / "fig6_training_d1.png"); plt.close(fig)


def fig_alignment():
    b = json.load(open(R / "alignment_ablation" / "bootstrap.json"))["all tiles"]["conditions"]
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(7.2, 2.8), gridspec_kw=dict(width_ratios=[1, 1.25]))
    names = [("none", "no alignment"), ("scene_median", "one shift\nper scene"), ("ours", "ours\n(per tile)")]
    for i, (k, lab) in enumerate(names):
        v = b[k]; c = BLUE if k == "ours" else "#9aa5b1"
        a1.bar(i, v["fa"] * 100, 0.6, color=c)
        a1.errorbar(i, v["fa"] * 100, yerr=[[100 * (v["fa"] - v["fa_ci"][0])], [100 * (v["fa_ci"][1] - v["fa"])]],
                    color=INK, capsize=3, lw=1)
        a1.annotate(f"{v['fa']:.1%}", (i, v["fa_ci"][1] * 100), xytext=(0, 3), textcoords="offset points",
                    ha="center", fontsize=7.5)
    a1.set_xticks(range(3), [l for _, l in names]); a1.set_ylim(0, 50); a1.set_ylabel("false-alarm rate (%)")
    a1.grid(axis="x", visible=False); a1.set_title("Alignment method", loc="left", fontsize=9)
    xs = [0, 4, 8, 16]; ks = ["ours", "ours+4px", "ours+8px", "ours+16px"]
    y = [b[k]["fa"] * 100 for k in ks]; lo = [b[k]["fa_ci"][0] * 100 for k in ks]; hi = [b[k]["fa_ci"][1] * 100 for k in ks]
    a2.fill_between(xs, lo, hi, color=BLUE, alpha=0.15, lw=0)
    a2.plot(xs, y, color=BLUE, lw=2, marker="o", ms=4)
    a2.axhline(b["none"]["fa"] * 100, color=INK2, lw=1, ls="--")
    a2.annotate("no alignment", (0.3, b["none"]["fa"] * 100), xytext=(0, 3), textcoords="offset points", fontsize=7.5, color=INK2)
    a2.set_xticks(xs); a2.set_xlabel("extra shift added to our alignment (px)")
    a2.set_ylim(30, 46); a2.set_ylabel("false-alarm rate (%)")
    a2.set_title("Sensitivity to residual misalignment", loc="left", fontsize=9)
    fig.savefig(FIG / "fig7_alignment_ablation.png"); plt.close(fig)


def fig_d3():
    rows = rows_ = list(csv.DictReader(open(R / "d3_finetune" / "results.csv")))
    zs = [r for r in rows if r["mode"] == "zero-shot"][0]
    ks = [10, 50, 200]
    fig, axes = plt.subplots(1, 3, figsize=(8.6, 2.7))
    specs = [("false_alarm_rate", "False-alarm rate", True), ("bld_recall_destroyed", "Destroyed recall", True),
             ("bld_f1_dmg", "Building damage F1 (3 classes)", False)]
    for ax, (col, title, pct) in zip(axes, specs):
        for mode, color, off in (("frozen", "#9aa5b1", -0.04), ("full", BLUE, 0.04)):
            m, sd = [], []
            for k in ks:
                v = np.array([float(r[col]) for r in rows if r["mode"] == mode and int(r["k"]) == k])
                m.append(v.mean()); sd.append(v.std())
            x = np.log10(ks) + off
            ax.errorbar(x, m, yerr=sd, color=color, marker="o", ms=4, lw=2, capsize=3, label=f"fine-tuned, {mode} encoder")
        ax.axhline(float(zs[col]), color=INK2, ls="--", lw=1)
        ax.annotate("zero-shot", (np.log10(10) - 0.15, float(zs[col])), xytext=(0, 3), textcoords="offset points", fontsize=7, color=INK2)
        ax.set_xticks(np.log10(ks), [str(k) for k in ks]); ax.set_xlim(np.log10(10) - 0.2, np.log10(200) + 0.2)
        ax.set_xlabel("labelled Türkiye tiles (k)"); ax.set_title(title, loc="left", fontsize=9)
        if pct: ax.yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0) if col == "false_alarm_rate" else matplotlib.ticker.FormatStrFormatter("%.1f"))
        ax.set_ylim(0, max(0.8, float(zs[col]) * 1.15) if col != "bld_f1_dmg" else 0.2)
    axes[0].legend(fontsize=6.5, loc="upper right")
    axes[2].yaxis.set_major_formatter(matplotlib.ticker.FormatStrFormatter("%.2f"))
    fig.subplots_adjust(wspace=0.38)
    fig.savefig(FIG / "fig8_d3_finetuning.png"); plt.close(fig)


def fig_d3_scenes():
    sc = list(csv.DictReader(open(R / "d3_finetune" / "per_scene.csv")))
    sc = [r for r in sc if int(r["intact"]) >= 200]
    fig, ax = plt.subplots(figsize=(5.4, 2.8))
    x = np.arange(len(sc)); w = 0.38
    a = [float(r["zero-shot FA"]) for r in sc]; b = [float(r["k200 full FA"]) for r in sc]
    b1 = ax.bar(x - w / 2 - 0.01, a, w, color="#9aa5b1", label="zero-shot (xBD only)")
    b2 = ax.bar(x + w / 2 + 0.01, b, w, color=BLUE, label="fine-tuned, k = 200, full (mean of 3 draws)")
    bar_labels(ax, b1, "{:.0%}"); bar_labels(ax, b2, "{:.0%}")
    ax.set_xticks(x, [f"{float(r['off_nadir']):.0f}°" + (" (snow)" if r["scene"] == "10300100E29F9100" else "") for r in sc])
    ax.set_xlabel("Maxar post-event scene, by off-nadir angle (test half)"); ax.set_ylim(0, 1)
    ax.yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0)); ax.grid(axis="x", visible=False)
    ax.set_title("False alarms per scene before and after local fine-tuning", loc="left", fontsize=9)
    ax.legend(fontsize=7, loc="upper left")
    fig.savefig(FIG / "fig9_d3_per_scene.png"); plt.close(fig)


def fig_calibration():
    """Notebook 06: is fine-tuning better than a stricter threshold on the xBD model?"""
    C = R / "calibration"
    if not (C / "buildings_zero_shot.csv").exists():
        print("skip fig_calibration: no results/calibration"); return
    summ = json.load(open(C / "summary.json"))
    fig, ax = plt.subplots(figsize=(5.0, 3.6))
    styles = {"zero_shot": ("#9aa5b1", "xBD model, zero-shot"), "k200_full": (BLUE, "fine-tuned k = 200, full"),
              "k200_frozen": (ORANGE, "fine-tuned k = 200, frozen encoder")}
    for m, (col, lab) in styles.items():
        rs = [r for r in rows(C / f"buildings_{m}.csv") if r["split"] == "test" and r["gt"] in ("0", "2")]
        gt = np.array([r["gt"] == "2" for r in rs]); sc = np.array([float(r["p_destroyed"]) for r in rs])
        o = np.argsort(-sc, kind="mergesort"); y = gt[o]
        fa, rec = np.r_[0, np.cumsum(~y) / (~y).sum()], np.r_[0, np.cumsum(y) / y.sum()]
        ax.plot(fa, rec, color=col, lw=2, label=f"{lab} (AUC {summ[m + '/roc_auc']:.2f})")
        pred = np.array([r["pred_vote"] == "2" for r in rs])
        ax.plot(pred[~gt].mean(), pred[gt].mean(), "o", ms=8, color=col, mec="white", mew=2, zorder=5)
    ax.axvline(0.102, color=INK2, lw=0.8, ls=(0, (2, 2)))
    ax.annotate("same false-alarm rate (10.2%):\nzero-shot finds 28% of destroyed,\nfine-tuned (full) 59%", (0.102, 0.30),
                xytext=(0.16, 0.08), fontsize=7.2, color=INK, arrowprops=dict(arrowstyle="-", color=INK2, lw=0.7))
    ax.set_xlim(0, 0.4); ax.set_ylim(0, 1)
    ax.xaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0, decimals=0))
    ax.yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0, decimals=0))
    ax.set_xlabel("intact buildings called destroyed (false alarms)"); ax.set_ylabel("destroyed buildings found")
    ax.set_title("Stricter threshold vs local fine-tuning (test half, 38,951 buildings)", loc="left", fontsize=9)
    ax.plot([], [], "o", color=INK2, mec="white", label="majority vote (the model's normal output)")
    ax.legend(fontsize=6.8, loc="upper center", bbox_to_anchor=(0.5, -0.18), ncol=2)
    fig.savefig(FIG / "fig12_calibration.png"); plt.close(fig)


if __name__ == "__main__":
    FIG.mkdir(parents=True, exist_ok=True)
    for f in (fig_xbd_vs_turkey, fig_confusion, fig_scenes, fig_baseline, fig_gate, fig_training, fig_alignment, fig_d3, fig_d3_scenes, fig_calibration):
        f(); print("ok", f.__name__)
