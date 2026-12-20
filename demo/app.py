"""Offline demo: building damage map for the 6 February 2023 Kahramanmaraş earthquake.

Runs the trained Siamese U-Net (ONNX, CPU) on BRIGHT pre-event / Maxar post-event tiles and shows the
result next to the BRIGHT reference labels, with a reliability notice for oblique or snowy images.

    pip install -r demo/requirements.txt
    python demo/app.py                    # opens http://127.0.0.1:8000, API docs at /docs
    docker compose up                     # the same in a container (see Dockerfile)

Every folder can also be set with an environment variable (QD_DATA, QD_MODELS, QD_RESULTS, QD_CACHE);
the container uses them.

Inputs (all already in the repository folder after the earlier steps):
    data/kaggle/quake-damage-tr-turkey/   tiles.csv + pre/ post/ target/ GeoTIFFs (scripts/package_kaggle.py)
    models/*.onnx                         exported with scripts/export_onnx.py
    results/...                           split, snow fractions and per-scene false-alarm rates (optional);
                                          operational/capacity_ranking.json for the team-capacity slider
"""
from __future__ import annotations

import argparse
import csv
import io
import json
import os
import threading
import time
import webbrowser
from collections import defaultdict
from functools import lru_cache
from pathlib import Path

import numpy as np
import onnxruntime as ort
import rasterio
import rasterio.errors
import rasterio.features
import rasterio.warp
import uvicorn
from fastapi import FastAPI, HTTPException, Query
from fastapi.openapi.docs import get_swagger_ui_html
from fastapi.responses import FileResponse, HTMLResponse, JSONResponse, Response
from fastapi.staticfiles import StaticFiles
from PIL import Image
from scipy import ndimage

ROOT = Path(__file__).resolve().parents[1]
DEMO = Path(__file__).resolve().parent
MEAN = np.array([0.485, 0.456, 0.406], np.float32) * 255
STD = np.array([0.229, 0.224, 0.225], np.float32) * 255
CLASS_RGB = {1: (46, 158, 143), 2: (233, 162, 59), 3: (210, 55, 60)}      # intact, damaged, destroyed
BANDS = (("clear", 0, 28), ("mixed", 28, 35), ("oblique", 35, 90))        # off-nadir bands of the analysis

VERSION = "1.2.0"
env = os.environ.get
ap = argparse.ArgumentParser(description="Offline building-damage demo (FastAPI + ONNX Runtime, CPU).")
ap.add_argument("--data", default=env("QD_DATA", str(ROOT / "data" / "kaggle" / "quake-damage-tr-turkey")))
ap.add_argument("--models", default=env("QD_MODELS", str(ROOT / "models")))
ap.add_argument("--results", default=env("QD_RESULTS", str(ROOT / "results")))
ap.add_argument("--cache", default=env("QD_CACHE", str(DEMO / "cache")))
ap.add_argument("--host", default=env("QD_HOST", "127.0.0.1"), help="0.0.0.0 inside a container")
ap.add_argument("--port", type=int, default=int(env("QD_PORT", "8000")))
ap.add_argument("--no-browser", action="store_true")
ap.add_argument("--no-prewarm", action="store_true", help="do not build the offline basemap thumbnails in the background")
ARGS, _ = ap.parse_known_args()
DATA, MODELS, RESULTS, CACHE = (Path(p) for p in (ARGS.data, ARGS.models, ARGS.results, ARGS.cache))


def read_csv(path: Path) -> list[dict]:
    if not path.exists():
        return []
    with open(path, encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def band_of(angle: float) -> str:
    return next(name for name, lo, hi in BANDS if lo <= angle < hi)


# ---------------------------------------------------------------- tile index (built once at start-up)
def build_index() -> tuple[dict, dict]:
    if not (DATA / "tiles.csv").exists():
        raise SystemExit(f"tiles.csv not found in {DATA} - pass --data <folder of the unzipped Türkiye package>")
    snow = {r["tile"]: float(r["snow_fraction"]) for r in read_csv(RESULTS / "scene_conditions" / "tile_quality.csv")}
    split, evals = {}, defaultdict(lambda: np.zeros((3, 3), int))
    for r in read_csv(RESULTS / "d1_siamese_r34" / "turkey_buildings.csv"):     # D2 evaluation of the xBD model
        split[r["tile"]] = r["split"]
        evals[r["tile"]][int(r["gt"]), int(r["pred"])] += 1
    tiles = {}
    # notebook 05, per test tile: the xBD model without alignment ("none") and with ours
    ablation = defaultdict(dict)
    for r in read_csv(RESULTS / "alignment_ablation" / "per_tile.csv"):
        if r["condition"] in ("none", "ours"):
            ablation[r["tile"]][r["condition"]] = [int(r[k]) for k in ("intact", "false_alarms", "destroyed", "destroyed_found")]
    for r in read_csv(DATA / "tiles.csv"):
        t, angle = r["tile"], float(r["off_nadir"])
        cm = evals.get(r["tile"])
        south, north = float(r["south"]), float(r["north"])
        tiles[t] = dict(
            id=t, number=int(t.rsplit("_", 1)[1]), bounds=[[float(r["south"]), float(r["west"])],
                                                           [float(r["north"]), float(r["east"])]],
            scene=r["catalog_id"], date=r["post_date"], off_nadir=angle, band=band_of(angle),
            snow=snow.get(t), split=split.get(t, "unused"), align=r["align_source"],
            shift_px=round(float(np.hypot(float(r["dy"]), float(r["dx"]))), 1),
            dy=round(float(r["dy"]), 2), dx=round(float(r["dx"]), 2),
            pixel_m=round((north - south) * 111_320 / 1024, 3),          # approximate, for shifts in m; areas use pixel_area()
            ablation=ablation.get(t) or None,
            reference={k: int(float(r[f"px_{k}"])) for k in ("intact", "damaged", "destroyed")},
            d2=None if cm is None else dict(buildings=int(cm.sum()), intact=int(cm[0].sum()), false_alarms=int(cm[0, 2]),
                                            destroyed=int(cm[2].sum()), destroyed_found=int(cm[2, 2])))
    # false-alarm range of the analysed scenes in each band (results/scene_conditions/scenes.csv)
    # (pool and test rows of the same scene are merged, weighted by intact buildings)
    per_scene = defaultdict(lambda: [0.0, 0.0, 0.0])           # angle, intact, false alarms
    for r in read_csv(RESULTS / "scene_conditions" / "scenes.csv"):
        s = per_scene[r["scene"]]; n = int(r["intact"])
        s[0] = float(r["off_nadir"]); s[1] += n; s[2] += n * float(r["false_alarm_rate"])
    bands = {name: dict(lo=lo, hi=hi, scenes=0, fa_min=None, fa_max=None) for name, lo, hi in BANDS}
    for angle, intact, fas in per_scene.values():
        if intact < 200:
            continue
        b = bands[band_of(angle)]; fa = round(fas / intact, 4)
        b["scenes"] += 1
        b["fa_min"] = fa if b["fa_min"] is None else min(b["fa_min"], fa)
        b["fa_max"] = fa if b["fa_max"] is None else max(b["fa_max"], fa)
    return tiles, bands


# per-building predictions of the evaluation runs (notebooks 03 and 04), for the damage overview map;
# a model without such a file still runs, it just has no overview layer
EVAL_FILES = {
    "d1_xbd_zero_shot": RESULTS / "d1_siamese_r34" / "turkey_buildings.csv",
    "d3_turkey_k200_full": RESULTS / "d3_finetune" / "buildings_k200_full_s0.csv",
    "d4_minor_intact": RESULTS / "d4_minor_intact" / "turkey_buildings.csv",
}


def build_overview(tiles: dict) -> dict:
    """tile -> [buildings, reference destroyed, predicted destroyed, intact called destroyed, destroyed found]."""
    models = {}
    for name, path in EVAL_FILES.items():
        per = defaultdict(lambda: [0, 0, 0, 0, 0])
        for r in read_csv(path):
            g, p = int(r["gt"]), int(r["pred"]); v = per[r["tile"]]
            v[0] += 1; v[1] += g == 2; v[2] += p == 2; v[3] += (g == 0) and (p == 2); v[4] += (g == 2) and (p == 2)
        if per:
            models[name] = {t: [int(x) for x in v] for t, v in per.items()}
    reference = {}
    for m in models.values():
        for t, v in m.items():
            reference.setdefault(t, v[:2])
    summary = {}
    for name, m in models.items():
        test = [v for t, v in m.items() if tiles.get(t, {}).get("split") == "test"]
        tot = np.array(test).sum(0) if test else np.zeros(5, int)
        summary[name] = dict(tiles=len(test), buildings=int(tot[0]), reference_destroyed=int(tot[1]),
                             predicted_destroyed=int(tot[2]), false_alarms=int(tot[3]), destroyed_found=int(tot[4]))
    return dict(models=models, reference=reference, summary=summary)


# demo model -> probability ranking saved by scripts/operational_analysis.py (D4 has none)
CAPACITY_MODELS = {"d1_xbd_zero_shot": "zero_shot", "d3_turkey_k200_full": "k200_full"}


def build_capacity() -> dict | None:
    """First 2,000 buildings of each model's ranking by probability of destroyed: [tile, destroyed or not]."""
    path = RESULTS / "operational" / "capacity_ranking.json"
    if not path.exists():
        return None
    d = json.loads(path.read_text())
    models = {}
    for demo, name in CAPACITY_MODELS.items():
        if name in d:
            tiles = d[name]["tiles"]
            models[demo] = [[tiles[r[0]], r[2]] for r in d[name]["rank"]]
    return dict(models=models, destroyed_total=d["destroyed_total"], buildings=d["buildings"])


def _json(path: Path):
    try:
        return json.loads(path.read_text())
    except (OSError, ValueError):
        return None


def _csv(path: Path) -> list[dict]:
    try:
        with open(path, newline="") as f:
            return list(csv.DictReader(f))
    except OSError:
        return []


def _f(x):
    try:
        v = float(x)
        return None if v != v else round(v, 5)            # NaN -> null
    except (TypeError, ValueError):
        return None


def build_results() -> dict:
    """The numbers behind the Results and Method pages, read from results/ (each block is optional)."""
    out: dict = {}
    d3 = {(r["k"], r["mode"]): r for r in _csv(RESULTS / "d3_finetune" / "summary.csv")}
    d4 = _json(RESULTS / "d4_minor_intact" / "comparison.json")
    xbd = {r.get("event"): r for r in _csv(RESULTS / "d1_siamese_r34" / "test_xbd.csv")}
    if d3:
        def row(key, r, draws):
            return dict(key=key, draws=draws, xview2=_f(r["px_xview2_mean"]),
                        fa=_f(r["false_alarm_rate_mean"]), fa_sd=_f(r["false_alarm_rate_std"]),
                        recall=_f(r["bld_recall_destroyed_mean"]), recall_sd=_f(r["bld_recall_destroyed_std"]),
                        precision=_f(r["bld_precision_destroyed_mean"]),
                        f1=_f(r["bld_f1_dmg_mean"]), f1_sd=_f(r["bld_f1_dmg_std"]))
        models = []
        if ("0", "zero-shot") in d3:
            models.append(row("d1", d3[("0", "zero-shot")], 1))
        if d4:
            o = d4["overall"]["D4"]
            models.append(dict(key="d4", draws=1, xview2=None, fa=_f(o["false_alarm_rate"]), fa_sd=0,
                               recall=_f(o["recall_destroyed"]), recall_sd=0, precision=_f(o["precision_destroyed"]),
                               f1=_f(o["damage_f1"]), f1_sd=0))
        for mode in ("frozen", "full"):
            if ("200", mode) in d3:
                models.append(row(f"d3_{mode}", d3[("200", mode)], int(d3[("200", mode)]["draws"])))
        out["models"] = models
        out["k_curve"] = [dict(k=int(k), mode=m, fa=_f(r["false_alarm_rate_mean"]), fa_sd=_f(r["false_alarm_rate_std"]),
                               recall=_f(r["bld_recall_destroyed_mean"]), recall_sd=_f(r["bld_recall_destroyed_std"]),
                               f1=_f(r["bld_f1_dmg_mean"]), f1_sd=_f(r["bld_f1_dmg_std"]))
                          for (k, m), r in d3.items()]
    if "ALL" in xbd:
        out["xbd_xview2"] = _f(xbd["ALL"]["xview2"])
    snow = {r["scene"]: r for r in _csv(RESULTS / "scene_conditions" / "scenes.csv") if r["split"] == "test"}
    per = _csv(RESULTS / "d3_finetune" / "per_scene.csv")
    if per:
        out["scenes"] = [dict(scene=r["scene"], off_nadir=_f(r["off_nadir"]), intact=int(r["intact"]),
                              destroyed=int(r["destroyed"]), zero_fa=_f(r["zero-shot FA"]), zero_recall=_f(r["zero-shot R"]),
                              ft_fa=_f(r["k200 full FA"]), ft_recall=_f(r["k200 full R"]),
                              date=snow.get(r["scene"], {}).get("post_date"), snow=_f(snow.get(r["scene"], {}).get("mean_snow")))
                         for r in per]
    for name in ("capacity", "review", "size"):
        v = _json(RESULTS / "operational" / f"{name}.json")
        if v is not None:
            out[name] = v
    b = _json(RESULTS / "alignment_ablation" / "bootstrap.json")
    if b:
        a = b["all tiles"]
        out["alignment"] = dict(conditions={k: a["conditions"][k] for k in ("none", "scene_median", "ours") if k in a["conditions"]},
                                diff=a["differences"].get("ours - none"))
    rb = _json(RESULTS / "rule_baseline" / "results.json")
    if rb:
        out["rules"] = {k: dict(fa=_f(v.get("false_alarm_rate")), recall=_f(v.get("recall_destroyed")), f1=_f(v.get("f1_dmg")))
                        for k, v in rb.items()}
    cal = _json(RESULTS / "calibration" / "summary.json")
    if cal:
        out["roc_auc"] = {k.split("/")[0]: _f(v) for k, v in cal.items() if k.endswith("/roc_auc")}
    g = _json(RESULTS / "explain" / "offsets.json")
    if g:
        out["gradcam"] = g
    return out


FIGURES = {"gradcam": "fig16_gradcam.png", "pipeline": "fig11_pipeline.png", "gallery": "fig10_error_gallery.png"}

TILES, BANDS_INFO = build_index()
OVERVIEW = build_overview(TILES)
CAPACITY = build_capacity()
TAGS = [
    dict(name="status", description="Is the demo up, and what data and models does it see?"),
    dict(name="tiles", description="Tile index, images and reference labels (BRIGHT, Maxar Open Data)."),
    dict(name="models", description="Run a model on a tile (ONNX Runtime, CPU, a few seconds) and read its results."),
    dict(name="buildings", description="Building-level verdicts, also as GeoJSON for QGIS or Google Earth."),
]
app = FastAPI(
    title="Kahramanmaraş 2023 building-damage demo",
    version=VERSION,
    description=(
        "Offline API behind the demo of the CEN 455 graduation project *Post-earthquake building damage "
        "assessment from satellite images, adapted to Türkiye* (Mehmet Alper TUĞTEKİN).\n\n"
        "A Siamese U-Net compares a pre-event and a post-event image of a 1024 × 1024 px tile (about 330 m) "
        "and labels every building intact, damaged or destroyed. Tiles are named like "
        "`turkey-earthquake_00000918`; model names are the ONNX files in `models/` "
        "(e.g. `d1_xbd_zero_shot`, `d3_turkey_k200_full`).\n\n"
        "Research prototype: every *destroyed* call should be checked by a person. Imagery: Maxar Open Data "
        "(CC BY-NC 4.0); labels: BRIGHT (CC BY-NC 4.0)."),
    openapi_tags=TAGS, docs_url=None, redoc_url=None,
    license_info=dict(name="Code: MIT; data and models: non-commercial (see DATA_LICENSES.md)"),
)


def tile_or_404(tile: str) -> dict:
    if tile not in TILES:
        raise HTTPException(404, f"unknown tile {tile}")
    return TILES[tile]


def model_or_404(model: str) -> str:
    """Only names of ONNX files in the model folder are accepted, so a path segment such as `..`
    can never reach the cache folder's parent."""
    if model not in model_files():
        raise HTTPException(404, f"unknown model {model}")
    return model


@lru_cache(maxsize=64)
def read_rgb(tile: str, kind: str) -> np.ndarray:
    suffix = {"pre": "pre_disaster", "post": "post_disaster"}[kind]
    with rasterio.open(DATA / kind / f"{tile}_{suffix}.tif") as s:
        return s.read([1, 2, 3]).transpose(1, 2, 0)


@lru_cache(maxsize=64)
def read_reference(tile: str) -> np.ndarray:
    with rasterio.open(DATA / "target" / f"{tile}_building_damage.tif") as s:
        return s.read(1)


@lru_cache(maxsize=None)
def pixel_area(tile: str) -> float:
    """Area of one pixel in m², from the label GeoTIFF's own grid (UTM metres for the BRIGHT tiles)."""
    with rasterio.open(DATA / "target" / f"{tile}_building_damage.tif") as s:
        return abs(s.transform.a * s.transform.e) if s.crs and s.crs.is_projected else tile_or_404(tile)["pixel_m"] ** 2


@lru_cache(maxsize=32)
def components(tile: str) -> tuple[np.ndarray, list]:
    """Reference buildings as connected components (same labelling as the evaluation) and their slices."""
    comp, _ = ndimage.label(read_reference(tile) > 0)
    return comp, ndimage.find_objects(comp)


def png(rgba: np.ndarray) -> bytes:
    buf = io.BytesIO(); Image.fromarray(rgba).save(buf, "PNG", optimize=True)
    return buf.getvalue()


def colour(mask: np.ndarray, alpha: int = 255) -> bytes:
    rgba = np.zeros((*mask.shape, 4), np.uint8)
    for c, rgb in CLASS_RGB.items():
        rgba[mask == c] = (*rgb, alpha)
    buf = io.BytesIO(); Image.fromarray(rgba).save(buf, "PNG", optimize=True)
    return buf.getvalue()


# ---------------------------------------------------------------- model
def model_files() -> dict[str, Path]:
    return {p.stem: p for p in sorted(MODELS.glob("*.onnx"))}


@lru_cache(maxsize=4)
def session(name: str) -> ort.InferenceSession:
    path = model_files().get(name)
    if path is None:
        raise HTTPException(404, f"model {name} not found in {MODELS}")
    return ort.InferenceSession(str(path), providers=["CPUExecutionProvider"])


def building_verdicts(ref: np.ndarray, prob: np.ndarray, comp: np.ndarray, objects: list):
    """Building-level vote inside each reference footprint (same rule as the D2/D3 evaluation).

    Returns a mask where every footprint is painted with the model's class (1-3), the 3x3 confusion
    matrix (rows reference, columns model; intact, damaged, destroyed) and, per building, the mean
    damage-class probabilities (intact, damaged, destroyed; rescaled to sum to 1) with its class."""
    dmg = prob[1:] / np.clip(prob[1:].sum(0, keepdims=True), 1e-6, None)
    votes = dmg.argmax(0)
    painted, cm, per = np.zeros(ref.shape, np.uint8), np.zeros((3, 3), int), []
    for k, sl in enumerate(objects, 1):
        m = comp[sl] == k
        gt = int(np.bincount(ref[sl][m], minlength=4)[1:4].argmax())
        v = np.bincount(votes[sl][m], minlength=3); top = np.flatnonzero(v == v.max())
        mean = dmg[:, sl[0], sl[1]][:, m].mean(1)
        pred = int(top[np.argmax(mean[top])])
        cm[gt, pred] += 1
        painted[sl][m] = pred + 1
        per.append([round(float(x), 3) for x in mean] + [pred])
    return painted, cm, per


LOCK = threading.Lock()          # one inference at a time keeps the laptop responsive


def predict(tile: str, model: str) -> dict:
    out = CACHE / model; out.mkdir(parents=True, exist_ok=True)
    meta = out / f"{tile}.json"
    if meta.exists():
        res = json.loads(meta.read_text())
        if "per_building" in res:                       # results cached by an older demo lack it: run again
            return res
    pre, post, ref = read_rgb(tile, "pre"), read_rgb(tile, "post"), read_reference(tile)
    x = lambda im: ((im.astype(np.float32) - MEAN) / STD).transpose(2, 0, 1)[None].copy()
    with LOCK:
        t0 = time.perf_counter()
        logits = session(model).run(None, {"pre": x(pre), "post": x(post)})[0][0]
        seconds = time.perf_counter() - t0
    e = np.exp(logits - logits.max(0, keepdims=True)); prob = e / e.sum(0, keepdims=True)
    pixels = prob.argmax(0).astype(np.uint8)
    comp, objects = components(tile)
    painted, cm, per = building_verdicts(ref, prob, comp, objects)
    (out / f"{tile}_pixels.png").write_bytes(colour(pixels))
    (out / f"{tile}_buildings.png").write_bytes(colour(painted))
    res = dict(tile=tile, model=model, seconds=round(seconds, 2), confusion=cm.tolist(),
               buildings=int(cm.sum()), predicted=cm.sum(0).tolist(), reference=cm.sum(1).tolist(),
               false_alarms=int(cm[0, 2]), destroyed_found=int(cm[2, 2]),
               agreement=round(float(np.trace(cm) / cm.sum()), 3) if cm.sum() else None,
               ran_at=time.strftime("%Y-%m-%d %H:%M:%S"), per_building=per)
    tmp = meta.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(res)); tmp.replace(meta)      # atomic: a reader never sees half a file
    return res


# ---------------------------------------------------------------- API
@app.get("/api/health", tags=["status"], summary="Health check")
def health() -> dict:
    """Used by the container's health check. `ok` is true when tiles and at least one model were found."""
    models = list(model_files())
    return dict(ok=bool(TILES) and bool(models), version=VERSION, tiles=len(TILES), models=models,
                runtime=f"onnxruntime {ort.__version__}, CPU")


@app.get("/api/meta", tags=["tiles"], summary="Everything the map needs at start-up")
def meta() -> JSONResponse:
    """Models, every tile (bounds, scene, viewing angle, snow, split, alignment shift, reference pixel counts,
    evaluation counts), the reliability bands, the damage overview per model and the team-capacity ranking."""
    return JSONResponse(dict(models=list(model_files()), tiles=list(TILES.values()), bands=BANDS_INFO,
                             overview=OVERVIEW, capacity=CAPACITY, runtime=f"onnxruntime {ort.__version__}, CPU"))


@app.get("/api/results", tags=["status"], summary="Evaluation results for the Results page")
def results() -> dict:
    """Model comparison on the Türkiye test half, fine-tuning curve, per-scene false alarms, team capacity,
    human review, building size, alignment effect, rule baseline, ROC-AUC and the Grad-CAM offset test,
    read from `results/`. Blocks whose files are missing are left out."""
    return build_results()


@app.get("/api/figure/{name}.png", tags=["status"], summary="A report figure (PNG)", response_class=FileResponse)
def figure(name: str) -> Response:
    """`name` is one of `gradcam`, `pipeline`, `gallery`."""
    path = RESULTS / "figures" / FIGURES.get(name, "-")
    if name not in FIGURES or not path.exists():
        raise HTTPException(404, f"figure {name} not found")
    return FileResponse(path, media_type="image/png", headers={"Cache-Control": "max-age=3600"})


@app.get("/api/image/{tile}/{kind}.jpg", tags=["tiles"], summary="Pre- or post-event image of a tile (JPEG)",
         response_class=FileResponse)
def image(tile: str, kind: str) -> Response:
    """`kind` is `pre` or `post`. The post-event image is already aligned to the pre-event grid."""
    tile_or_404(tile)
    if kind not in ("pre", "post"):
        raise HTTPException(404, "kind must be pre or post")
    path = CACHE / "images" / f"{tile}_{kind}.jpg"
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        Image.fromarray(read_rgb(tile, kind)).save(path, "JPEG", quality=88)
    return FileResponse(path, media_type="image/jpeg")


@app.get("/api/reference/{tile}.png", tags=["tiles"], summary="Reference damage labels of a tile (PNG)",
         response_class=FileResponse)
def reference(tile: str) -> Response:
    """Transparent PNG: teal intact, orange damaged, red destroyed (BRIGHT labels)."""
    tile_or_404(tile)
    path = CACHE / "reference" / f"{tile}.png"
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(colour(read_reference(tile)))
    return FileResponse(path, media_type="image/png")


@app.get("/api/prediction/{model}/{tile}", tags=["models"], summary="Saved result of a model on a tile")
def cached_prediction(model: str, tile: str) -> JSONResponse:
    """The summary saved by an earlier run, or `null` if the model has not been run on this tile yet."""
    tile_or_404(tile); model_or_404(model)
    meta_path = CACHE / model / f"{tile}.json"
    if not meta_path.exists():
        return JSONResponse(None)
    res = json.loads(meta_path.read_text()); res.pop("per_building", None)
    return JSONResponse(res)


@app.post("/api/predict/{model}/{tile}", tags=["models"], summary="Run a model on a tile")
def run_prediction(model: str, tile: str) -> JSONResponse:
    """Runs the model (or returns the saved run) and gives the building-level confusion matrix against the
    reference (rows reference, columns model; intact, damaged, destroyed), false alarms, destroyed buildings
    found and the inference time in seconds."""
    tile_or_404(tile); model_or_404(model)
    res = dict(predict(tile, model)); res.pop("per_building", None)
    return JSONResponse(res)


@app.get("/api/building/{tile}", tags=["buildings"], summary="The building at a point of a tile")
def building(tile: str, x: float = Query(..., ge=0, le=1, description="column, as a fraction of the tile width"),
             y: float = Query(..., ge=0, le=1, description="row, as a fraction of the tile height")) -> JSONResponse:
    """The reference building at (x, y) (fractions of the tile, 0-1), or the nearest one within 12 px,
    with every model's probabilities for it (models already run on this tile)."""
    tile_or_404(tile)
    comp, objects = components(tile)
    h, w = comp.shape
    r, c = int(np.clip(y * h, 0, h - 1)), int(np.clip(x * w, 0, w - 1))
    k = int(comp[r, c])
    if not k:
        y0, y1, x0, x1 = max(r - 12, 0), min(r + 13, h), max(c - 12, 0), min(c + 13, w)
        win = comp[y0:y1, x0:x1]
        if win.any():
            yy, xx = np.nonzero(win)
            i = int(np.argmin((yy + y0 - r) ** 2 + (xx + x0 - c) ** 2)); k = int(win[yy[i], xx[i]])
    if not k:
        return JSONResponse(None)
    sl = objects[k - 1]; m = comp[sl] == k
    ref_class = int(np.bincount(read_reference(tile)[sl][m], minlength=4)[1:4].argmax())
    models = {}
    for name in model_files():
        path = CACHE / name / f"{tile}.json"
        if not path.exists():
            continue
        res = json.loads(path.read_text())
        if "per_building" not in res:
            res = predict(tile, name)
        models[name] = res["per_building"][k - 1]
    return JSONResponse(dict(building=k, of=len(objects), reference=ref_class,
                             area_m2=round(float(m.sum()) * pixel_area(tile)),
                             box=[sl[0].start / h, sl[1].start / w, sl[0].stop / h, sl[1].stop / w], models=models))


@app.get("/api/outline/{tile}.png", tags=["tiles"], summary="Building outlines of a tile (PNG)",
         response_class=FileResponse)
def outline(tile: str) -> Response:
    """Reference footprint outlines in white, to see whether the post-event image sits on them."""
    tile_or_404(tile)
    path = CACHE / "outline" / f"{tile}.png"
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        inside = read_reference(tile) > 0
        edge = inside & ~ndimage.binary_erosion(inside, iterations=2)
        rgba = np.zeros((*inside.shape, 4), np.uint8); rgba[edge] = (255, 255, 255, 235)
        path.write_bytes(png(rgba))
    return FileResponse(path, media_type="image/png")


def thumbnail(tile: str, kind: str) -> Path:
    path = CACHE / "thumbs" / f"{tile}_{kind}.jpg"
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        rgb = read_rgb.__wrapped__(tile, kind)            # uncached: 1,113 tiles would fill the image cache
        Image.fromarray(rgb).resize((256, 256), Image.BILINEAR).save(path, "JPEG", quality=82)
    return path


@app.get("/api/thumb/{tile}/{kind}.jpg", tags=["tiles"], summary="256 px copy of a tile image (JPEG)",
         response_class=FileResponse)
def thumb(tile: str, kind: str) -> Response:
    """Small copy of a tile's image: the offline satellite basemap of the map."""
    tile_or_404(tile)
    if kind not in ("pre", "post"):
        raise HTTPException(404, "kind must be pre or post")
    try:
        return FileResponse(thumbnail(tile, kind), media_type="image/jpeg")
    except rasterio.errors.RasterioIOError:
        raise HTTPException(404, "image not found")


TOUR_TILES = ("turkey-earthquake_00000602", "turkey-earthquake_00000619", "turkey-earthquake_00000918")   # presentation mode


def prewarm() -> None:
    """In the background: run every model on the presentation-mode tiles, then build every basemap thumbnail
    once, so the guided tour and the offline map respond at once."""
    for tile in TOUR_TILES:
        for model in model_files():
            if tile in TILES:
                try:
                    predict(tile, model)
                except Exception as e:                  # a missing image must not stop the demo
                    print(f"prewarm {model} {tile}: {e}")
    n = 0
    for kind in ("post", "pre"):
        for tile in TILES:
            if (CACHE / "thumbs" / f"{tile}_{kind}.jpg").exists():
                continue
            try:
                thumbnail(tile, kind); n += 1
            except Exception:
                pass
    if n:
        print(f"basemap: {n} thumbnails ready")


@app.get("/api/overlay/{model}/{tile}/{layer}.png", tags=["models"], summary="A model's result as a map layer (PNG)",
         response_class=FileResponse)
def overlay(model: str, tile: str, layer: str) -> Response:
    """`layer` is `pixels` (class of every pixel) or `buildings` (one class per footprint). Run the model first."""
    tile_or_404(tile); model_or_404(model)
    path = CACHE / model / f"{tile}_{layer}.png"
    if layer not in ("pixels", "buildings") or not path.exists():
        raise HTTPException(404, "run the model on this tile first")
    return FileResponse(path, media_type="image/png")


CLASS_NAMES = ("intact", "damaged", "destroyed")


@lru_cache(maxsize=16)
def footprints(tile: str) -> list:
    """Reference footprints as lon/lat polygons (EPSG:4326), traced in the label GeoTIFF's own grid
    (UTM for the BRIGHT tiles) and then reprojected."""
    comp, objects = components(tile)
    with rasterio.open(DATA / "target" / f"{tile}_building_damage.tif") as s:
        tr, crs = s.transform, s.crs
    polys = {}
    for geom, k in rasterio.features.shapes(comp.astype(np.int32), mask=comp > 0, transform=tr, connectivity=4):
        k = int(k)
        if k not in polys or len(geom["coordinates"][0]) > len(polys[k]["coordinates"][0]):
            polys[k] = geom                     # a footprint touching itself only at a corner keeps its larger part
    if crs is not None and crs.to_epsg() != 4326:
        polys = {k: rasterio.warp.transform_geom(crs, "EPSG:4326", g, precision=7) for k, g in polys.items()}
    return [polys.get(k) for k in range(1, len(objects) + 1)]


@app.get("/api/buildings/{model}/{tile}.geojson", tags=["buildings"], summary="Every building of a tile as GeoJSON")
def buildings_geojson(model: str, tile: str) -> JSONResponse:
    """One polygon per reference footprint (lon/lat, EPSG:4326) with the model's verdict, its probabilities
    for intact / damaged / destroyed, the reference class and the area in m². Runs the model if needed.
    Opens directly in QGIS or geojson.io; meant for planning field visits, not as a final damage map."""
    t = tile_or_404(tile); model_or_404(model)
    res = predict(tile, model)
    comp, objects = components(tile)
    ref = read_reference(tile)
    feats = []
    for k, (geom, sl) in enumerate(zip(footprints(tile), objects), 1):
        if geom is None:
            continue
        m = comp[sl] == k
        pi, pd, px, cls = res["per_building"][k - 1]
        feats.append(dict(type="Feature", geometry=geom, properties=dict(
            tile=tile, building=k, model=model, verdict=CLASS_NAMES[cls],
            p_intact=pi, p_damaged=pd, p_destroyed=px,
            reference=CLASS_NAMES[int(np.bincount(ref[sl][m], minlength=4)[1:4].argmax())],
            area_m2=round(float(m.sum()) * pixel_area(tile)), scene=t["scene"], off_nadir=t["off_nadir"],
            reliable=t["band"] != "oblique" and (t["snow"] or 0) < 0.1)))
    return JSONResponse(dict(type="FeatureCollection", name=f"{tile}_{model}", features=feats),
                        media_type="application/geo+json",
                        headers={"Content-Disposition": f'inline; filename="{tile}_{model}.geojson"'})


@app.get("/docs", include_in_schema=False)
def docs() -> HTMLResponse:
    """Swagger UI served from the demo's own files, so the API docs work without internet."""
    return get_swagger_ui_html(openapi_url=app.openapi_url, title=f"{app.title} – API",
                               swagger_js_url="/static/vendor/swagger-ui/swagger-ui-bundle.js",
                               swagger_css_url="/static/vendor/swagger-ui/swagger-ui.css",
                               swagger_favicon_url="/static/vendor/swagger-ui/favicon-32x32.png")


@app.get("/favicon.ico", include_in_schema=False)
def favicon() -> Response:
    return FileResponse(DEMO / "static" / "img" / "favicon.svg", media_type="image/svg+xml")


@app.get("/", include_in_schema=False)
def index() -> Response:
    return FileResponse(DEMO / "static" / "index.html")


@app.middleware("http")
async def no_stale_pages(request, call_next):
    """The page and its own scripts and styles are always revalidated, so a browser never mixes a new
    page with a cached old style sheet after an update (the bundled vendor files may be cached)."""
    response = await call_next(request)
    path = request.url.path
    if path == "/" or (path.startswith("/static/") and not path.startswith("/static/vendor/")):
        response.headers["Cache-Control"] = "no-cache"
    return response


app.mount("/static", StaticFiles(directory=DEMO / "static"), name="static")

if __name__ == "__main__":
    url = f"http://127.0.0.1:{ARGS.port}"
    print(f"{len(TILES)} tiles, models: {', '.join(model_files()) or 'none - export one to models/*.onnx'}")
    print(f"open {url}  (API docs: {url}/docs; Ctrl+C to stop)")
    if not ARGS.no_browser:
        threading.Timer(1.5, lambda: webbrowser.open(url)).start()
    if not ARGS.no_prewarm:
        threading.Thread(target=prewarm, daemon=True).start()
    uvicorn.run(app, host=ARGS.host, port=ARGS.port, log_level="warning")
