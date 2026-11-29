"""Offline demo: building damage map for the 6 February 2023 Kahramanmaraş earthquake.

Runs the trained Siamese U-Net (ONNX, CPU) on BRIGHT pre-event / Maxar post-event tiles and shows the
result next to the BRIGHT reference labels, with a reliability notice for oblique or snowy images.

    pip install -r demo/requirements.txt
    python demo/app.py                    # opens http://127.0.0.1:8000

Inputs (all already in the repository folder after the earlier steps):
    data/kaggle/quake-damage-tr-turkey/   tiles.csv + pre/ post/ target/ GeoTIFFs (scripts/package_kaggle.py)
    models/*.onnx                         exported with scripts/export_onnx.py
    results/...                           split, snow fractions and per-scene false-alarm rates (optional)
"""
from __future__ import annotations

import argparse
import csv
import io
import json
import threading
import time
import webbrowser
from collections import defaultdict
from functools import lru_cache
from pathlib import Path

import numpy as np
import onnxruntime as ort
import rasterio
import uvicorn
from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse, JSONResponse, Response
from fastapi.staticfiles import StaticFiles
from PIL import Image
from scipy import ndimage

ROOT = Path(__file__).resolve().parents[1]
DEMO = Path(__file__).resolve().parent
MEAN = np.array([0.485, 0.456, 0.406], np.float32) * 255
STD = np.array([0.229, 0.224, 0.225], np.float32) * 255
CLASS_RGB = {1: (46, 158, 143), 2: (233, 162, 59), 3: (210, 55, 60)}      # intact, damaged, destroyed
BANDS = (("clear", 0, 28), ("mixed", 28, 35), ("oblique", 35, 90))        # off-nadir bands of the analysis

ap = argparse.ArgumentParser()
ap.add_argument("--data", default=str(ROOT / "data" / "kaggle" / "quake-damage-tr-turkey"))
ap.add_argument("--models", default=str(ROOT / "models"))
ap.add_argument("--results", default=str(ROOT / "results"))
ap.add_argument("--cache", default=str(DEMO / "cache"))
ap.add_argument("--port", type=int, default=8000)
ap.add_argument("--no-browser", action="store_true")
ARGS, _ = ap.parse_known_args()
DATA, MODELS, RESULTS, CACHE = (Path(p) for p in (ARGS.data, ARGS.models, ARGS.results, ARGS.cache))


def read_csv(path: Path) -> list[dict]:
    return list(csv.DictReader(open(path, encoding="utf-8"))) if path.exists() else []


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
    for r in read_csv(DATA / "tiles.csv"):
        t, angle = r["tile"], float(r["off_nadir"])
        cm = evals.get(r["tile"])
        tiles[t] = dict(
            id=t, number=int(t.rsplit("_", 1)[1]), bounds=[[float(r["south"]), float(r["west"])],
                                                           [float(r["north"]), float(r["east"])]],
            scene=r["catalog_id"], date=r["post_date"], off_nadir=angle, band=band_of(angle),
            snow=snow.get(t), split=split.get(t, "unused"), align=r["align_source"],
            shift_px=round(float(np.hypot(float(r["dy"]), float(r["dx"]))), 1),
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


TILES, BANDS_INFO = build_index()
OVERVIEW = build_overview(TILES)
app = FastAPI(title="Kahramanmaraş 2023 damage demo")


def tile_or_404(tile: str) -> dict:
    if tile not in TILES:
        raise HTTPException(404, f"unknown tile {tile}")
    return TILES[tile]


@lru_cache(maxsize=64)
def read_rgb(tile: str, kind: str) -> np.ndarray:
    suffix = {"pre": "pre_disaster", "post": "post_disaster"}[kind]
    with rasterio.open(DATA / kind / f"{tile}_{suffix}.tif") as s:
        return s.read([1, 2, 3]).transpose(1, 2, 0)


@lru_cache(maxsize=64)
def read_reference(tile: str) -> np.ndarray:
    with rasterio.open(DATA / "target" / f"{tile}_building_damage.tif") as s:
        return s.read(1)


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


def building_verdicts(ref: np.ndarray, prob: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Building-level vote inside each reference footprint (same rule as the D2/D3 evaluation).

    Returns a mask where every footprint is painted with the model's class (1-3) and the 3x3 confusion
    matrix (rows reference, columns model; intact, damaged, destroyed)."""
    dmg = prob[1:] / np.clip(prob[1:].sum(0, keepdims=True), 1e-6, None)
    votes = dmg.argmax(0)
    comp, _ = ndimage.label(ref > 0)
    painted, cm = np.zeros(ref.shape, np.uint8), np.zeros((3, 3), int)
    for k, sl in enumerate(ndimage.find_objects(comp), 1):
        m = comp[sl] == k
        gt = int(np.bincount(ref[sl][m], minlength=4)[1:4].argmax())
        v = np.bincount(votes[sl][m], minlength=3); top = np.flatnonzero(v == v.max())
        pred = int(top[np.argmax(dmg[:, sl[0], sl[1]][:, m].mean(1)[top])])
        cm[gt, pred] += 1
        painted[sl][m] = pred + 1
    return painted, cm


LOCK = threading.Lock()          # one inference at a time keeps the laptop responsive


def predict(tile: str, model: str) -> dict:
    out = CACHE / model; out.mkdir(parents=True, exist_ok=True)
    meta = out / f"{tile}.json"
    if meta.exists():
        return json.loads(meta.read_text())
    pre, post, ref = read_rgb(tile, "pre"), read_rgb(tile, "post"), read_reference(tile)
    x = lambda im: ((im.astype(np.float32) - MEAN) / STD).transpose(2, 0, 1)[None].copy()
    with LOCK:
        t0 = time.perf_counter()
        logits = session(model).run(None, {"pre": x(pre), "post": x(post)})[0][0]
        seconds = time.perf_counter() - t0
    e = np.exp(logits - logits.max(0, keepdims=True)); prob = e / e.sum(0, keepdims=True)
    pixels = prob.argmax(0).astype(np.uint8)
    painted, cm = building_verdicts(ref, prob)
    (out / f"{tile}_pixels.png").write_bytes(colour(pixels))
    (out / f"{tile}_buildings.png").write_bytes(colour(painted))
    res = dict(tile=tile, model=model, seconds=round(seconds, 2), confusion=cm.tolist(),
               buildings=int(cm.sum()), predicted=cm.sum(0).tolist(), reference=cm.sum(1).tolist(),
               false_alarms=int(cm[0, 2]), destroyed_found=int(cm[2, 2]),
               agreement=round(float(np.trace(cm) / cm.sum()), 3) if cm.sum() else None,
               ran_at=time.strftime("%Y-%m-%d %H:%M:%S"))
    meta.write_text(json.dumps(res))
    return res


# ---------------------------------------------------------------- API
@app.get("/api/meta")
def meta() -> JSONResponse:
    return JSONResponse(dict(models=list(model_files()), tiles=list(TILES.values()), bands=BANDS_INFO,
                             overview=OVERVIEW, runtime=f"onnxruntime {ort.__version__}, CPU"))


@app.get("/api/image/{tile}/{kind}.jpg")
def image(tile: str, kind: str) -> Response:
    tile_or_404(tile)
    if kind not in ("pre", "post"):
        raise HTTPException(404, "kind must be pre or post")
    path = CACHE / "images" / f"{tile}_{kind}.jpg"
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        Image.fromarray(read_rgb(tile, kind)).save(path, "JPEG", quality=88)
    return FileResponse(path, media_type="image/jpeg")


@app.get("/api/reference/{tile}.png")
def reference(tile: str) -> Response:
    tile_or_404(tile)
    path = CACHE / "reference" / f"{tile}.png"
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(colour(read_reference(tile)))
    return FileResponse(path, media_type="image/png")


@app.get("/api/prediction/{model}/{tile}")
def cached_prediction(model: str, tile: str) -> JSONResponse:
    tile_or_404(tile)
    meta_path = CACHE / model / f"{tile}.json"
    return JSONResponse(json.loads(meta_path.read_text()) if meta_path.exists() else None)


@app.post("/api/predict/{model}/{tile}")
def run_prediction(model: str, tile: str) -> JSONResponse:
    tile_or_404(tile)
    if model not in model_files():
        raise HTTPException(404, f"model {model} not found in {MODELS}")
    return JSONResponse(predict(tile, model))


@app.get("/api/overlay/{model}/{tile}/{layer}.png")
def overlay(model: str, tile: str, layer: str) -> Response:
    tile_or_404(tile)
    path = CACHE / model / f"{tile}_{layer}.png"
    if layer not in ("pixels", "buildings") or not path.exists():
        raise HTTPException(404, "run the model on this tile first")
    return FileResponse(path, media_type="image/png")


@app.get("/")
def index() -> Response:
    return FileResponse(DEMO / "static" / "index.html")


app.mount("/static", StaticFiles(directory=DEMO / "static"), name="static")

if __name__ == "__main__":
    url = f"http://127.0.0.1:{ARGS.port}"
    print(f"{len(TILES)} tiles, models: {', '.join(model_files()) or 'none - export one to models/*.onnx'}")
    print(f"open {url}  (Ctrl+C to stop)")
    if not ARGS.no_browser:
        threading.Timer(1.5, lambda: webbrowser.open(url)).start()
    uvicorn.run(app, host="127.0.0.1", port=ARGS.port, log_level="warning")
