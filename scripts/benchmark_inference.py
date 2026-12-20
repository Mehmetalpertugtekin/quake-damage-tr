"""How long does the model take on an ordinary laptop CPU? (no GPU, ONNX Runtime)

Runs each ONNX model in models/ on a fixed sample of 1024 x 1024 tiles (the first N test-half tiles
in tile order, after one warm-up run) and extrapolates to the whole study area.

    python scripts/benchmark_inference.py                  # 20 tiles per model
    python scripts/benchmark_inference.py --tiles 50 --threads 4

Writes results/benchmark/<computer name>.json and prints a short table.
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import os
import platform
import statistics
import time
from pathlib import Path

import numpy as np
import onnxruntime as ort
import rasterio

MEAN = np.array([0.485, 0.456, 0.406], np.float32) * 255
STD = np.array([0.229, 0.224, 0.225], np.float32) * 255


def tile_km2(r: dict) -> float:
    s, n, w, e = (float(r[k]) for k in ("south", "north", "west", "east"))
    return (n - s) * 111.32 * (e - w) * 111.32 * math.cos(math.radians((s + n) / 2))


def load(data: Path, tile: str) -> dict:
    out = {}
    for kind, suffix in (("pre", "pre_disaster"), ("post", "post_disaster")):
        with rasterio.open(data / kind / f"{tile}_{suffix}.tif") as s:
            im = s.read([1, 2, 3]).transpose(1, 2, 0)
        out[kind] = ((im.astype(np.float32) - MEAN) / STD).transpose(2, 0, 1)[None].copy()
    return out


def cpu_name() -> str:
    name = platform.processor()
    try:
        if platform.system() == "Windows":
            import winreg
            k = winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE, r"HARDWARE\DESCRIPTION\System\CentralProcessor\0")
            name = winreg.QueryValueEx(k, "ProcessorNameString")[0].strip()
        elif Path("/proc/cpuinfo").exists():
            name = next(l.split(":", 1)[1].strip() for l in open("/proc/cpuinfo") if l.startswith("model name"))
    except Exception:
        pass
    return name or "unknown"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data/kaggle/quake-damage-tr-turkey")
    ap.add_argument("--models", default="models")
    ap.add_argument("--results", default="results")
    ap.add_argument("--tiles", type=int, default=20)
    ap.add_argument("--threads", type=int, default=0, help="0 = ONNX Runtime default (all physical cores)")
    ap.add_argument("--name", default="", help="result file name (default: from the CPU model, not the computer name)")
    a = ap.parse_args()
    data, results = Path(a.data), Path(a.results)

    tiles = list(csv.DictReader(open(data / "tiles.csv", encoding="utf-8")))
    have = {p.name.replace("_pre_disaster.tif", "") for p in (data / "pre").glob("*_pre_disaster.tif")
            if (data / "post" / p.name.replace("_pre_", "_post_")).exists()}
    test = {r["tile"] for r in csv.DictReader(open(results / "d1_siamese_r34" / "turkey_buildings.csv", encoding="utf-8"))
            if r["split"] == "test"}
    sample = [r["tile"] for r in tiles if r["tile"] in test and r["tile"] in have][: a.tiles]
    if not sample:
        raise SystemExit("no test-half tiles found under --data")
    area = float(sum(tile_km2(r) for r in tiles))

    opts = ort.SessionOptions()
    if a.threads:
        opts.intra_op_num_threads = a.threads
    report = dict(cpu=cpu_name(), logical_cores=os.cpu_count(), os=platform.platform(),
                  onnxruntime=ort.__version__, threads=a.threads or "default", tile_px=1024,
                  sample_tiles=len(sample), study_area_tiles=len(tiles), study_area_km2=round(area, 1), models={})
    inputs = [load(data, t) for t in sample]                 # read from disk first: we time the model only
    for path in sorted(Path(a.models).glob("*.onnx")):
        t0 = time.perf_counter()
        sess = ort.InferenceSession(str(path), opts, providers=["CPUExecutionProvider"])
        load_s = time.perf_counter() - t0
        sess.run(None, inputs[0])                            # warm-up
        times = []
        for x in inputs:
            t0 = time.perf_counter(); sess.run(None, x); times.append(time.perf_counter() - t0)
        mean = statistics.mean(times)
        report["models"][path.stem] = dict(
            load_seconds=round(load_s, 2), seconds_per_tile_mean=round(mean, 3),
            seconds_per_tile_median=round(statistics.median(times), 3), seconds_per_tile_max=round(max(times), 3),
            whole_area_minutes=round(mean * len(tiles) / 60, 1),
            km2_per_minute=round(area / (mean * len(tiles) / 60), 1))
        m = report["models"][path.stem]
        print(f"{path.stem:24s} {m['seconds_per_tile_mean']:6.2f} s/tile  -> {len(tiles)} tiles "
              f"({area:.0f} km2) in {m['whole_area_minutes']:.1f} min")

    out = results / "benchmark"; out.mkdir(parents=True, exist_ok=True)
    name = a.name or "".join(c if c.isalnum() or c in "-_" else "_" for c in report["cpu"]).strip("_") or "cpu"
    (out / f"{name}.json").write_text(json.dumps(report, indent=2))
    print(f"CPU: {report['cpu']} ({report['logical_cores']} logical cores) -> {out / (name + '.json')}")


if __name__ == "__main__":
    main()
