"""Independent check of the alignment with manually clicked ground control points.

For a fixed, stratified sample of tiles the operator clicks the SAME ground feature (road marking,
kerb corner, crossing, a wall corner at ground level - not a roof, roofs lean in oblique images) in
the BRIGHT pre-event tile and in the RAW Maxar post-event crop (before any shift). The difference is
the true local shift t = pre - post_raw. A method that applies shift d leaves the error |d - t|, so
one set of clicks scores every method at once:

    none          d = 0
    scene median  one shift per Maxar scene (median of the reliable own estimates)
    own only      the tile's own NCC estimate, also where it was judged unreliable
    ours          the final shift (own estimate or neighbour consensus)

The raw post crop is centred on the clicked pre location, never on any estimated shift, so the clicks
are not steered towards our method.

    python scripts/control_points.py collect      # opens a page in the browser; resumes where you stopped
    python scripts/control_points.py report       # errors per method -> results/control_points/summary.json
"""
from __future__ import annotations

import argparse
import csv
import io
import json
import random
import threading
import webbrowser
from collections import defaultdict
from functools import lru_cache
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data" / "kaggle" / "quake-damage-tr-turkey"
RAW = ROOT / "data" / "interim" / "post_raw"
LOG = ROOT / "data" / "processed" / "turkey_optical" / "alignment_log.csv"
OUT = ROOT / "results" / "control_points"
POINTS = OUT / "points.csv"
FIELDS = ["tile", "point", "pre_x", "pre_y", "post_x", "post_y"]
N_TILES, PER_TILE, SEED, CROP, ZOOM = 30, 3, 0, 160, 3


def sample_tiles() -> list[dict]:
    """30 tiles: 12 own estimates, 10 neighbours, 8 neighbours_far, spread over scenes, urban tiles only."""
    info = {r["tile"]: r for r in csv.DictReader(open(DATA / "tiles.csv"))}
    log = {r["tile"]: r for r in csv.DictReader(open(LOG))}
    rng = random.Random(SEED)
    out = []
    for source, n in (("own", 12), ("neighbours", 10), ("neighbours_far", 8)):
        cands = [t for t, r in info.items() if r["align_source"] == source
                 and sum(float(r[f"px_{k}"]) for k in ("intact", "damaged", "destroyed")) > 50_000
                 and (RAW / f"{t}_post_raw.tif").exists()]
        by_scene = defaultdict(list)
        for t in sorted(cands):
            by_scene[info[t]["catalog_id"]].append(t)
        for v in by_scene.values():
            rng.shuffle(v)
        scenes, picked = sorted(by_scene), []
        while len(picked) < n and any(by_scene.values()):          # round-robin over scenes
            for s in scenes:
                if by_scene[s] and len(picked) < n:
                    picked.append(by_scene[s].pop())
        out += picked
    rng.shuffle(out)
    return [dict(tile=t, source=info[t]["align_source"], scene=info[t]["catalog_id"],
                 off_nadir=float(info[t]["off_nadir"]), dy=float(info[t]["dy"]), dx=float(info[t]["dx"]),
                 est_dy=float(log[t]["est_dy"]), est_dx=float(log[t]["est_dx"])) for t in out]


def scene_shifts() -> dict[str, tuple[float, float]]:
    own = defaultdict(list)
    for r in csv.DictReader(open(DATA / "tiles.csv")):
        if r["align_source"] == "own":
            own[r["catalog_id"]].append((float(r["dy"]), float(r["dx"])))
    return {c: tuple(np.median(np.array(v), 0)) for c, v in own.items()}


def read_points() -> list[dict]:
    return list(csv.DictReader(open(POINTS))) if POINTS.exists() else []


# ------------------------------------------------------------------ collect
PAGE = """<!doctype html><html lang="en"><head><meta charset="utf-8"><title>Control points</title>
<style>
body{font:15px system-ui,sans-serif;margin:16px;color:#1c2833;background:#f2f4f5}
h1{font-size:19px;margin:0 0 4px} p{margin:4px 0;max-width:80ch} .row{display:flex;gap:16px;flex-wrap:wrap;margin-top:10px}
.box{background:#fff;border:1px solid #d3dae0;border-radius:6px;padding:8px}
.box h2{font-size:14px;margin:0 0 6px} canvas{display:block;cursor:crosshair;image-rendering:pixelated}
button{font:inherit;padding:6px 14px;border-radius:6px;border:1px solid #d3dae0;background:#fff;cursor:pointer}
button.primary{background:#1f5fad;color:#fff;border:0} #status{font-weight:600}
</style></head><body>
<h1>Ground control points</h1>
<p>1. Click a clear <b>ground</b> feature on the overview (road marking, crossing, kerb or wall corner at ground level; not a roof).
2. Click it precisely in the <b>before</b> zoom. 3. Click the same feature in the <b>after</b> zoom. Three points per tile, spread over the tile.
Skip a tile when no ground feature is visible in both images.</p>
<p id="status"></p>
<div class="row">
 <div class="box"><h2>Before, overview (click to zoom)</h2><canvas id="ov" width="480" height="480"></canvas></div>
 <div class="box"><h2>Before, zoom</h2><canvas id="zpre" width="480" height="480"></canvas></div>
 <div class="box"><h2>After (raw, unshifted), zoom</h2><canvas id="zpost" width="480" height="480"></canvas></div>
</div>
<div class="row"><button id="undo">Undo last point</button><button id="skip">Skip tile</button><button class="primary" id="next">Next tile</button></div>
<script>
const CROP=%CROP%, ZOOM=%ZOOM%, PER=%PER%;
let tiles=[], i=0, center=null, prePt=null, counts={};
const ov=document.getElementById('ov'), zpre=document.getElementById('zpre'), zpost=document.getElementById('zpost');
const img=(src)=>new Promise(r=>{const m=new Image(); m.onload=()=>r(m); m.src=src;});
async function load(){ const s=await (await fetch('/api/state')).json(); tiles=s.tiles; counts=s.counts;
  i=tiles.findIndex(t=>!(t.tile in counts) || (counts[t.tile]<PER && counts[t.tile]>=0)); if(i<0){i=tiles.length;} show(); }
async function show(){ center=null; prePt=null; [zpre,zpost].forEach(c=>c.getContext('2d').clearRect(0,0,480,480));
  if(i>=tiles.length){document.getElementById('status').textContent='All tiles done. Run: python scripts/control_points.py report'; return;}
  const t=tiles[i], n=counts[t.tile]||0;
  document.getElementById('status').textContent=`Tile ${i+1} of ${tiles.length} (${t.tile.split('_')[1]*1}): ${n} of ${PER} points`;
  const m=await img(`/img/${t.tile}/pre?s=480`); ov.getContext('2d').drawImage(m,0,0,480,480); }
ov.onclick=async(e)=>{ const t=tiles[i]; const x=Math.round(e.offsetX*1024/480), y=Math.round(e.offsetY*1024/480);
  center=[Math.min(Math.max(x,CROP/2),1024-CROP/2), Math.min(Math.max(y,CROP/2),1024-CROP/2)]; prePt=null;
  const q=`cx=${center[0]}&cy=${center[1]}`;
  zpre.getContext('2d').drawImage(await img(`/crop/${t.tile}/pre?${q}`),0,0);
  zpost.getContext('2d').drawImage(await img(`/crop/${t.tile}/raw?${q}`),0,0); };
function mark(c,x,y){const g=c.getContext('2d'); g.strokeStyle='#ff2d55'; g.lineWidth=2; g.beginPath(); g.arc(x,y,7,0,7); g.moveTo(x-11,y); g.lineTo(x+11,y); g.moveTo(x,y-11); g.lineTo(x,y+11); g.stroke();}
const toImg=(e)=>[center[0]-CROP/2+(e.offsetX+0.5)/ZOOM-0.5, center[1]-CROP/2+(e.offsetY+0.5)/ZOOM-0.5];
zpre.onclick=(e)=>{ if(!center) return; prePt=toImg(e); mark(zpre,e.offsetX,e.offsetY); };
zpost.onclick=async(e)=>{ if(!center||!prePt) return; const p=toImg(e); mark(zpost,e.offsetX,e.offsetY); const t=tiles[i];
  const r=await (await fetch('/api/point',{method:'POST',headers:{'Content-Type':'application/json'},
    body:JSON.stringify({tile:t.tile,pre_x:prePt[0],pre_y:prePt[1],post_x:p[0],post_y:p[1]})})).json();
  counts[t.tile]=r.count; prePt=null; document.getElementById('status').textContent=`Tile ${i+1} of ${tiles.length}: ${r.count} of ${PER} points`;
  if(r.count>=PER){ i++; setTimeout(show,400);} };
document.getElementById('next').onclick=()=>{i++; show();};
document.getElementById('skip').onclick=async()=>{ await fetch('/api/skip/'+tiles[i].tile,{method:'POST'}); counts[tiles[i].tile]=-1; i++; show(); };
document.getElementById('undo').onclick=async()=>{ const r=await (await fetch('/api/undo',{method:'POST'})).json(); if(r.tile){counts[r.tile]=r.count; const k=tiles.findIndex(t=>t.tile===r.tile); if(k>=0){i=k;} show();} };
load();
</script></body></html>"""


def collect(port: int) -> None:
    import rasterio
    import uvicorn
    from fastapi import FastAPI
    from fastapi.responses import HTMLResponse, Response
    from PIL import Image

    tiles = sample_tiles()
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "sample.json").write_text(json.dumps(tiles, indent=1))
    skipped = OUT / "skipped.txt"
    app = FastAPI()

    @lru_cache(maxsize=16)
    def rgb(tile: str, kind: str) -> np.ndarray:
        path = DATA / "pre" / f"{tile}_pre_disaster.tif" if kind == "pre" else RAW / f"{tile}_post_raw.tif"
        with rasterio.open(path) as s:
            return s.read([1, 2, 3]).transpose(1, 2, 0)

    def jpeg(a: np.ndarray, size: int, nearest: bool = False) -> Response:
        buf = io.BytesIO()
        Image.fromarray(a).resize((size, size), Image.NEAREST if nearest else Image.LANCZOS).save(buf, "JPEG", quality=92)
        return Response(buf.getvalue(), media_type="image/jpeg")

    @app.get("/", response_class=HTMLResponse)
    def page():
        return PAGE.replace("%CROP%", str(CROP)).replace("%ZOOM%", str(ZOOM)).replace("%PER%", str(PER_TILE))

    @app.get("/api/state")
    def state():
        counts = defaultdict(int)
        for r in read_points():
            counts[r["tile"]] += 1
        if skipped.exists():
            for t in skipped.read_text().split():
                counts[t] = -1
        return dict(tiles=tiles, counts=counts)

    @app.get("/img/{tile}/{kind}")
    def image(tile: str, kind: str, s: int = 480):
        return jpeg(rgb(tile, kind), s)

    @app.get("/crop/{tile}/{kind}")
    def crop(tile: str, kind: str, cx: int, cy: int):
        a = rgb(tile, kind)[cy - CROP // 2: cy + CROP // 2, cx - CROP // 2: cx + CROP // 2]
        return jpeg(a, CROP * ZOOM, nearest=True)

    @app.post("/api/point")
    def point(p: dict):
        rows = read_points()
        n = sum(r["tile"] == p["tile"] for r in rows) + 1
        new = not POINTS.exists()
        with open(POINTS, "a", newline="") as f:
            w = csv.DictWriter(f, fieldnames=FIELDS)
            if new:
                w.writeheader()
            w.writerow(dict(tile=p["tile"], point=n, **{k: round(float(p[k]), 2) for k in FIELDS[2:]}))
        return dict(count=n)

    @app.post("/api/skip/{tile}")
    def skip(tile: str):
        with open(skipped, "a") as f:
            f.write(tile + "\n")
        return {}

    @app.post("/api/undo")
    def undo():
        rows = read_points()
        if not rows:
            return {}
        last = rows.pop()
        with open(POINTS, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=FIELDS); w.writeheader(); w.writerows(rows)
        return dict(tile=last["tile"], count=sum(r["tile"] == last["tile"] for r in rows))

    url = f"http://127.0.0.1:{port}"
    print(f"{len(tiles)} tiles, {PER_TILE} points each. Open {url} (Ctrl+C to stop; progress is saved).")
    threading.Timer(1.5, lambda: webbrowser.open(url)).start()
    uvicorn.run(app, host="127.0.0.1", port=port, log_level="warning")


# ------------------------------------------------------------------ report
def report() -> None:
    tiles = {t["tile"]: t for t in json.loads((OUT / "sample.json").read_text())}
    scene = scene_shifts()
    pts = read_points()
    per_tile = defaultdict(list)
    for p in pts:
        t = (float(p["pre_y"]) - float(p["post_y"]), float(p["pre_x"]) - float(p["post_x"]))   # true local shift (dy, dx)
        per_tile[p["tile"]].append(t)
    methods = ("none", "scene median", "own only", "ours")
    rows, errs = [], defaultdict(list)
    for tile, ts in per_tile.items():
        k = tiles[tile]
        true = np.median(np.array(ts), 0)                      # median of the tile's points: robust to one bad click
        spread = float(np.median([np.hypot(*(np.array(t) - true)) for t in ts]))
        d = {"none": (0.0, 0.0), "scene median": scene.get(k["scene"], (0.0, 0.0)),
             "own only": (k["est_dy"], k["est_dx"]), "ours": (k["dy"], k["dx"])}
        row = dict(tile=tile, source=k["source"], off_nadir=k["off_nadir"], points=len(ts), click_spread_px=round(spread, 2),
                   true_dy=round(float(true[0]), 2), true_dx=round(float(true[1]), 2))
        for m in methods:
            e = float(np.hypot(d[m][0] - true[0], d[m][1] - true[1]))
            row[f"err_{m.replace(' ', '_')}"] = round(e, 2); errs[(m, "all")].append(e); errs[(m, k["source"])].append(e)
        rows.append(row)
    with open(OUT / "per_tile.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
    summary = {}
    print(f"{len(rows)} tiles, {len(pts)} points; median spread of a tile's clicks around their median: "
          f"{np.median([r['click_spread_px'] for r in rows]):.1f} px")
    for group in ("all", "own", "neighbours", "neighbours_far"):
        n = len(errs[("ours", group)])
        if not n:
            continue
        print(f"\n[{group}] {n} tiles: error after applying each method's shift (px; 1 px = 0.35 m)")
        for m in methods:
            e = np.array(errs[(m, group)])
            s = dict(tiles=n, median=float(np.median(e)), mean=float(e.mean()), within_4px=float((e <= 4).mean()),
                     within_8px=float((e <= 8).mean()), max=float(e.max()))
            summary[f"{group}/{m}"] = s
            print(f"  {m:13s} median {s['median']:5.1f}  mean {s['mean']:5.1f}  <=4 px {s['within_4px']:4.0%}  "
                  f"<=8 px {s['within_8px']:4.0%}  max {s['max']:5.1f}")
    json.dump(summary, open(OUT / "summary.json", "w"), indent=1)
    print("\nwrote", OUT / "per_tile.csv", "and", OUT / "summary.json")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("step", choices=["collect", "report"])
    ap.add_argument("--port", type=int, default=8010)
    a = ap.parse_args()
    collect(a.port) if a.step == "collect" else report()
