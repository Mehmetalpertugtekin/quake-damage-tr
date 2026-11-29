"""Independent check of the alignment by eye: the operator lines up small patches by hand.

Clicking the same ground point in two images turned out to be too hard to do reliably (see
scripts/control_points.py, round 1). Here no point has to be chosen. For a fixed, stratified sample of
tiles (the same 30 as control_points.py) the script picks two textured 128 x 128 px patches per tile.
The pre-event patch and the RAW Maxar post-event patch (before any shift) blink on the screen; the
operator moves the post patch with the arrow keys until the picture stops jumping, and saves. The
saved offset is the true local shift t of that patch. A method applying shift d leaves the error |d - t|,
so the same answers score every method:

    none          d = 0
    scene median  one shift per Maxar scene (median of the reliable own estimates)
    own only      the tile's own NCC estimate, also where it was judged unreliable
    ours          the final shift (own estimate or neighbour consensus)

Every patch starts at offset 0 and no estimate is ever shown, so the operator is not steered towards
any method. The operator is told to make roads and building bases stand still, not roofs.

    python scripts/visual_alignment.py collect     # opens the page; progress is saved, resumes
    python scripts/visual_alignment.py report      # -> results/control_points/visual_summary.json
"""
from __future__ import annotations

import argparse
import csv
import io
import json
import sys
import threading
import webbrowser
from collections import defaultdict
from functools import lru_cache
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
from control_points import DATA, OUT, RAW, sample_tiles, scene_shifts  # noqa: E402

ANSWERS = OUT / "visual_v3.csv"
PATCHES = OUT / "visual_patches.json"
FIELDS = ["tile", "patch", "cx", "cy", "dy", "dx", "status"]
P, M, ZOOM, PER_TILE = 128, 56, 3, 2          # patch size, max shift shown, zoom, patches per tile


def pick_patches(pre_grey: np.ndarray) -> list[tuple[int, int]]:
    """Two textured patch centres, at least 300 px apart, far enough from the edges for a +-M px shift."""
    from scipy import ndimage
    g = np.hypot(ndimage.sobel(pre_grey, 0), ndimage.sobel(pre_grey, 1))
    lo, hi = P // 2 + M + 4, pre_grey.shape[0] - P // 2 - M - 4
    cands = []
    for cy in range(lo, hi + 1, 32):
        for cx in range(lo, hi + 1, 32):
            cands.append((float(g[cy - P // 2:cy + P // 2, cx - P // 2:cx + P // 2].mean()), cy, cx))
    cands.sort(reverse=True)
    out = []
    for _, cy, cx in cands:
        if all(np.hypot(cy - y, cx - x) >= 300 for y, x in out):
            out.append((cy, cx))
        if len(out) == PER_TILE:
            break
    return out


def read_answers() -> list[dict]:
    return list(csv.DictReader(open(ANSWERS))) if ANSWERS.exists() else []


PAGE = """<!doctype html><html lang="en"><head><meta charset="utf-8"><title>Line up by eye</title>
<style>
body{font:15px system-ui,sans-serif;margin:16px;color:#1c2833;background:#f2f4f5}
h1{font-size:20px;margin:0 0 6px} p{margin:4px 0;max-width:75ch}
.wrap{display:flex;gap:20px;align-items:flex-start;flex-wrap:wrap;margin-top:12px}
.box{background:#fff;border:1px solid #d3dae0;border-radius:8px;padding:10px}
canvas{display:block;background:#000}
button{font:inherit;padding:8px 16px;border-radius:6px;border:1px solid #d3dae0;background:#fff;cursor:pointer;margin:3px}
button.primary{background:#1f5fad;color:#fff;border:0} .pad{display:grid;grid-template-columns:repeat(3,52px);gap:4px;margin:10px 0}
.pad button{margin:0;padding:8px 0} #status{font-weight:600;margin-top:6px} .mode{color:#5d6b78}
</style></head><body>
<h1>Line up the two images</h1>
<p>The before and after images blink. Move the after image with the <b>arrow keys</b> (hold Shift for 5 px steps)
until the picture <b>stops jumping</b>. Watch the <b>roads, pavements and the bottoms of walls</b>; roofs of tall buildings may
still sway a little, that is fine. Then press <b>Enter</b> (or the blue button).</p>
<p>If nothing can be lined up (snow, blur, an empty field), press <b>Can't tell</b>.</p>
<div id="status"></div>
<div class="wrap">
 <div class="box"><canvas id="c" width="%D%" height="%D%"></canvas><div class="mode" id="mode"></div></div>
 <div class="box">
  <div class="pad"><span></span><button data-k="ArrowUp">&uarr;</button><span></span>
   <button data-k="ArrowLeft">&larr;</button><button id="blink">blink</button><button data-k="ArrowRight">&rarr;</button>
   <span></span><button data-k="ArrowDown">&darr;</button><span></span></div>
  <button class="primary" id="save">Lined up, save (Enter)</button><br>
  <button id="cant">Can't tell</button><button id="back">Back one</button>
 </div>
</div>
<script>
const P=%P%, M=%M%, Z=%ZOOM%, D=P*Z;
let items=[], k=0, oy=0, ox=0, pre=null, post=null, showPost=false, blinking=true, timer=null;
const c=document.getElementById('c'), g=c.getContext('2d');
const img=(src)=>new Promise(r=>{const m=new Image(); m.onload=()=>r(m); m.src=src;});
async function load(){ const s=await (await fetch('/api/items')).json(); items=s.items; k=items.findIndex(x=>!x.done); if(k<0) k=items.length; show(); }
async function show(){ oy=0; ox=0;
  if(k>=items.length){ document.getElementById('status').textContent='All done. Run: python scripts/visual_alignment.py report'; clearInterval(timer); g.clearRect(0,0,D,D); return; }
  const it=items[k]; const done=items.filter(x=>x.done).length;
  document.getElementById('status').textContent=`Patch ${k+1} of ${items.length} (${done} answered)`;
  pre=await img(`/crop/${it.tile}/pre?cx=${it.cx}&cy=${it.cy}&h=${P/2}`);
  post=await img(`/crop/${it.tile}/raw?cx=${it.cx}&cy=${it.cy}&h=${P/2+M}`);
  draw(); }
function draw(){ if(!pre) return; g.imageSmoothingEnabled=false; g.fillStyle='#000'; g.fillRect(0,0,D,D);
  if(showPost){ g.drawImage(post, (ox-M)*Z, (oy-M)*Z); } else { g.drawImage(pre,0,0); }
  document.getElementById('mode').textContent = blinking ? (showPost?'after':'before') : 'paused: showing '+(showPost?'after':'before'); }
function tick(){ if(blinking){ showPost=!showPost; draw(); } }
timer=setInterval(tick, 420);
function move(key, big){ const s=big?5:1; if(key==='ArrowUp') oy-=s; if(key==='ArrowDown') oy+=s; if(key==='ArrowLeft') ox-=s; if(key==='ArrowRight') ox+=s;
  oy=Math.max(-M,Math.min(M,oy)); ox=Math.max(-M,Math.min(M,ox)); draw(); }
document.addEventListener('keydown',e=>{ if(e.key.startsWith('Arrow')){ e.preventDefault(); move(e.key,e.shiftKey);} if(e.key==='Enter'){ e.preventDefault(); answer('ok'); } if(e.key===' '){ e.preventDefault(); blinking=!blinking; draw(); } });
document.querySelectorAll('[data-k]').forEach(b=>b.onclick=()=>move(b.dataset.k,false));
document.getElementById('blink').onclick=()=>{blinking=!blinking; draw();};
async function answer(status){ if(k>=items.length) return; const it=items[k];
  await fetch('/api/answer',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify({tile:it.tile,patch:it.patch,cx:it.cx,cy:it.cy,dy:oy,dx:ox,status})});
  it.done=true; k++; show(); }
document.getElementById('save').onclick=()=>answer('ok');
document.getElementById('cant').onclick=()=>answer('cant');
document.getElementById('back').onclick=async()=>{ const r=await (await fetch('/api/back',{method:'POST'})).json(); if(r.ok){ const j=items.findIndex(x=>x.tile===r.tile&&x.patch===r.patch); if(j>=0){items[j].done=false; k=j;} show(); } };
load();
</script></body></html>"""


def collect(port: int) -> None:
    import rasterio
    import uvicorn
    from fastapi import FastAPI
    from fastapi.responses import HTMLResponse, Response
    from PIL import Image

    OUT.mkdir(parents=True, exist_ok=True)

    @lru_cache(maxsize=8)
    def rgb(tile: str, kind: str) -> np.ndarray:
        path = DATA / "pre" / f"{tile}_pre_disaster.tif" if kind == "pre" else RAW / f"{tile}_post_raw.tif"
        with rasterio.open(path) as s:
            return s.read([1, 2, 3]).transpose(1, 2, 0)

    if PATCHES.exists():
        items = json.loads(PATCHES.read_text())
    else:
        items = []
        for t in sample_tiles():
            for j, (cy, cx) in enumerate(pick_patches(rgb(t["tile"], "pre").astype(np.float32).mean(-1)), 1):
                items.append(dict(tile=t["tile"], patch=j, cx=cx, cy=cy))
        PATCHES.write_text(json.dumps(items, indent=1))
    app = FastAPI()

    @app.get("/", response_class=HTMLResponse)
    def page():
        return PAGE.replace("%D%", str(P * ZOOM)).replace("%P%", str(P)).replace("%M%", str(M)).replace("%ZOOM%", str(ZOOM))

    @app.get("/api/items")
    def get_items():
        done = {(r["tile"], int(r["patch"])) for r in read_answers()}
        return dict(items=[dict(it, done=(it["tile"], it["patch"]) in done) for it in items])

    @app.get("/crop/{tile}/{kind}")
    def crop(tile: str, kind: str, cx: int, cy: int, h: int):
        a = rgb(tile, kind)[cy - h:cy + h, cx - h:cx + h]
        buf = io.BytesIO()
        Image.fromarray(a).resize((2 * h * ZOOM, 2 * h * ZOOM), Image.NEAREST).save(buf, "PNG")
        return Response(buf.getvalue(), media_type="image/png")

    @app.post("/api/answer")
    def answer(a: dict):
        rows = [r for r in read_answers() if not (r["tile"] == a["tile"] and int(r["patch"]) == int(a["patch"]))]
        rows.append({k: a[k] for k in FIELDS})
        with open(ANSWERS, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=FIELDS); w.writeheader(); w.writerows(rows)
        return {}

    @app.post("/api/back")
    def back():
        rows = read_answers()
        if not rows:
            return dict(ok=False)
        last = rows.pop()
        with open(ANSWERS, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=FIELDS); w.writeheader(); w.writerows(rows)
        return dict(ok=True, tile=last["tile"], patch=int(last["patch"]))

    url = f"http://127.0.0.1:{port}"
    print(f"{len(items)} patches ({len(items) // PER_TILE} tiles). Open {url}  (Ctrl+C to stop; progress is saved)")
    threading.Timer(1.5, lambda: webbrowser.open(url)).start()
    uvicorn.run(app, host="127.0.0.1", port=port, log_level="warning")


def report() -> None:
    tiles = {t["tile"]: t for t in sample_tiles()}
    scene = scene_shifts()
    ans = read_answers()
    ok = [r for r in ans if r["status"] == "ok"]
    by_tile = defaultdict(list)
    for r in ok:
        by_tile[r["tile"]].append((float(r["dy"]), float(r["dx"])))
    methods = ("none", "scene median", "own only", "ours")
    rows, errs = [], defaultdict(list)
    for tile, ts in by_tile.items():
        k = tiles[tile]
        true = np.mean(np.array(ts), 0)
        spread = float(np.hypot(*(np.array(ts[0]) - np.array(ts[-1])))) if len(ts) > 1 else float("nan")
        d = {"none": (0.0, 0.0), "scene median": scene.get(k["scene"], (0.0, 0.0)),
             "own only": (k["est_dy"], k["est_dx"]), "ours": (k["dy"], k["dx"])}
        row = dict(tile=tile, source=k["source"], off_nadir=k["off_nadir"], patches=len(ts),
                   patch_disagreement_px=round(spread, 2), true_dy=round(float(true[0]), 2), true_dx=round(float(true[1]), 2))
        for m in methods:
            e = float(np.hypot(d[m][0] - true[0], d[m][1] - true[1]))
            row[f"err_{m.replace(' ', '_')}"] = round(e, 2)
            errs[(m, "all")].append(e); errs[(m, k["source"])].append(e)
        rows.append(row)
    if not rows:
        raise SystemExit("no answers yet")
    with open(OUT / "visual_per_tile.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
    dis = [r["patch_disagreement_px"] for r in rows if r["patches"] > 1]
    print(f"{len(ok)} patches lined up, {len(ans) - len(ok)} 'can't tell', {len(rows)} tiles. "
          f"Two patches of the same tile disagree by {np.median(dis) if dis else float('nan'):.1f} px (median).")
    summary = dict(patches_ok=len(ok), patches_cant=len(ans) - len(ok), tiles=len(rows),
                   patch_disagreement_median=float(np.median(dis)) if dis else None)
    for group in ("all", "own", "neighbours", "neighbours_far"):
        n = len(errs[("ours", group)])
        if not n:
            continue
        print(f"\n[{group}] {n} tiles: remaining error after each method's shift (px; 1 px = 0.30-0.35 m)")
        for m in methods:
            e = np.array(errs[(m, group)])
            s = dict(tiles=n, median=float(np.median(e)), mean=float(e.mean()),
                     within_4px=float((e <= 4).mean()), within_8px=float((e <= 8).mean()), max=float(e.max()))
            summary[f"{group}/{m}"] = s
            print(f"  {m:13s} median {s['median']:5.1f}  mean {s['mean']:5.1f}  <=4 px {s['within_4px']:4.0%}  "
                  f"<=8 px {s['within_8px']:4.0%}  max {s['max']:5.1f}")
    json.dump(summary, open(OUT / "visual_summary.json", "w"), indent=1)
    print("\nwrote", OUT / "visual_per_tile.csv", "and", OUT / "visual_summary.json")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("step", choices=["collect", "report"])
    ap.add_argument("--port", type=int, default=8011)
    a = ap.parse_args()
    collect(a.port) if a.step == "collect" else report()
