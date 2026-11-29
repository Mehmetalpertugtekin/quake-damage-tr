"""Fixed ground control points: the pre-event point is given, the operator finds it in the post image.

Free clicking (scripts/control_points.py) proved too hard: the operator had to find a usable ground
feature AND its match. Here the ground features are fixed in advance in the pre-event tile
(results/control_points/targets.csv; a target found afterwards not to be on the ground is marked in
its `excluded` column with the reason and left out of the summary: wall corners, road-junction corners, corners of sports pitches,
the end of a footpath at a roundabout; chosen on the ground, away from roofs, in tiles without snow).
For each target the tool shows the pre zoom with the target marked and the RAW post zoom (no shift
applied; a blue ring marks the same position without any shift). The operator clicks the same feature
in the post zoom, checks the result in a checkerboard view (pre and post moved by the clicked shift)
and keeps it or redoes it. The clicked shift t = pre - post_raw is compared with each method's shift d:
error |d - t| for none, one shift per scene, the tile's own NCC estimate, and ours.

    python scripts/fixed_control_points.py collect
    python scripts/fixed_control_points.py report     # -> results/control_points/fixed_summary.json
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
from control_points import DATA, LOG, OUT, RAW, scene_shifts  # noqa: E402

TARGETS = OUT / "targets.csv"
ANSWERS = OUT / "fixed_points.csv"
FIELDS = ["tile", "point", "pre_x", "pre_y", "post_x", "post_y", "status"]
CROP, ZOOM = 128, 3
D = CROP * ZOOM


def targets() -> list[dict]:
    return list(csv.DictReader(open(TARGETS, encoding="utf-8")))


def read_answers() -> list[dict]:
    return list(csv.DictReader(open(ANSWERS))) if ANSWERS.exists() else []


PAGE = """<!doctype html><html lang="en"><head><meta charset="utf-8"><title>Fixed control points</title>
<style>
body{font:15px system-ui,sans-serif;margin:12px;color:#1c2833;background:#f2f4f5}
h1{font-size:19px;margin:0 0 4px} p{margin:4px 0;max-width:95ch}
.row{display:flex;gap:12px;flex-wrap:wrap;margin-top:8px;align-items:flex-start}
.box{background:#fff;border:1px solid #d3dae0;border-radius:6px;padding:8px}
.box h2{font-size:14px;margin:0 0 6px} canvas{display:block}
#zpost{cursor:crosshair} button{font:inherit;padding:7px 14px;border-radius:6px;border:1px solid #d3dae0;background:#fff;cursor:pointer;margin:2px}
button.primary{background:#1f5fad;color:#fff;border:0} button:disabled{opacity:.4;cursor:default}
#what{font-size:17px;font-weight:600;color:#1f5fad} #status{font-weight:600}
</style></head><body>
<h1>Fixed control points</h1>
<p id="status"></p>
<p id="what"></p>
<p>Left: the point (red cross) in the BEFORE image. Middle: the AFTER image, not shifted; the blue ring is the same position.
Find the same spot near the ring and click it. Right: check. Edges should run on across the squares. Then <b>Keep</b>, or <b>Redo</b>.</p>
<div class="row">
 <div class="box"><h2>Before (the point)</h2><canvas id="zpre" width="%D%" height="%D%"></canvas></div>
 <div class="box"><h2>After, not shifted: click the same spot</h2><canvas id="zpost" width="%D%" height="%D%"></canvas></div>
 <div class="box"><h2>Check</h2><canvas id="chk" width="%D%" height="%D%"></canvas>
  <div><button class="primary" id="keep" disabled>Keep</button><button id="redo" disabled>Redo</button></div></div>
</div>
<div class="row"><button id="cant">Can't find it</button><button id="back">Back one</button></div>
<script>
const CROP=%CROP%, Z=%ZOOM%, D=%D%;
let items=[], k=0, imPre=null, imPost=null, post=null;
const $=(id)=>document.getElementById(id);
const img=(src)=>new Promise(r=>{const m=new Image(); m.onload=()=>r(m); m.src=src;});
function cross(c,x,y,col){const g=c.getContext('2d'); g.strokeStyle=col; g.lineWidth=2; g.beginPath(); g.moveTo(x-12,y); g.lineTo(x-4,y); g.moveTo(x+4,y); g.lineTo(x+12,y); g.moveTo(x,y-12); g.lineTo(x,y-4); g.moveTo(x,y+4); g.lineTo(x,y+12); g.stroke();}
function ring(c,x,y){const g=c.getContext('2d'); g.strokeStyle='#2ad4ff'; g.lineWidth=2; g.beginPath(); g.arc(x,y,10,0,7); g.stroke();}
async function load(){ const s=await (await fetch('/api/items')).json(); items=s.items; k=items.findIndex(x=>!x.done); if(k<0) k=items.length; show(); }
async function show(){ post=null; $('keep').disabled=true; $('redo').disabled=true; ['zpre','zpost','chk'].forEach(i=>$(i).getContext('2d').clearRect(0,0,D,D));
  if(k>=items.length){ $('status').textContent='All done. Run: python scripts/fixed_control_points.py report'; $('what').textContent=''; return; }
  const it=items[k]; $('status').textContent=`Point ${k+1} of ${items.length} (tile ${it.tile.split('_')[1]*1})`; $('what').textContent=it.hint;
  imPre=await img(`/crop/${it.tile}/pre?cx=${it.pre_x}&cy=${it.pre_y}`); imPost=await img(`/crop/${it.tile}/raw?cx=${it.pre_x}&cy=${it.pre_y}`);
  drawPre(); drawPost(); }
function drawPre(){ const g=$('zpre').getContext('2d'); g.drawImage(imPre,0,0); cross($('zpre'),D/2,D/2,'#ff2d55'); }
function drawPost(){ const g=$('zpost').getContext('2d'); g.drawImage(imPost,0,0); ring($('zpost'),D/2,D/2); if(post) cross($('zpost'),post[0],post[1],'#ff2d55'); }
$('zpost').onclick=(e)=>{ if(k>=items.length) return; post=[e.offsetX,e.offsetY]; drawPost(); drawCheck(); $('keep').disabled=false; $('redo').disabled=false; };
function drawCheck(){ const g=$('chk').getContext('2d'), S=32, ox=D/2-post[0], oy=D/2-post[1];
  g.drawImage(imPre,0,0); g.save(); g.beginPath(); for(let y=0;y<D;y+=S) for(let x=0;x<D;x+=S) if(((x+y)/S)%2===1) g.rect(x,y,S,S); g.clip();
  g.fillStyle='#000'; g.fillRect(0,0,D,D); g.drawImage(imPost,ox,oy); g.restore();
  g.strokeStyle='rgba(255,255,255,.35)'; for(let q=S;q<D;q+=S){g.beginPath();g.moveTo(q,0);g.lineTo(q,D);g.moveTo(0,q);g.lineTo(D,q);g.stroke();}
  cross($('chk'),D/2,D/2,'#ff2d55'); }
async function send(status){ const it=items[k]; const px=+it.pre_x, py=+it.pre_y;
  const body={tile:it.tile,point:it.point,pre_x:px,pre_y:py,status,
    post_x: post? px+(post[0]-D/2+0.5)/Z-0.5/Z : '', post_y: post? py+(post[1]-D/2+0.5)/Z-0.5/Z : ''};
  await fetch('/api/answer',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify(body)}); it.done=true; k++; show(); }
$('keep').onclick=()=>send('ok'); $('redo').onclick=()=>{post=null; drawPost(); $('chk').getContext('2d').clearRect(0,0,D,D); $('keep').disabled=true; $('redo').disabled=true;};
$('cant').onclick=()=>{post=null; send('cant');};
$('back').onclick=async()=>{ if(k===0) return; k--; items[k].done=false; show(); };
load();
</script></body></html>"""


def collect(port: int) -> None:
    import rasterio
    import uvicorn
    from fastapi import FastAPI
    from fastapi.responses import HTMLResponse, Response
    from PIL import Image

    items = targets()
    app = FastAPI()

    @lru_cache(maxsize=8)
    def rgb(tile: str, kind: str) -> np.ndarray:
        path = DATA / "pre" / f"{tile}_pre_disaster.tif" if kind == "pre" else RAW / f"{tile}_post_raw.tif"
        with rasterio.open(path) as s:
            a = s.read([1, 2, 3]).transpose(1, 2, 0)
        return np.pad(a, ((CROP, CROP), (CROP, CROP), (0, 0)))      # crops near the edge stay full size

    @app.get("/", response_class=HTMLResponse)
    def page():
        return PAGE.replace("%D%", str(D)).replace("%CROP%", str(CROP)).replace("%ZOOM%", str(ZOOM))

    @app.get("/api/items")
    def get_items():
        done = {(r["tile"], r["point"]) for r in read_answers()}
        return dict(items=[dict(t, done=(t["tile"], t["point"]) in done) for t in items])

    @app.get("/crop/{tile}/{kind}")
    def crop(tile: str, kind: str, cx: float, cy: float):
        cx, cy = int(round(cx)) + CROP, int(round(cy)) + CROP
        a = rgb(tile, kind)[cy - CROP // 2:cy + CROP // 2, cx - CROP // 2:cx + CROP // 2]
        buf = io.BytesIO()
        Image.fromarray(a).resize((D, D), Image.NEAREST).save(buf, "PNG")
        return Response(buf.getvalue(), media_type="image/png")

    @app.post("/api/answer")
    def answer(a: dict):
        rows = [r for r in read_answers() if not (r["tile"] == a["tile"] and r["point"] == str(a["point"]))]
        rows.append({k: a[k] for k in FIELDS})
        with open(ANSWERS, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=FIELDS); w.writeheader(); w.writerows(rows)
        return {}

    url = f"http://127.0.0.1:{port}"
    print(f"{len(items)} fixed points. Open {url}  (Ctrl+C to stop; answers are saved)")
    threading.Timer(1.5, lambda: webbrowser.open(url)).start()
    uvicorn.run(app, host="127.0.0.1", port=port, log_level="warning")


def report() -> None:
    info = {r["tile"]: r for r in csv.DictReader(open(DATA / "tiles.csv"))}
    log = {r["tile"]: r for r in csv.DictReader(open(LOG))}
    scene = scene_shifts()
    ans = read_answers()
    excluded = {(t["tile"], t["point"]): t.get("excluded", "") for t in targets() if t.get("excluded", "")}
    for (t, p), why in excluded.items():
        print(f"excluded {t[-4:]}-{p}: {why}")
    ok = [r for r in ans if r["status"] == "ok" and (r["tile"], r["point"]) not in excluded]
    methods = ("none", "scene median", "own only", "ours")
    rows, errs = [], defaultdict(list)
    for r in ok:
        t, k = r["tile"], info[r["tile"]]
        true = (float(r["pre_y"]) - float(r["post_y"]), float(r["pre_x"]) - float(r["post_x"]))
        d = {"none": (0.0, 0.0), "scene median": scene.get(k["catalog_id"], (0.0, 0.0)),
             "own only": (float(log[t]["est_dy"]), float(log[t]["est_dx"])), "ours": (float(k["dy"]), float(k["dx"]))}
        row = dict(tile=t, point=r["point"], source=k["align_source"], off_nadir=float(k["off_nadir"]),
                   true_dy=round(true[0], 2), true_dx=round(true[1], 2))
        for m in methods:
            e = float(np.hypot(d[m][0] - true[0], d[m][1] - true[1]))
            row[f"err_{m.replace(' ', '_')}"] = round(e, 2)
            errs[(m, "all")].append(e); errs[(m, "own" if k["align_source"] == "own" else "neighbour-filled")].append(e)
        rows.append(row)
    if not rows:
        raise SystemExit("no kept points yet")
    with open(OUT / "fixed_per_point.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
    print(f"{len(ok)} points used, {len(excluded)} excluded by the ground-only rule, "
          f"{sum(r['status'] != 'ok' for r in ans)} not found\n")
    print(f"{'tile':6s} {'pt':2s} {'source':15s} {'angle':>5s} {'true (dy, dx)':>15s} " + " ".join(f"{m:>12s}" for m in methods))
    for r in rows:
        print(f"{r['tile'][-4:]:6s} {r['point']:2s} {r['source']:15s} {r['off_nadir']:5.1f} ({r['true_dy']:6.1f},{r['true_dx']:6.1f}) "
              + " ".join(f"{r['err_' + m.replace(' ', '_')]:12.1f}" for m in methods))
    summary = dict(kept=len(ok), excluded=len(excluded), not_found=sum(r["status"] != "ok" for r in ans))
    for g in ("all", "own", "neighbour-filled"):
        if not errs[("ours", g)]:
            continue
        print(f"\n[{g}] {len(errs[('ours', g)])} points: remaining error (px; 1 px = 0.30-0.35 m)")
        for m in methods:
            e = np.array(errs[(m, g)])
            summary[f"{g}/{m}"] = dict(n=len(e), median=float(np.median(e)), mean=float(e.mean()), max=float(e.max()))
            print(f"  {m:13s} median {np.median(e):5.1f}  mean {e.mean():5.1f}  max {e.max():5.1f}")
    json.dump(summary, open(OUT / "fixed_summary.json", "w"), indent=1)
    print("\nwrote", OUT / "fixed_per_point.csv", "and", OUT / "fixed_summary.json")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("step", choices=["collect", "report"])
    ap.add_argument("--port", type=int, default=8012)
    a = ap.parse_args()
    collect(a.port) if a.step == "collect" else report()
