"""Small web UI for the drawn-vs-satellite raster classifier.

    python scripts/ui.py --port 8050

Upload a photo, or load random samples from each RASTER folder / the non-map
photos. Every image shows its two scores (drawn, satellite) and the decision
for the threshold on the slider: the class whose score reaches the threshold,
otherwise "no classification".
"""
from __future__ import annotations

import argparse
import base64
import csv
import random
import sys
import threading
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from fastapi import FastAPI, HTTPException, Request  # noqa: E402
from fastapi.responses import HTMLResponse  # noqa: E402

from rasterloc.data import decode_image  # noqa: E402
from rasterloc.raster_classifier import (CLASSES, DEFAULT_MODEL, DEFAULT_THRESHOLD,  # noqa: E402
                                         RasterClassifier, non_map_files)

app = FastAPI()
MODEL: RasterClassifier | None = None
LOCK = threading.Lock()
FOLDERS: dict[str, list[str]] = {}
THRESHOLD = DEFAULT_THRESHOLD     # replaced by the threshold stored with the model


def non_map_samples() -> list[tuple[str, np.ndarray]]:
    from sklearn.datasets import load_sample_images
    ds = load_sample_images()
    out = [(Path(n).name, np.ascontiguousarray(im[..., ::-1])) for n, im in zip(ds.filenames, ds.images)]
    return out + [(p.name, p) for p in non_map_files()]


def thumb(img: np.ndarray, side: int = 256) -> str:
    h, w = img.shape[:2]
    s = side / max(h, w)
    if s < 1:
        img = cv2.resize(img, (int(w * s), int(h * s)), interpolation=cv2.INTER_AREA)
    ok, buf = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, 85])
    return "data:image/jpeg;base64," + base64.b64encode(buf).decode()


def run(img: np.ndarray, alpha, name: str, truth: str) -> dict:
    with LOCK:
        r = MODEL.classify_image(img, alpha, threshold=THRESHOLD)
    return {"name": name, "truth": truth, "img": thumb(img), **r}


UPLOADS = ROOT / "data" / "ui_uploads"


def save_upload(data: bytes, name: str, r: dict):
    """Keep every uploaded image + its result, to study the cases that go wrong."""
    import time
    UPLOADS.mkdir(parents=True, exist_ok=True)
    stamp = time.strftime("%Y%m%d_%H%M%S")
    safe = "".join(ch if ch.isalnum() or ch in "._-" else "_" for ch in Path(name).name)[-80:]
    (UPLOADS / f"{stamp}_{safe}").write_bytes(data)
    log = UPLOADS / "log.csv"
    new = not log.exists()
    with open(log, "a", newline="") as fh:
        w = csv.writer(fh)
        if new:
            w.writerow(["file", "label", "threshold"] + [f"score_{c}" for c in CLASSES]
                       + [f"p_{c}" for c in CLASSES] + [f"fam_cnn_{c}" for c in CLASSES]
                       + ["fam_stats", "edges", "white"])
        w.writerow([f"{stamp}_{safe}", r["label"] or "none", r["threshold"]]
                   + [f"{r['scores'][c]:.4f}" for c in CLASSES] + [f"{r['p'][c]:.4f}" for c in CLASSES]
                   + [f"{r.get('familiarity_cnn', r['familiarity'])[c]:.4f}" for c in CLASSES]
                   + [f"{r.get('familiarity_stats', {}).get('drawn', 1.0):.4f}",
                      f"{r.get('image_stats', {}).get('edges', -1):.4f}",
                      f"{r.get('image_stats', {}).get('white', -1):.4f}"])


@app.get("/", response_class=HTMLResponse)
def index():
    return PAGE.replace("__THR__", str(THRESHOLD)).replace(
        "__META__", ", ".join(f"{k}: {v}" for k, v in MODEL.meta.items()))


@app.post("/api/classify")
async def classify(request: Request, name: str = "upload"):
    data = await request.body()
    try:
        img, alpha, _, _ = decode_image(data)
    except Exception:
        raise HTTPException(400, "not an image")
    out = run(img, alpha, name, "uploaded")
    save_upload(data, name, out)
    return out


@app.get("/api/sample")
def sample(kind: str, n: int = 6):
    n = max(1, min(n, 24))
    out = []
    if kind == "nonmap":
        items = non_map_samples()
        for name, x in random.sample(items, min(n, len(items))):
            if isinstance(x, Path):
                img, alpha, _, _ = decode_image(x.read_bytes())
            else:
                img, alpha = x, None
            out.append(run(img, alpha, name, "non-map photo"))
        return out
    if kind not in FOLDERS:
        raise HTTPException(404, f"no {kind} tiles here (RASTER data not installed); upload images instead")
    for p in random.sample(FOLDERS[kind], n):
        img, alpha, _, _ = decode_image(Path(p).read_bytes())
        out.append(run(img, alpha, Path(p).name, f"RASTER/{kind}"))
    return out


PAGE = r"""<!doctype html><html><head><meta charset="utf-8">
<title>Raster classifier</title>
<style>
 body{font-family:system-ui,sans-serif;margin:20px;background:#f6f7f9;color:#1d2330}
 h1{font-size:20px;margin:0 0 4px} .meta{color:#666;font-size:12px;margin-bottom:14px}
 .bar{display:flex;gap:10px;align-items:center;flex-wrap:wrap;background:#fff;padding:12px;
      border-radius:8px;box-shadow:0 1px 3px #0002;margin-bottom:16px;position:sticky;top:0;z-index:2}
 button{padding:7px 12px;border:1px solid #c8ccd4;background:#fff;border-radius:6px;cursor:pointer}
 button:hover{background:#eef1f6} #thr{width:220px} #thrv{font-weight:600;width:40px}
 .grid{display:grid;grid-template-columns:repeat(auto-fill,minmax(250px,1fr));gap:14px}
 .card{background:#fff;border-radius:8px;box-shadow:0 1px 3px #0002;padding:10px}
 .card img{width:100%;height:200px;object-fit:contain;background:#eee;border-radius:4px}
 .name{font-size:11px;color:#666;word-break:break-all;margin:4px 0}
 .row{display:flex;align-items:center;gap:6px;font-size:13px;margin:3px 0}
 .row .lbl{width:64px} .track{flex:1;height:12px;background:#e6e8ec;border-radius:6px;position:relative}
 .fill{height:100%;border-radius:6px} .drawn{background:#3d7cc9} .satellite{background:#2f9e6e}
 .mark{position:absolute;top:-3px;width:2px;height:18px;background:#d33}
 .val{width:44px;text-align:right;font-variant-numeric:tabular-nums}
 .res{margin-top:6px;font-weight:700;font-size:16px;padding:6px 10px;border-radius:4px;display:block;text-align:center}
 .res.ok{background:#e3f1ff} .res.none{background:#fde8e8;color:#a11}
 .detail{font-size:11px;color:#777;margin-top:4px}
 .stats{font-size:13px;color:#333}
</style></head><body>
<h1>Raster classifier: drawn (road + terrain) vs satellite</h1>
<div class="meta">model: __META__</div>
<div class="bar">
 <input type="file" id="file" accept="image/*" multiple>
 <span>Random samples:</span>
 <button onclick="sample('road')">road</button>
 <button onclick="sample('terrain')">terrain</button>
 <button onclick="sample('satellite')">satellite</button>
 <button onclick="sample('hybrid')">hybrid (not a class)</button>
 <button onclick="sample('nonmap')">non-map photos</button>
 <button onclick="clearAll()">clear</button>
 <span style="margin-left:auto">Threshold</span>
 <input type="range" id="thr" min="0.05" max="0.99" step="0.01" value="__THR__" oninput="redraw()">
 <span id="thrv"></span>
</div>
<div class="stats" id="stats"></div>
<div class="grid" id="grid"></div>
<script>
const CLASSES = ["drawn", "satellite"];
let items = [];
function thr(){ return parseFloat(document.getElementById('thr').value); }
function decide(s){ const best = CLASSES.reduce((a,b)=> s[a]>=s[b]?a:b);
  return s[best] >= thr() ? best : null; }
function card(it){
  const t = thr(), lab = decide(it.scores);
  let h = `<div class="card"><img src="${it.img}"><div class="name">${it.truth} · ${it.name}</div>`;
  for (const c of CLASSES){ const v = it.scores[c];
    h += `<div class="row"><span class="lbl">${c}</span><div class="track">
      <div class="fill ${c}" style="width:${(v*100).toFixed(1)}%"></div>
      <div class="mark" style="left:${t*100}%"></div></div><span class="val">${(v*100).toFixed(1)}%</span></div>`; }
  h += lab ? `<div class="res ok">MAP → ${lab}</div>`
           : `<div class="res none">no classification (not a map / unsure)</div>`;
  h += `<div class="detail">Score = "if it is a map, which kind" × "does it look like a map".<br>
        If it is a map, which kind: ${CLASSES.map(c=>c+' '+(it.p[c]*100).toFixed(0)+'%').join(', ')}<br>
        Looks like a map (${CLASSES.join(' / ')}): ${CLASSES.map(c=>(it.familiarity[c]*100).toFixed(0)+'%').join(' / ')}</div></div>`;
  return h; }
function redraw(){
  document.getElementById('thrv').textContent = thr().toFixed(2);
  document.getElementById('grid').innerHTML = items.map(card).join('');
  const by = {}; for (const it of items){ const l = decide(it.scores) || 'no classification';
    (by[it.truth] ??= {})[l] = ((by[it.truth]||{})[l]||0) + 1; }
  document.getElementById('stats').innerHTML = Object.entries(by).map(([k,v]) =>
    `<b>${k}</b>: ` + Object.entries(v).map(([l,n])=>`${l} ${n}`).join(', ')).join(' &nbsp;|&nbsp; ')
    + (items.length ? '<br><br>' : ''); }
function add(list){ items = list.concat(items); redraw(); }
async function sample(kind){
  const r = await fetch(`api/sample?kind=${kind}&n=6`);
  if (!r.ok) { alert(await r.text()); return; } add(await r.json()); }
document.getElementById('file').onchange = async (e) => {
  for (const f of e.target.files){
    const r = await fetch(`api/classify?name=${encodeURIComponent(f.name)}`, {method:'POST', body:f});
    if (!r.ok) { alert(f.name + ': ' + await r.text()); continue; } add([await r.json()]); }
  e.target.value = ''; };
function clearAll(){ items = []; redraw(); }
redraw();
</script></body></html>"""


def main():
    global MODEL
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, default=8050)
    ap.add_argument("--model", default=str(DEFAULT_MODEL))
    a = ap.parse_args()
    global THRESHOLD
    MODEL = RasterClassifier.load(a.model)
    THRESHOLD = float(MODEL.meta.get("threshold", DEFAULT_THRESHOLD))
    index = ROOT / "data" / "gt_index.csv"        # only for the "random samples" buttons
    if index.exists():
        with open(index) as fh:
            for r in csv.DictReader(fh):
                if Path(r["path"]).exists():
                    FOLDERS.setdefault(r["cls"], []).append(r["path"])
    MODEL.classify_image(np.full((64, 64, 3), 200, np.uint8))     # load the CNN once
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=a.port, log_level="warning")


if __name__ == "__main__":
    main()
