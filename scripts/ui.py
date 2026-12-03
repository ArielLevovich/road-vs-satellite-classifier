"""Small web UI for the drawn-vs-satellite raster classifier.

    python scripts/ui.py --port 8050

Upload a photo, or load random samples from each RASTER folder / the non-map
photos. The Demo panel feeds the pictures in demo/ (5 satellite + 1 road tile from test
areas never used in training, and 4 generated non-map test pictures) to the model step
by step, for presentations. Every image shows its two scores (drawn, satellite) and the decision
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
DEMO = ROOT / "demo"
IMG_EXT = (".png", ".jpg", ".jpeg", ".webp")


def demo_files() -> dict[str, Path]:
    files = [p for p in DEMO.glob("*") if p.suffix.lower() in IMG_EXT]
    order = {"satellite": 0, "road": 1, "nonmap": 2}
    return {p.name: p for p in sorted(files, key=lambda p: (order.get(p.name.split("_")[0], 3), p.name))}


@app.get("/api/demo/list")
def demo_list():
    out = []
    for name, p in demo_files().items():
        img, _, _, _ = decode_image(p.read_bytes())
        kind = name.split("_")[0]
        out.append({"name": name, "truth": "not a map" if kind == "nonmap" else kind, "img": thumb(img, 160)})
    return out


@app.get("/api/demo/run")
def demo_run(name: str):
    files = demo_files()
    if name not in files:
        raise HTTPException(404, name)
    img, alpha, _, _ = decode_image(files[name].read_bytes())
    kind = name.split("_")[0]
    return run(img, alpha, name, "demo · " + ("not a map" if kind == "nonmap" else kind))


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
 .demo{background:#fff;border-radius:8px;box-shadow:0 1px 3px #0002;padding:12px;margin-bottom:16px}
 .demo h2{font-size:16px;margin:0 8px 0 0;display:inline}
 .tray{display:flex;gap:10px;margin:10px 0;flex-wrap:wrap}
 .thumb{position:relative;cursor:pointer;border:3px solid transparent;border-radius:8px;transition:.3s}
 .thumb img{width:92px;height:92px;border-radius:5px;display:block}
 .thumb .tag{font-size:11px;text-align:center;color:#555}
 .thumb:hover{border-color:#9cc3ef} .thumb.busy{border-color:#f0a500;transform:scale(1.08)}
 .thumb.done img{opacity:.45} .thumb .ok{position:absolute;top:4px;left:4px;font-size:11px;font-weight:700;
   background:#fff;border-radius:4px;padding:1px 4px}
 .machine{display:flex;align-items:stretch;gap:6px;flex-wrap:wrap}
 .stage{flex:1;min-width:120px;border:2px dashed #cfd5de;border-radius:8px;padding:8px;text-align:center;
   font-size:13px;color:#8a93a3;transition:.25s;background:#fafbfc}
 .stage b{display:block;font-size:20px;margin-bottom:2px} .stage small{display:block;font-size:11px}
 .stage.on{border:2px solid #f0a500;background:#fff6e0;color:#1d2330;transform:translateY(-3px)}
 .stage.win{border:2px solid #2f9e6e;background:#e6f6ee;color:#1d2330}
 .stage.lose{border:2px solid #d33;background:#fde8e8;color:#1d2330}
 .arrow{align-self:center;color:#b5bcc8;font-size:18px}
 #st0 img{width:56px;height:56px;border-radius:4px;display:block;margin:2px auto}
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
<div class="demo">
 <h2>🎬 Demo: feeding pictures to the model</h2>
 <button onclick="feedAll()">▶ Feed all</button> <button onclick="demoReset()">↺ reset</button>
 <span style="color:#777;font-size:12px">&nbsp;click a picture to feed it · 🛰️ ✏️ maps + 🚫 not-a-map pictures, none seen in training</span>
 <div class="tray" id="tray"></div>
 <div class="machine">
  <div class="stage" id="st0"><b>🖼️</b>Image<small>any picture</small></div><span class="arrow">➜</span>
  <div class="stage" id="st1"><b>✂️</b>Prepare<small>JPEG · crop · 224×224</small></div><span class="arrow">➜</span>
  <div class="stage" id="st2"><b>🧠</b>EfficientNet<small>1,280 numbers + 11 measurements</small></div><span class="arrow">➜</span>
  <div class="stage" id="st3"><b>📊</b>Score<small>p × familiarity</small></div><span class="arrow">➜</span>
  <div class="stage" id="st4"><b>✅</b>Answer<small id="ans">threshold __THR__</small></div>
 </div>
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
// ---------------- demo
const sleep = ms => new Promise(r => setTimeout(r, ms));
let demo = [], feeding = false;
async function demoLoad(){
  const r = await fetch('api/demo/list'); demo = r.ok ? await r.json() : [];
  document.getElementById('tray').innerHTML = demo.length ? demo.map((d,i) =>
    `<div class="thumb" id="th${i}" onclick="feed(${i})"><img src="${d.img}"><div class="tag">${d.truth}</div></div>`).join('')
    : '<i>no demo pictures (folder demo/ is empty)</i>'; }
function stages(cls, upto){ for (let k=0;k<5;k++){ const e=document.getElementById('st'+k);
  e.classList.remove('on','win','lose'); if (k<=upto && cls) e.classList.add(k<upto?'on':cls); } }
async function feed(i){
  if (feeding) return; feeding = true;
  const d = demo[i], th = document.getElementById('th'+i);
  th.classList.add('busy'); th.classList.remove('done'); th.querySelector('.ok')?.remove();
  const st0 = document.getElementById('st0');
  st0.innerHTML = `<b>🖼️</b>Image<img src="${d.img}"><small>${d.name}</small>`;
  document.getElementById('ans').textContent = '…';
  const res = fetch(`api/demo/run?name=${encodeURIComponent(d.name)}`).then(r => r.json());
  for (let k=0;k<4;k++){ stages('on', k+1); await sleep(650); }
  const it = await res, lab = decide(it.scores), best = Math.max(...CLASSES.map(c=>it.scores[c]));
  const want = d.truth === 'not a map' ? null : (d.truth === 'road' ? 'drawn' : 'satellite');
  const correct = (lab || null) === want;
  stages(correct ? 'win' : 'lose', 4);
  document.getElementById('ans').innerHTML = lab
    ? `<b style="font-size:15px;display:inline">${lab === 'drawn' ? '✏️ drawn' : '🛰️ satellite'}</b> · ${(best*100).toFixed(0)}%`
    : `<b style="font-size:15px;display:inline">❔ no classification</b>`;
  th.classList.remove('busy'); th.classList.add('done');
  th.insertAdjacentHTML('beforeend', `<span class="ok">${correct ? '✓' : '✗'} ${lab || 'no class.'}</span>`);
  add([it]); await sleep(500); feeding = false; }
async function feedAll(){ for (let i=0;i<demo.length;i++){ while (feeding) await sleep(100); await feed(i); await sleep(400); } }
function demoReset(){ stages(null, -1); demoLoad();
  document.getElementById('st0').innerHTML = '<b>🖼️</b>Image<small>any picture</small>';
  document.getElementById('ans').textContent = 'threshold ' + thr().toFixed(2); }
demoLoad();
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
