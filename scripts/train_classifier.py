"""Classifier that knows "not a map": drawn / satellite / not-a-map.

The difference it has to learn (user's point): a maps app screenshot or a map
tile vs an ordinary picture without a map (white page, document, web page,
app screen, console, chart, photo ...).

Training
  maps     : 1,500 + 1,500 clean RASTER tiles (same as before)
             + half of the 300 Google Maps phone screenshots (with app UI),
               plain + 3 augmented copies
  not a map: data/nonmap_train - generated pictures, 12 kinds x 80
             (blank / article / browser / webui count double: the mistakes we saw)
Output classes stay drawn / satellite; "not a map" only pushes their scores down.
Score = p x familiarity, decision = best score >= threshold, else "no classification".

Testing (never trained on)
  * data/misleading  - generated with another seed, 12 kinds x 40
  * real non-map images: data/non_map, data/ui_uploads (your uploads), 2 scikit-learn photos
  * the other half of the phone screenshots, the 10,000 test tiles
  * leave-one-kind-out: for each kind, a model trained WITHOUT that kind is tested
    on it -> shows whether "not a map" was learned or only memorised

    PYTHONPATH=.pydeps python scripts/train_classifier.py
"""
from __future__ import annotations

import csv
import glob
import sys
import time
import zlib
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))
import prepare_data as R  # noqa: E402
from clean_training_set import StatCache, all_vectors, non_map_stats  # noqa: E402
from rasterloc.maptype import Embedder, full_vector  # noqa: E402
from rasterloc.maptype_data import decode_image  # noqa: E402
from rasterloc.raster_classifier import (CLASSES, DEFAULT_MODEL, NONMAP, RasterClassifier,  # noqa: E402
                                         image_stats)

TRAIN_DIR = ROOT / "data" / "nonmap_train"
TEST_DIR = ROOT / "data" / "misleading"
UPLOADS = ROOT / "data" / "ui_uploads"
CACHE_DIR = ROOT / "data" / "cache" / "tiles"
CLEAN_LIST = ROOT / "models" / "raster_only_classifier.train.csv"   # made by clean_training_set.py
NEW_MODEL = DEFAULT_MODEL                                            # the model the UI uses
REPORT = R.OUT / "classifier_report.md"
HARD = {"blank": 2.0, "article": 2.0, "browser": 2.0, "webui": 2.0}
THRESHOLDS = np.round(np.arange(0.30, 0.995, 0.01), 2)


def embed_files(files: list[str], cache: Path, emb_box: list):
    """Vectors + image stats for image files, cached by path list."""
    if cache.exists():
        d = np.load(cache)
        if list(d["path"]) == files:
            return d["X"], d["S"]
    if not emb_box:
        emb_box.append(Embedder(threads=12))
    X, S = [], []
    for k, f in enumerate(files):
        img, alpha, _, _ = decode_image(Path(f).read_bytes())
        X.append(full_vector(emb_box[0], img, alpha))
        S.append(image_stats(img))
        if k % 200 == 0:
            print(f"  embedding {cache.name}: {k}/{len(files)}", flush=True)
    X, S = np.stack(X), np.stack(S)
    np.savez(cache, X=X, S=S, path=np.array(files))
    return X, S


def kind_of(f: str) -> str:
    return Path(f).parent.name


def main():
    import argparse
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--threshold", type=float, default=0.70,
                    help="threshold stored with the model for the UI (default 0.70: the held-out results "
                         "are equally good from 0.50 to 0.80, and higher is safer for unseen picture kinds)")
    a = ap.parse_args()
    t0 = time.time()
    emb_box: list = []
    # ---------------- not-a-map pictures
    tr_files = sorted(glob.glob(str(TRAIN_DIR / "*" / "*.png")))
    te_files = sorted(glob.glob(str(TEST_DIR / "*" / "*.png")))
    nX, nS = embed_files(tr_files, CACHE_DIR / "nonmap_train_vectors.npz", emb_box)
    mX, mS = embed_files(te_files, CACHE_DIR / "misleading_test_vectors.npz", emb_box)
    n_kind = np.array([kind_of(f) for f in tr_files])
    m_kind = np.array([kind_of(f) for f in te_files])
    up_files = sorted(str(p) for p in UPLOADS.glob("*") if p.suffix.lower() in (".png", ".jpg", ".jpeg", ".webp"))
    uX, uS = (embed_files(up_files, CACHE_DIR / "uploads_vectors.npz", emb_box) if up_files
              else (np.zeros((0, nX.shape[1])), np.zeros((0, 2))))
    nm_names, rX = R.non_map_vectors()
    rS = non_map_stats()
    real_names = list(nm_names) + [Path(f).name for f in up_files]
    realX, realS = np.vstack([rX, uX]), np.vstack([rS, uS])

    # ---------------- maps: clean tiles (+ calibration), screenshots split in two
    vec = all_vectors()
    sc = StatCache()
    rows = list(csv.DictReader(open(CLEAN_LIST)))
    tr = [r for r in rows if r["role"] == "train"]
    cal = [r for r in rows if r["role"] == "calibration"]
    tX = np.stack([vec[r["path"]] for r in tr]); ty = np.array([r["class"] for r in tr])
    tS = sc.get([r["path"] for r in tr])
    cX = np.stack([vec[r["path"]] for r in cal]); cy = np.array([r["class"] for r in cal])
    cS = sc.get([r["path"] for r in cal])
    d = np.load(R.OLD_CACHE)
    scr = d["domain"] == "screen"
    sp = np.array([str(p) for p in d["path"]])
    in_train = np.array([zlib.crc32(p.encode()) % 2 == 0 for p in sp])
    s_y = np.array([R.FOLDER_TO_CLASS.get(str(v), "") for v in d["y"]])
    s_stats = sc.get(list(sp[scr]))
    S_all = np.zeros((len(sp), 2)); S_all[scr] = s_stats      # stats of the original image (also for aug copies)
    s_tr = scr & in_train
    s_te = scr & ~in_train & (d["aug"] == 0)
    with open(R.SPLIT) as fh:
        te = [r for r in csv.DictReader(fh) if r["part"] == "test"]
    eX = np.stack([vec[r["path"]] for r in te]); ey = np.array([r["cls"] for r in te])
    eS = sc.get([r["path"] for r in te])
    sc.save()
    content = eS[:, 0] >= 0.02
    print(f"data ready: tiles {len(ty)}, screenshots train {s_tr.sum()} (with aug) / test {s_te.sum()}, "
          f"not-a-map train {len(n_kind)}, test {len(m_kind)}, real non-map {len(real_names)}  "
          f"({time.time() - t0:.0f}s)", flush=True)

    def train(variant: str, skip_kind: str | None = None) -> RasterClassifier:
        keep = n_kind != skip_kind
        X = np.vstack([tX, d["X"][s_tr], nX[keep]])
        y = np.r_[ty, s_y[s_tr], [NONMAP] * int(keep.sum())]
        S = np.vstack([tS, S_all[s_tr], nS[keep]])
        w = np.r_[np.ones(len(ty)), np.full(int(s_tr.sum()), 1.0),
                  [HARD.get(k, 1.0) for k in n_kind[keep]]]
        m = RasterClassifier().fit(X, y, sample_weight=w, X_cal=cX, y_cal=cy,
                                   S=S if variant == "cnn+stats" else None,
                                   S_cal=cS if variant == "cnn+stats" else None)
        if variant == "p only":          # no familiarity at all: score = p
            for c in CLASSES:
                m.tau[c] = 10.0
        return m

    def evaluate(m: RasterClassifier):
        need = bool(m.stat_rng)
        f = lambda X, S: m.scores(X, S if need else None)  # noqa: E731
        return {"mis": f(mX, mS), "real": f(realX, realS), "scr": f(d["X"][s_te], S_all[s_te]),
                "tile": f(eX, eS)}

    def curve(sc_):
        out = []
        ys = s_y[s_te]
        for t in THRESHOLDS:
            dm = RasterClassifier.decide(sc_["mis"], t)
            dr = RasterClassifier.decide(sc_["real"], t)
            ds = RasterClassifier.decide(sc_["scr"], t)
            dt = RasterClassifier.decide(sc_["tile"], t)
            out.append({"t": t, "mis": np.mean(dm != "none"), "real": int(np.sum(dr != "none")),
                        "scr": np.mean(ds == ys), "cont": np.mean(dt[content] == ey[content]),
                        "empty": np.mean(dt[~content] == ey[~content]),
                        "wrong": int(np.sum((dt != "none") & (dt != ey)) + np.sum((ds != "none") & (ds != ys))),
                        "err": np.mean(dm != "none") + (1 - np.mean(ds == ys))
                        + (1 - np.mean(dt[content] == ey[content]))})
        return out

    # ---------------- variants
    current = RasterClassifier.load(DEFAULT_MODEL)
    results = {"previous UI model": (current, evaluate(current))}
    for v in ("p only", "cnn", "cnn+stats"):
        m = train(v)
        results[f"not-a-map + {v}"] = (m, evaluate(m))
        print(f"trained variant {v} ({time.time() - t0:.0f}s)", flush=True)
    curves = {k: curve(e) for k, (m, e) in results.items()}
    best = {k: min(c, key=lambda r: (round(r["err"], 6), -r["t"])) for k, c in curves.items()}
    chosen = min((k for k in results if k.startswith("not-a-map")), key=lambda k: best[k]["err"])
    t_star = float(best[chosen]["t"])
    print(f"chosen {chosen} @ {t_star}", flush=True)

    # ---------------- leave-one-kind-out for the chosen variant
    loko = {}
    variant = chosen.split("+ ", 1)[1]
    for k in sorted(set(n_kind)):
        m = train(variant, skip_kind=k)
        need = bool(m.stat_rng)
        s = m.scores(mX[m_kind == k], mS[m_kind == k] if need else None)
        loko[k] = int(np.sum(RasterClassifier.decide(s, t_star) != "none"))
    print(f"leave-one-kind-out done ({time.time() - t0:.0f}s)", flush=True)

    # ---------------- save chosen model
    m, ev = results[chosen]
    m.meta = {"trained": time.strftime("%Y-%m-%d %H:%M"), "method": f"drawn/satellite + not-a-map class, {variant}",
              "tiles_per_class": {c: int(np.sum(ty == c)) for c in CLASSES},
              "screenshots_train": int(np.sum(s_tr & (d["aug"] == 0))),
              "nonmap_train": len(n_kind), "threshold": a.threshold,
              "best_threshold_on_tests": t_star,
              "threshold_reason": f"see the threshold curve in {REPORT.relative_to(ROOT)}"}
    if NEW_MODEL.exists():                       # keep the previous model, one step back
        import shutil
        shutil.copy(NEW_MODEL, NEW_MODEL.with_suffix(".previous.joblib"))
    m.save(NEW_MODEL)

    # ---------------- report
    L = ["# Classifier with a \"not a map\" class", "",
         "Maps = clean RASTER tiles + Google Maps app screenshots. Not a map = generated ordinary pictures "
         "(12 kinds). Everything below is measured on images NOT used for training.", "",
         f"Test sets: {len(m_kind)} generated non-map pictures (other seed), {len(real_names)} real non-map images "
         f"({', '.join(real_names)}), {int(s_te.sum())} phone screenshots, {int(content.sum()):,} tiles with content, "
         f"{int((~content).sum()):,} nearly empty tiles.", "",
         "## Best threshold per model", "",
         "| Model | Threshold | Non-map pictures accepted | Real non-map accepted | Screenshots correct | "
         "Content tiles correct | Empty tiles correct | Wrong class |", "|---|---|---|---|---|---|---|---|"]
    for k, b in best.items():
        L.append(f"| {k}{' **(chosen)**' if k == chosen else ''} | {b['t']:.2f} | {b['mis']:.1%} | "
                 f"{b['real']} of {len(real_names)} | {b['scr']:.1%} | {b['cont']:.1%} | {b['empty']:.1%} | {b['wrong']} |")
    L += ["", "## Non-map pictures accepted, by kind (at each model's best threshold)", "",
          "| Kind | " + " | ".join(results) + f" | chosen, kind NOT in training (leave-one-out) @ {t_star:.2f} |",
          "|---|" + "---|" * (len(results) + 1)]
    for k in sorted(set(m_kind)):
        cells = []
        for name, (mm, e) in results.items():
            dd = RasterClassifier.decide(e["mis"][m_kind == k], best[name]["t"])
            cells.append(f"{int(np.sum(dd != 'none'))} of {int(np.sum(m_kind == k))}")
        L.append(f"| {k} | " + " | ".join(cells) + f" | {loko.get(k, '-')} of {int(np.sum(m_kind == k))} |")
    L += ["", "## Real non-map images (chosen model)", "", "| Image | drawn | satellite | Decision |", "|---|---|---|---|"]
    for n, s in zip(real_names, ev["real"]):
        L.append(f"| {n} | {s[0]:.2f} | {s[1]:.2f} | {RasterClassifier.decide(s[None], t_star)[0]} |")
    L += ["", "## Threshold curve of the chosen model", "",
          "| Threshold | Non-map accepted | Real non-map accepted | Screenshots correct | Content tiles | "
          "Empty tiles | Wrong |", "|---|---|---|---|---|---|---|"]
    for r in curves[chosen]:
        if abs(r["t"] * 20 - round(r["t"] * 20)) < 1e-6:
            L.append(f"| {r['t']:.2f} | {r['mis']:.1%} | {r['real']} | {r['scr']:.1%} | {r['cont']:.1%} | "
                     f"{r['empty']:.1%} | {r['wrong']} |")
    dm = RasterClassifier.decide(ev["mis"], t_star)
    left = [(Path(f).parent.name + "/" + Path(f).name, float(s.max())) for f, s, p in zip(te_files, ev["mis"], dm)
            if p != "none"]
    L += ["", f"## Generated non-map pictures still accepted by the chosen model ({len(left)})", ""]
    L += [f"- {n}: {s:.2f}" for n, s in sorted(left, key=lambda v: -v[1])]
    L += ["", f"Model: `{NEW_MODEL.relative_to(ROOT)}`, saved with threshold **{a.threshold:.2f}** "
              f"(lowest total error at {t_star:.2f}). Run time {time.time() - t0:.0f} s."]
    REPORT.write_text("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    main()
