"""Cleaner training set for the drawn-vs-satellite classifier.

Same model, same score (p x familiarity), same threshold 0.7. Only the
training data changes:

  1. Empty tiles out: tiles with almost no edges (open sea, flat background,
     uniform fields) teach "a flat square = this class" and make blank photos
     score 1.0. A tile is kept only if >= MIN_EDGES of its pixels are edges.
  2. Near-duplicates out: a tile whose CNN embedding is almost identical to one
     already kept (cosine distance < DUP_DIST) is skipped.
  3. Familiarity range from held-out tiles: 500 more clean tiles per class from
     the training places (not trained on) set tau / scale.
  4. Image-statistics familiarity: the range of edge share and pure-white share
     of the class tiles is learned too; an image with far less detail (blank
     page) or far more pure white (document) than any map tile is unfamiliar.

Tiles come only from the training places (same split as before), so the
10,000 test tiles stay unseen and the comparison with the old model is fair.
RASTER tiles only, no non-map photos in training. The blank / flat images in
the report are generated here for TESTING only.

    PYTHONPATH=.pydeps python scripts/clean_training_set.py [--min-edges 0.01]
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))
import prepare_data as R  # noqa: E402
from rasterloc.maptype_data import load_image, tile_group  # noqa: E402
from rasterloc.raster_classifier import (CLASSES, DEFAULT_MODEL, DEFAULT_THRESHOLD,  # noqa: E402
                                         FOLDER_TO_CLASS, RasterClassifier, _unit, image_stats,
                                         non_map_files)

STATS = ROOT / "data" / "cache" / "tiles" / "stats.csv"
NEW_MODEL = ROOT / "models" / "raster_only_classifier.joblib"
N_TRAIN, N_CAL = 1500, 500
DUP_DIST = 0.02


# ------------------------------------------------------------------ data

def all_vectors() -> dict[str, np.ndarray]:
    vec = {}
    d = np.load(R.CACHE)
    vec.update(zip(map(str, d["path"]), d["X"]))
    d = np.load(R.OLD_CACHE)
    for p, x, a, dom in zip(d["path"], d["X"], d["aug"], d["domain"]):
        if a == 0 and dom == "tile":
            vec[str(p)] = x
    for f in sorted(R.FULL_DIR.glob("chunk_*.npz")):
        d = np.load(f)
        vec.update(zip(map(str, d["path"]), d["X"]))
    return vec


def _stats(path: str) -> np.ndarray:
    return image_stats(load_image(path)[0])


class StatCache:
    """image_stats() (edge share, pure-white share) per tile, cached on disk."""

    def __init__(self):
        self.v = {}
        if STATS.exists():
            with open(STATS) as fh:
                self.v = {r["path"]: np.array([float(r["edges"]), float(r["white"])])
                          for r in csv.DictReader(fh)}
        self.n0 = len(self.v)

    def get(self, paths: list[str]) -> np.ndarray:
        miss = list(dict.fromkeys(p for p in paths if p not in self.v))
        if miss:
            with ThreadPoolExecutor(8) as ex:
                self.v.update(zip(miss, ex.map(_stats, miss)))
        return np.stack([self.v[p] for p in paths]) if paths else np.zeros((0, 2))

    def edges(self, paths: list[str]) -> np.ndarray:
        return self.get(paths)[:, 0]

    def save(self):
        if len(self.v) > self.n0:
            with open(STATS, "w", newline="") as fh:
                w = csv.writer(fh)
                w.writerow(["path", "edges", "white"])
                w.writerows((p, f"{e:.5f}", f"{wh:.5f}") for p, (e, wh) in self.v.items())


def pick_clean(rows: list[dict], vec, edges: StatCache, n: int, min_edges: float, rng,
               zoom_quota: dict[int, int] | None = None):
    """Walk the candidates in random order, keep tiles with enough edges that are
    not near-duplicates of a tile already kept. With zoom_quota, fill each zoom
    first (keeps satellite zooms matched to drawn), then any zoom."""
    order = [rows[i] for i in rng.permutation(len(rows))]
    if zoom_quota:
        first = []
        left = dict(zoom_quota)
        for r in order:
            if left.get(r["z"], 0) > 0:
                first.append(r)
                left[r["z"]] -= 1
        ids = {id(r) for r in first}
        order = first + [r for r in order if id(r) not in ids]
    kept, kept_u = [], np.zeros((0, 1280), np.float32)
    stats = {"seen": 0, "empty": 0, "duplicate": 0}
    for k in range(0, len(order), 512):
        block = order[k:k + 512]
        e = edges.edges([r["path"] for r in block])
        for r, ef in zip(block, e):
            stats["seen"] += 1
            if ef < min_edges:
                stats["empty"] += 1
                continue
            u = _unit(vec[r["path"]])
            if len(kept_u) and float((1.0 - kept_u @ u[0]).min()) < DUP_DIST:
                stats["duplicate"] += 1
                continue
            kept.append(r)
            kept_u = np.vstack([kept_u, u])
            if len(kept) == n:
                return kept, stats
    return kept, stats


# ------------------------------------------------------------------ test images

def blank_images() -> dict[str, np.ndarray]:
    """Flat / almost flat images. Generated for TESTING only, never trained on."""
    rng = np.random.default_rng(0)

    def mk(color=(255, 255, 255), h=600, w=800):
        return np.full((h, w, 3), color, np.uint8)

    out = {}
    out["white"] = mk()
    a = mk(); a[:80] = (200, 120, 40); out["white + blue strip"] = a
    a = mk(); cv2.circle(a, (400, 300), 60, (230, 160, 60), -1); out["white + blue blob"] = a
    a = mk(); a[:, :300] = (210, 150, 80); out["white + blue half"] = a
    out["light blue"] = mk((250, 230, 200))
    out["map water blue"] = mk((255, 218, 170))
    out["map background beige"] = mk((239, 243, 245))
    out["light gray"] = mk((247, 247, 248))
    out["mid gray"] = mk((128, 128, 128))
    out["black"] = mk((0, 0, 0))
    out["dark sea blue"] = mk((160, 102, 80))
    out["green"] = mk((120, 190, 120))
    a = mk().astype(np.int16) - rng.integers(0, 25, (600, 800, 3)); out["white + noise"] = a.clip(0, 255).astype(np.uint8)
    a = mk(); a[:150] = (220, 150, 70); a = (a.astype(np.int16) - rng.integers(0, 20, a.shape)).clip(0, 255).astype(np.uint8)
    out["white + blue + noise"] = a
    g = np.linspace(180, 255, 800).astype(np.uint8)
    out["white-blue gradient"] = np.dstack([np.full((600, 800), 255, np.uint8), np.tile(g, (600, 1)), np.tile(g, (600, 1))])
    a = mk(); cv2.putText(a, "hello", (200, 330), cv2.FONT_HERSHEY_SIMPLEX, 4, (60, 60, 60), 8); out["white + text"] = a
    words = "the quick brown fox jumps over lazy dog map report data model test street city north road".split()

    def page(size=0.7, thick=1, lines=None, font=cv2.FONT_HERSHEY_SIMPLEX, color=(30, 30, 30), bg=255):
        a = np.full((1100, 850, 3), bg, np.uint8)
        step = int(40 * size) + 8
        for i in range(lines or 1000 // step):
            cv2.putText(a, " ".join(rng.choice(words, 8)), (50, 60 + i * step), font, size, color, thick,
                        cv2.LINE_AA)
        return a
    out["text page"] = page()
    out["text page, large font"] = page(1.2, 2)
    out["text page, 4 lines"] = page(lines=4)
    out["text page, title only"] = page(2, 3, lines=1)
    out["text page, blue text"] = page(color=(180, 90, 20))
    out["text page, script font"] = page(1.0, font=cv2.FONT_HERSHEY_SCRIPT_SIMPLEX)
    out["text page, off-white paper"] = page(bg=238)
    a = mk((255, 255, 255), 800, 800)
    for i in range(0, 800, 80):
        cv2.line(a, (0, i), (800, i), (0, 0, 0), 1)
        cv2.line(a, (i, 0), (i, 800), (0, 0, 0), 1)
    for r in range(10):
        for c in range(10):
            cv2.putText(a, str(rng.integers(100)), (c * 80 + 20, r * 80 + 50), cv2.FONT_HERSHEY_SIMPLEX, 0.8,
                        (0, 0, 0), 1)
    out["table with numbers"] = a
    return out


def blank_vectors():
    from rasterloc.maptype import Embedder, full_vector
    emb = Embedder(threads=8)
    imgs = blank_images()
    return (list(imgs), np.stack([full_vector(emb, im, None) for im in imgs.values()]),
            np.stack([image_stats(im) for im in imgs.values()]))


def non_map_stats() -> np.ndarray:
    """image_stats in the order of prepare_data.non_map_vectors()."""
    from sklearn.datasets import load_sample_images
    ims = [np.ascontiguousarray(rgb[..., ::-1]) for rgb in load_sample_images().images]
    ims += [load_image(p)[0] for p in non_map_files()]
    return np.stack([image_stats(im) for im in ims])


# ------------------------------------------------------------------ report

def summary(m: RasterClassifier, X, y, S=None, thr=DEFAULT_THRESHOLD) -> dict:
    s = m.scores(X, S)
    pred = RasterClassifier.decide(s, thr)
    return {"n": len(y), "correct": int(np.sum(pred == y)), "no_class": int(np.sum(pred == "none")),
            "wrong": int(np.sum((pred != "none") & (pred != y)))}


def fmt(r: dict) -> str:
    n = max(r["n"], 1)
    return (f"{r['correct']:,} ({r['correct'] / n:.1%}) | {r['no_class']:,} ({r['no_class'] / n:.1%}) | "
            f"{r['wrong']:,} ({r['wrong'] / n:.2%})")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--min-edges", type=float, default=0.01,
                    help="keep a training tile only if at least this fraction of its pixels are edges")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--threshold", type=float, default=0.65,
                    help="threshold stored with the model (0.65 = best in reports/threshold_sweep.md)")
    a = ap.parse_args()
    t0 = time.time()
    rng = np.random.default_rng(a.seed)

    vec = all_vectors()
    test_groups = set(json.loads((R.SPLIT.parent / "test_groups.json").read_text()))
    with open(R.SPLIT) as fh:
        split = list(csv.DictReader(fh))
    test_paths = {r["path"] for r in split if r["part"] == "test"}

    rows = []
    with open(R.INDEX) as fh:
        for r in csv.DictReader(fh):
            if r["cls"] in FOLDER_TO_CLASS and r["path"] in vec and r["path"] not in test_paths:
                z, x, y = int(r["z"]), int(r["x"]), int(r["y"])
                g = tile_group(z, x, y)
                if g not in test_groups:
                    rows.append({"path": r["path"], "cls": FOLDER_TO_CLASS[r["cls"]], "z": z, "key": (z, x, y)})
    drawn = list({r["key"]: r for r in rows if r["cls"] == "drawn"}.values())  # road = terrain pixels
    sat = [r for r in rows if r["cls"] == "satellite"]
    print(f"candidates from training places (already embedded): drawn {len(drawn):,}, satellite {len(sat):,}",
          flush=True)

    edges = StatCache()
    need = N_TRAIN + N_CAL
    d_kept, d_st = pick_clean(drawn, vec, edges, need, a.min_edges, rng)
    quota = {}
    for r in d_kept:
        quota[r["z"]] = quota.get(r["z"], 0) + 1
    s_kept, s_st = pick_clean(sat, vec, edges, need, a.min_edges, rng, quota)
    edges.save()
    print(f"drawn: kept {len(d_kept)} {d_st}\nsatellite: kept {len(s_kept)} {s_st}", flush=True)
    if min(len(d_kept), len(s_kept)) < need:
        print("WARNING: not enough clean candidates; embed more tiles (stage full-embed) first", flush=True)

    def split_tc(kept):
        tr, cal = kept[:N_TRAIN], kept[N_TRAIN:]
        return tr, cal

    d_tr, d_cal = split_tc(d_kept)
    s_tr, s_cal = split_tc(s_kept)
    Xtr = np.stack([vec[r["path"]] for r in d_tr + s_tr])
    ytr = np.array([r["cls"] for r in d_tr + s_tr])
    Xcal = np.stack([vec[r["path"]] for r in d_cal + s_cal])
    ycal = np.array([r["cls"] for r in d_cal + s_cal])

    Str = edges.get([r["path"] for r in d_tr + s_tr])
    Scal = edges.get([r["path"] for r in d_cal + s_cal])
    edges.save()
    new = RasterClassifier().fit(Xtr, ytr, X_cal=Xcal, y_cal=ycal, S=Str, S_cal=Scal)
    print("image-statistics ranges:", new.stat_rng, flush=True)
    new.meta = {"trained": time.strftime("%Y-%m-%d %H:%M"), "method": "clean training set",
                "tiles_per_class": {c: int(np.sum(ytr == c)) for c in CLASSES},
                "calibration_tiles_per_class": {c: int(np.sum(ycal == c)) for c in CLASSES},
                "min_edges": a.min_edges, "dup_dist": DUP_DIST, "image_stats": True,
                "threshold": a.threshold}
    new.save(NEW_MODEL)
    with open(NEW_MODEL.with_suffix(".train.csv"), "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["path", "class", "z", "role"])
        w.writerows([(r["path"], r["cls"], r["z"], "train") for r in d_tr + s_tr]
                    + [(r["path"], r["cls"], r["z"], "calibration") for r in d_cal + s_cal])
    # baseline = the first model: 1,500 random (not cleaned) pool tiles per class
    Xp, cp, pp, _, _ = R.load_split()
    old = RasterClassifier().fit(Xp[pp == "pool"], cp[pp == "pool"])

    # ---------------- evaluation: same 10k test tiles, screenshots, non-map, blank images
    te = [r for r in split if r["part"] == "test"]
    Xte = np.stack([vec[r["path"]] for r in te])
    yte = np.array([r["cls"] for r in te])
    Ste = edges.get([r["path"] for r in te])
    ete = Ste[:, 0]
    full = ete >= a.min_edges
    Xsc, ysc = R.screenshots()
    d = np.load(R.OLD_CACHE)
    Ssc = edges.get([str(p) for p in d["path"][(d["domain"] == "screen") & (d["aug"] == 0)]])
    edges.save()
    nm_names, nmX = R.non_map_vectors()
    Snm = non_map_stats()
    bl_names, blX, Sbl = blank_vectors()

    L = ["# Cleaner training set: old model vs new model", "",
         f"Same score (p x familiarity), same threshold {DEFAULT_THRESHOLD}. Only the training data changed.", "",
         "## What changed in training", "",
         "| | Old model | New model |", "|---|---|---|",
         f"| Training tiles per class | 1,500 drawn + 1,500 satellite (random) | "
         f"{np.sum(ytr == 'drawn'):,} drawn + {np.sum(ytr == 'satellite'):,} satellite (clean) |",
         f"| Empty tiles (< {a.min_edges:.0%} edge pixels) | kept | removed |",
         f"| Near-duplicates (cosine < {DUP_DIST}) | kept | removed |",
         "| Familiarity range from | training tiles themselves | 500 held-out clean tiles per class |",
         "| Familiarity also checks edge share + pure-white share | no | yes (range of the class tiles) |",
         f"| tau drawn / satellite | {old.tau['drawn']:.3f} / {old.tau['satellite']:.3f} | "
         f"{new.tau['drawn']:.3f} / {new.tau['satellite']:.3f} |", "",
         f"Tiles looked at to get {need:,} clean ones: drawn {d_st['seen']:,} "
         f"({d_st['empty']:,} empty, {d_st['duplicate']:,} duplicates skipped), satellite {s_st['seen']:,} "
         f"({s_st['empty']:,} empty, {s_st['duplicate']:,} duplicates skipped).", "",
         "## 1. Images that are NOT maps (should be \"no classification\")", "",
         "Blank / flat images are generated for this test only. Score = the highest of the two class scores.", "",
         "| Image | Old: score -> decision | New: score -> decision |", "|---|---|---|"]
    so_bl, sn_bl = old.scores(blX), new.scores(blX, Sbl)
    so_nm, sn_nm = old.scores(nmX), new.scores(nmX, Snm)

    def dec(s):
        return f"{s.max():.2f} -> {RasterClassifier.decide(s[None])[0]}"
    for n, so, sn in list(zip(bl_names, so_bl, sn_bl)) + list(zip(nm_names, so_nm, sn_nm)):
        L.append(f"| {n} | {dec(so)} | {dec(sn)} |")
    pass_old = int(np.sum(np.r_[so_bl.max(1), so_nm.max(1)] >= DEFAULT_THRESHOLD))
    pass_new = int(np.sum(np.r_[sn_bl.max(1), sn_nm.max(1)] >= DEFAULT_THRESHOLD))
    L += ["", f"Classified (wrongly) as a map: old {pass_old} of {len(bl_names) + len(nm_names)}, "
              f"new {pass_new} of {len(bl_names) + len(nm_names)}.", "",
          "## 2. The 10,000 test tiles (unseen places)", "",
          "| Test tiles | Model | Correct | No classification | Wrong class |", "|---|---|---|---|---|"]
    for name, sel in (("all", np.ones(len(yte), bool)), (f"with content (>= {a.min_edges:.0%} edges)", full),
                      (f"empty (< {a.min_edges:.0%} edges)", ~full)):
        for mn, m in (("old", old), ("new", new)):
            L.append(f"| {name} ({sel.sum():,}) | {mn} | {fmt(summary(m, Xte[sel], yte[sel], Ste[sel]))} |")
    L += ["", "| Test tiles by folder class | Model | Correct | No classification | Wrong class |",
          "|---|---|---|---|---|"]
    for c in CLASSES:
        for name, sel in ((f"{c}, with content", full & (yte == c)), (f"{c}, empty", ~full & (yte == c))):
            for mn, m in (("old", old), ("new", new)):
                L.append(f"| {name} ({sel.sum():,}) | {mn} | {fmt(summary(m, Xte[sel], yte[sel], Ste[sel]))} |")
    L += ["", "## 3. Google Maps phone screenshots", "",
          "| Model | Correct | No classification | Wrong class |", "|---|---|---|---|"]
    for mn, m in (("old", old), ("new", new)):
        L.append(f"| {mn} ({len(ysc)}) | {fmt(summary(m, Xsc, ysc, Ssc))} |")
    L += ["", f"New model: `{NEW_MODEL.relative_to(ROOT)}` (training list next to it). "
              f"(The UI uses `{DEFAULT_MODEL.relative_to(ROOT)}`, made by scripts/train_classifier.py.)", "",
          f"Run time {time.time() - t0:.0f} s."]
    R.OUT.mkdir(parents=True, exist_ok=True)
    (R.OUT / "raster_only_report.md").write_text("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    main()
