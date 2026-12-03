"""Step 1 - prepare the data for the drawn-vs-satellite classifier.

Classes: drawn (RASTER/road + RASTER/terrain, identical pixels) vs satellite.

Split (by place, so a test tile is never next to a training tile):
  RASTER tiles are grouped by their z14 ancestor (~2.4 km square). Half of the
  groups are TEST places, the other half are TRAINING places.
  * test : 5,000 drawn + 5,000 satellite tiles from the test places
  * pool : 1,500 drawn + 1,500 satellite tiles from the training places

Every image becomes a vector: EfficientNet-B0 (1,280) + 11 simple measurements.

Stages:
  embed       pick the split, compute its vectors          -> data/cache/tiles
  full-embed  vectors for every road/terrain/satellite tile -> data/cache/tiles/full
              (one process, batch size from free RAM, stops before the RAM limit)
  full-eval   score every tile with the UI model            -> reports/full_report.md

    PYTHONPATH=.pydeps python scripts/prepare_data.py --stage embed
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import sys
import time
from multiprocessing import get_context
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from rasterloc.maptype_data import load_image, tile_group  # noqa: E402
from rasterloc.raster_classifier import (CLASSES, FOLDER_TO_CLASS,  # noqa: E402
                                         RasterClassifier, non_map_files)

INDEX = ROOT / "data" / "gt_index.csv"
OLD_CACHE = ROOT / "data" / "cache" / "maptype" / "vectors.npz"
CACHE = ROOT / "data" / "cache" / "tiles" / "vectors.npz"
SPLIT = ROOT / "data" / "cache" / "tiles" / "split.csv"
OUT = ROOT / "reports"
N_TEST, N_POOL = 5000, 1500


# ------------------------------------------------------------------ split

def make_split(seed: int = 0) -> list[dict]:
    rng = np.random.default_rng(seed)
    rows = []
    with open(INDEX) as fh:
        for r in csv.DictReader(fh):
            if r["cls"] in FOLDER_TO_CLASS:
                z, x, y = int(r["z"]), int(r["x"]), int(r["y"])
                rows.append({"path": r["path"], "folder": r["cls"], "cls": FOLDER_TO_CLASS[r["cls"]],
                             "z": z, "group": tile_group(z, x, y), "key": (z, x, y)})
    groups = sorted({r["group"] for r in rows})
    rng.shuffle(groups)
    test_groups = set(groups[: len(groups) // 2])

    # drawn: road and terrain share every terrain location; keep one copy per place
    drawn = {}
    for r in rng.permutation(np.array([r for r in rows if r["cls"] == "drawn"], dtype=object)):
        drawn.setdefault(r["key"], r)
    drawn = list(drawn.values())
    sat = [r for r in rows if r["cls"] == "satellite"]

    def pick(cands_d, cands_s, n):
        d = [cands_d[i] for i in rng.choice(len(cands_d), min(n, len(cands_d)), replace=False)]
        by_z = {}
        for r in cands_s:
            by_z.setdefault(r["z"], []).append(r)
        s = []
        for z in sorted({r["z"] for r in d}):
            want = sum(r["z"] == z for r in d)
            avail = by_z.get(z, [])
            s += [avail[i] for i in rng.choice(len(avail), min(want, len(avail)), replace=False)]
        if len(s) < len(d):          # fill from any zoom
            used = {r["path"] for r in s}
            rest = [r for r in cands_s if r["path"] not in used]
            s += [rest[i] for i in rng.choice(len(rest), len(d) - len(s), replace=False)]
        return d + s

    out = []
    for part, in_test, n in (("test", True, N_TEST), ("pool", False, N_POOL)):
        for r in pick([r for r in drawn if (r["group"] in test_groups) == in_test],
                      [r for r in sat if (r["group"] in test_groups) == in_test], n):
            out.append({k: r[k] for k in ("path", "folder", "cls", "z", "group")} | {"part": part})
    return out, test_groups


# ------------------------------------------------------------------ embed

_EMB = None


def _init_worker(threads: int):
    global _EMB
    from rasterloc.maptype import Embedder
    _EMB = Embedder(threads=threads)


def _vector(path: str) -> np.ndarray:
    from rasterloc.maptype import full_vector
    img, alpha = load_image(path)
    return full_vector(_EMB, img, alpha)


def embed(workers: int = 4, threads: int = 4):
    split, test_groups = make_split()
    SPLIT.parent.mkdir(parents=True, exist_ok=True)
    with open(SPLIT, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(split[0]))
        w.writeheader()
        w.writerows(split)
    (SPLIT.parent / "test_groups.json").write_text(json.dumps(sorted(test_groups)))

    known = {}
    if OLD_CACHE.exists():          # reuse vectors already computed for the old classifier
        d = np.load(OLD_CACHE)
        for p, x, a, dom in zip(d["path"], d["X"], d["aug"], d["domain"]):
            if a == 0 and dom == "tile":
                known[str(p)] = x
    todo = [r["path"] for r in split if r["path"] not in known]
    print(f"split: {len(split)} tiles, {len(split) - len(todo)} reused, {len(todo)} to embed "
          f"({workers} workers x {threads} threads)", flush=True)
    t0 = time.time()
    new = {}
    with get_context("spawn").Pool(workers, _init_worker, (threads,)) as pool:
        for i, (p, x) in enumerate(zip(todo, pool.imap(_vector, todo, chunksize=16))):
            new[p] = x
            if i % 1000 == 0:
                el = time.time() - t0
                print(f"  {i}/{len(todo)}  {el:.0f}s  eta {el / (i + 1) * (len(todo) - i - 1):.0f}s",
                      flush=True)
    known.update(new)
    X = np.stack([known[r["path"]] for r in split])
    np.savez_compressed(CACHE, X=X, path=np.array([r["path"] for r in split]))
    print(f"saved {CACHE} ({len(X)} vectors, {time.time() - t0:.0f}s)", flush=True)


# ------------------------------------------------------------------ data access

def load_split():
    with open(SPLIT) as fh:
        split = list(csv.DictReader(fh))
    d = np.load(CACHE)
    assert list(d["path"]) == [r["path"] for r in split]
    cls = np.array([r["cls"] for r in split])
    part = np.array([r["part"] for r in split])
    z = np.array([int(r["z"]) for r in split])
    folder = np.array([r["folder"] for r in split])
    return d["X"], cls, part, z, folder


def screenshots():
    d = np.load(OLD_CACHE)
    s = (d["domain"] == "screen") & (d["aug"] == 0)
    return d["X"][s], np.array([FOLDER_TO_CLASS[v] for v in d["y"][s]])


_NONMAP = None


def non_map_vectors():
    """Non-map photos: data/non_map + the 2 photos shipped with scikit-learn."""
    global _NONMAP
    if _NONMAP is None:
        from sklearn.datasets import load_sample_images
        from rasterloc.maptype import Embedder, full_vector
        emb = Embedder(threads=8)
        names, vecs = [], []
        ds = load_sample_images()
        for name, rgb in zip(ds.filenames, ds.images):
            names.append("sklearn:" + Path(name).name)
            vecs.append(full_vector(emb, np.ascontiguousarray(rgb[..., ::-1]), None))
        for p in non_map_files():
            img, alpha = load_image(p)
            names.append(p.name)
            vecs.append(full_vector(emb, img, alpha))
        _NONMAP = (names, np.stack(vecs))
    return _NONMAP


# ------------------------------------------------------------------ metrics

def metrics(y, scores, threshold: float | None) -> dict:
    """threshold None = always pick the best class (no 'none')."""
    pred = (np.array(CLASSES, dtype=object)[scores.argmax(1)] if threshold is None
            else RasterClassifier.decide(scores, threshold))
    out = {"accuracy": float(np.mean(pred == y)), "no_class": float(np.mean(pred == "none"))}
    for c in CLASSES:
        tp = np.sum((pred == c) & (y == c))
        out[f"precision_{c}"] = float(tp / max(np.sum(pred == c), 1))
        out[f"recall_{c}"] = float(tp / max(np.sum(y == c), 1))
    return out


# ------------------------------------------------------------------ full RASTER

FULL_DIR = ROOT / "data" / "cache" / "tiles" / "full"


def _tile_inputs(path: str):
    """CNN views + hand features of one tile (same as maptype.full_vector)."""
    from rasterloc.maptype import features, prepare, views
    img, alpha = load_image(path)
    return [prepare(v) for v in views(img, 5)], features(prepare(img), alpha)


def full_embed(threads: int, reserve_mb: float = 1000, save_every: int = 1000,
               max_batch: int = 256, limit_tiles: int = 0):
    """Vectors for every road / terrain / satellite tile in RASTER.

    One process (the old 8-process version needed ~5 GB and the container
    limit is 4 GB; going over it kills the whole container). The number of
    tiles per CNN batch is chosen from the RAM that is actually free, measured
    on this container. Before every batch the container RAM is checked: if it
    is close to the limit the batch shrinks, and if it is still too high the
    job saves what it has and stops cleanly. Saved every `save_every` tiles,
    so a restart continues where it stopped.
    """
    from concurrent.futures import ThreadPoolExecutor
    from rasterloc import mem
    from rasterloc.maptype import Embedder

    os.nice(10)                                      # the UI comes first
    with open(INDEX) as fh:
        paths = [r["path"] for r in csv.DictReader(fh) if r["cls"] in FOLDER_TO_CLASS]
    FULL_DIR.mkdir(parents=True, exist_ok=True)
    known = set()
    d = np.load(CACHE)
    known.update(map(str, d["path"]))
    if OLD_CACHE.exists():
        d = np.load(OLD_CACHE)
        known.update(str(p) for p, a, dom in zip(d["path"], d["aug"], d["domain"])
                     if a == 0 and dom == "tile")
    for f in sorted(FULL_DIR.glob("chunk_*.npz")):
        known.update(map(str, np.load(f)["path"]))
    del d
    todo = [p for p in paths if p not in known]
    print(f"RASTER road/terrain/satellite: {len(paths)} tiles, {len(paths) - len(todo)} done, "
          f"{len(todo)} left" + (f", this run: {limit_tiles}" if limit_tiles else ""), flush=True)
    if limit_tiles:
        todo = todo[:limit_tiles]
    if not todo:
        print("embedding done", flush=True)
        return

    emb = Embedder(threads=threads)
    io = ThreadPoolExecutor(4)

    def run_batch(batch_paths):
        items = list(io.map(_tile_inputs, batch_paths))
        flat = [v for vs, _ in items for v in vs]
        F = emb(flat)
        out, i = [], 0
        for vs, hand in items:
            out.append(np.concatenate([F[i:i + len(vs)].mean(0), hand]))
            i += len(vs)
        return out

    # --- measure RAM per tile on this machine, then size the batch from it
    lim = mem.limit_mb()
    run_batch(todo[:8])
    r8 = mem.peak_rss_mb()
    run_batch(todo[:64])
    r64 = mem.peak_rss_mb()
    per_tile = max((r64 - r8) / 56, 2.0)
    free = mem.free_mb(reserve_mb)
    batch = int(np.clip(0.5 * free / per_tile, 8, max_batch))
    print(f"RAM: limit {lim:.0f} MB, container uses {mem.used_mb():.0f} MB, reserve {reserve_mb:.0f} MB "
          f"for VS Code/UI -> {free:.0f} MB free for this job; ~{per_tile:.1f} MB per tile in a batch "
          f"-> {batch} tiles per batch (half of the free RAM), {threads} CNN threads", flush=True)

    n0 = len(list(FULL_DIR.glob("chunk_*.npz")))
    buf_X, buf_p = [], []

    def flush():
        nonlocal n0
        if buf_p:
            np.savez(FULL_DIR / f"chunk_{n0:03d}.npz", X=np.stack(buf_X), path=np.array(buf_p))
            n0 += 1
            buf_X.clear()
            buf_p.clear()

    t0, done, k = time.time(), 0, 0
    try:
        while k < len(todo):
            room = mem.free_mb(reserve_mb)
            if room < 0.25 * free:                   # someone else is using RAM: smaller batches
                batch = max(8, batch // 2)
                print(f"  RAM low ({mem.used_mb():.0f} MB used) -> batch {batch}", flush=True)
            if room < 0:
                print(f"  STOP: container uses {mem.used_mb():.0f} MB of {lim:.0f} MB; "
                      f"saved, run again later to continue", flush=True)
                break
            part = todo[k:k + batch]
            buf_X.extend(run_batch(part))
            buf_p.extend(part)
            k += len(part)
            done += len(part)
            if len(buf_p) >= save_every:
                flush()
                el = time.time() - t0
                print(f"  {done}/{len(todo)}  {el:.0f}s  {done / el:.1f} tiles/s  eta {el / done * (len(todo) - done):.0f}s"
                      f"  RAM {mem.used_mb():.0f}/{lim:.0f} MB  (this job peak {mem.peak_rss_mb():.0f} MB)",
                      flush=True)
    finally:
        flush()
        io.shutdown()
    if k >= len(todo):
        print("embedding done", flush=True)


def full_eval():
    """Score every road / terrain / satellite RASTER tile with the UI model."""
    from rasterloc.raster_classifier import DEFAULT_MODEL
    with open(INDEX) as fh:
        rows = [r for r in csv.DictReader(fh) if r["cls"] in FOLDER_TO_CLASS]
    vec = {}
    d = np.load(CACHE)
    vec.update(zip(map(str, d["path"]), d["X"]))
    d = np.load(OLD_CACHE)
    for p, x, a, dom in zip(d["path"], d["X"], d["aug"], d["domain"]):
        if a == 0 and dom == "tile":
            vec[str(p)] = x
    for f in sorted(FULL_DIR.glob("chunk_*.npz")):
        d = np.load(f)
        vec.update(zip(map(str, d["path"]), d["X"]))
    rows = [r for r in rows if r["path"] in vec]
    with open(SPLIT) as fh:
        pool_paths = {r["path"] for r in csv.DictReader(fh) if r["part"] == "pool"}
    m = RasterClassifier.load(DEFAULT_MODEL)
    X = np.stack([vec[r["path"]] for r in rows])
    S = m.scores(X)
    y = np.array([FOLDER_TO_CLASS[r["cls"]] for r in rows])
    folder = np.array([r["cls"] for r in rows])
    z = np.array([int(r["z"]) for r in rows])
    trained = np.array([r["path"] in pool_paths for r in rows])
    names, nmX = non_map_vectors()
    nm_max = m.scores(nmX).max(1)

    OUT.mkdir(parents=True, exist_ok=True)
    with open(OUT / "full_scores.csv", "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["path", "folder", "class", "z", "in_training"] + [f"score_{c}" for c in CLASSES])
        for r, s, t in zip(rows, S, trained):
            w.writerow([r["path"], r["cls"], FOLDER_TO_CLASS[r["cls"]], r["z"], int(t)]
                       + [f"{v:.4f}" for v in s])

    un = ~trained
    L = ["# Whole RASTER directory (road, terrain, satellite) scored by the UI model", "",
         f"Model: {m.meta}", "",
         f"Tiles scored: {len(rows):,} ({int(trained.sum()):,} were in training, "
         f"{int(un.sum()):,} never seen). Numbers below are on the {int(un.sum()):,} never-seen tiles.", "",
         "| Folder | Tiles | Classified as drawn | Classified as satellite |", "|---|---|---|---|"]
    best = np.array(CLASSES, dtype=object)[S.argmax(1)]
    for f in ("road", "terrain", "satellite"):
        sel = un & (folder == f)
        L.append(f"| {f} | {sel.sum():,} | {np.sum(best[sel] == 'drawn'):,} | "
                 f"{np.sum(best[sel] == 'satellite'):,} |")
    L += ["", "## Threshold sweep (never-seen tiles)", "",
          "| Threshold | No classification | Wrong class | Precision drawn | Recall drawn | "
          "Precision satellite | Recall satellite | Non-map photos passing |",
          "|---|---|---|---|---|---|---|---|"]
    sweep = {}
    for t in (0.5, 0.6, 0.7, 0.75, 0.8, 0.85, 0.9, 0.95):
        mt = metrics(y[un], S[un], t)
        pred = RasterClassifier.decide(S[un], t)
        wrong = int(np.sum((pred != "none") & (pred != y[un])))
        sweep[t] = mt | {"wrong": wrong, "nonmap_pass": int(np.sum(nm_max >= t))}
        L.append(f"| {t} | {mt['no_class']:.4%} ({int(round(mt['no_class'] * un.sum())):,}) | {wrong:,} | "
                 f"{mt['precision_drawn']:.5f} | {mt['recall_drawn']:.5f} | {mt['precision_satellite']:.5f} | "
                 f"{mt['recall_satellite']:.5f} | {sweep[t]['nonmap_pass']} of {len(names)} |")
    L += ["", "## Accuracy by zoom (never-seen tiles, best class)", "",
          "| Zoom | Tiles | Accuracy | Wrong |", "|---|---|---|---|"]
    for zz in sorted(set(z[un])):
        sel = un & (z == zz)
        L.append(f"| z{zz} | {sel.sum():,} | {np.mean(best[sel] == y[sel]):.5f} | {np.sum(best[sel] != y[sel]):,} |")
    wrong_idx = np.where(un & (best != y))[0]
    low_idx = np.where(un & (S.max(1) < 0.9))[0]
    L += ["", f"## Errors: {len(wrong_idx)} tiles with the wrong best class", ""]
    for i in wrong_idx[:40]:
        L.append(f"* {Path(rows[i]['path']).name} ({folder[i]}, z{z[i]}): drawn {S[i, 0]:.3f}, satellite {S[i, 1]:.3f}")
    L += ["", f"Tiles with best score < 0.9: {len(low_idx):,} (full list in full_scores.csv)",
          "", "Non-map photos: " + ", ".join(f"{n} max score {v:.3f}" for n, v in zip(names, nm_max))]
    (OUT / "full_report.md").write_text("\n".join(L) + "\n")
    (OUT / "full_summary.json").write_text(json.dumps({str(k): v for k, v in sweep.items()}, indent=1))
    print("\n".join(L))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", choices=["embed", "full-embed", "full-eval"], default="embed")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--threads", type=int, default=max(1, (os.cpu_count() or 4) // 4))
    ap.add_argument("--reserve-mb", type=float, default=1000,
                    help="full-embed: RAM kept free for VS Code / UI")
    ap.add_argument("--limit-tiles", type=int, default=0, help="full-embed: only this many (test)")
    a = ap.parse_args()
    if a.stage == "embed":
        embed(a.workers, a.threads)
    if a.stage == "full-embed":
        full_embed(a.threads, reserve_mb=a.reserve_mb, limit_tiles=a.limit_tiles)
    if a.stage == "full-eval":
        full_eval()


if __name__ == "__main__":
    main()
