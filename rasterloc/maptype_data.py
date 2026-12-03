"""Training / test data for the map-type classifier.

Facts about the GT that shape this module (measured Dec 2026):
  * road and hybrid tiles cover the same 12,338 (z, x, y); terrain covers a
    subset of them. Terrain z18 tiles are pixel-identical to road z18 tiles
    (mean abs diff ~0.7, JPEG noise), so road vs terrain is only separable
    where terrain draws hillshade / contours (low zoom).
  * hybrid tiles are a transparent label layer (palette PNG). About 25% are
    fully transparent and carry nothing: those are "empty", not hybrid.
  * road/hybrid are PNG, terrain/satellite are JPEG. A model must not learn
    the file format, so every image (train and inference) is JPEG re-encoded
    by the classifier itself (see maptype.prepare).

Leakage control: tiles are grouped by their z14 ancestor (~2.4 km). Road,
terrain and hybrid tiles of the same place share a group, so cross-validation
never tests on a place it trained on.

Label convention: the model class (maptype.CLASSES). The GT folders road and
terrain are one class, "drawn" (identical pixels, see above).
  A query of that class is matched against the GT folders in maptype.GT_FOLDERS:
  satellite imagery with labels drawn on top (the Google Maps "satellite"
  screen) is "satellite"; a transparent label layer is "hybrid".
"""
from __future__ import annotations

import csv
import re
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

from .data import decode_image
from .screen import map_region, ui_mask

CLASSES = ("road", "terrain", "satellite", "hybrid")     # GT folders
GROUP_Z = 14
# Google terrain draws relief (hillshade / contours) only up to this zoom; above
# it terrain is pixel-identical to road (see module doc).
RELIEF_MAX_Z = 15
SCREEN_RE = re.compile(r"^(\w+?)_(\d+)_z(\d+)_(-?[\d.]+)_(-?[\d.]+)\.\w+$")


@dataclass
class Sample:
    path: str
    label: str
    z: int
    group: str
    domain: str              # "tile" or "screen"


def effective_label(label: str, z: int | None = None) -> str:
    """Model class of a GT folder label: road and terrain -> "drawn" (the GT
    terrain tiles are the road tiles' pixels, so training them apart would teach
    noise or file-format artefacts). `z` is kept for old callers, unused."""
    from .maptype import FOLDER_TO_CLASS
    return FOLDER_TO_CLASS.get(label, label)


def tile_group(z: int, x: int, y: int) -> str:
    if z <= GROUP_Z:
        return f"z{z}_{x}_{y}"
    s = z - GROUP_Z
    return f"g{x >> s}_{y >> s}"


def load_image(path: str | Path) -> tuple[np.ndarray, np.ndarray | None]:
    """BGR image (transparent pixels composited on white) and alpha (True = opaque)."""
    img, alpha, _, _ = decode_image(Path(path).read_bytes())
    return img, alpha


def sample_tiles(index_csv: str | Path, per_class: int = 2500, seed: int = 0,
                 min_hybrid_opaque: float = 0.01) -> list[Sample]:
    """Zoom-stratified sample of GT tiles. All low-zoom tiles (z <= 15) are kept
    because they are rare and carry the road/terrain difference; the rest is
    filled evenly over z16-18. Fully transparent hybrid tiles are skipped."""
    rng = np.random.default_rng(seed)
    by = {c: {} for c in CLASSES}
    with open(index_csv) as fh:
        for r in csv.DictReader(fh):
            by[r["cls"]].setdefault(int(r["z"]), []).append(r)
    out = []
    for c in CLASSES:
        zs = by[c]
        low = [r for z, rs in zs.items() if z <= 15 for r in rs]
        if len(low) > per_class // 2:
            low = list(rng.choice(low, per_class // 2, replace=False))
        high_z = [z for z in zs if z > 15]
        need = per_class - len(low)
        picked = list(low)
        for i, z in enumerate(sorted(high_z)):
            k = need // len(high_z) + (i < need % len(high_z))
            rs = zs[z]
            # oversample hybrid candidates, transparent ones are dropped below
            k_draw = min(len(rs), int(k * (1.6 if c == "hybrid" else 1)))
            picked += list(rng.choice(rs, k_draw, replace=False))
        kept = []
        for r in picked:
            if c == "hybrid":
                _, a = load_image(r["path"])
                if a is not None and a.mean() < min_hybrid_opaque:
                    continue
            z, x, y = int(r["z"]), int(r["x"]), int(r["y"])
            kept.append(Sample(r["path"], c, z, tile_group(z, x, y), "tile"))
        n_high = [s for s in kept if s.z > 15]
        n_low = [s for s in kept if s.z <= 15]
        out += n_low + n_high[:per_class - len(n_low)]
    return out


def screen_samples(root: str | Path) -> list[Sample]:
    """Google Maps screenshots, label from the folder, zoom from the name.
    Each screenshot is its own group (they are at different places)."""
    out = []
    for d in sorted(Path(root).iterdir()):
        if not d.is_dir() or d.name not in CLASSES:
            continue
        for f in sorted(d.iterdir()):
            m = SCREEN_RE.match(f.name)
            if m:
                out.append(Sample(str(f), d.name, int(m.group(3)), f"s_{f.stem}", "screen"))
    return out


def screen_map_crop(img: np.ndarray) -> np.ndarray:
    """The plain map band of a phone screenshot (no status/search bar, no bottom sheet)."""
    rows, cols = map_region(ui_mask(img.shape))
    return img[rows, cols]


# ---------------------------------------------------------------- augmentation

def _jpeg(img: np.ndarray, q: int) -> np.ndarray:
    ok, buf = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, int(q)])
    return cv2.imdecode(buf, cv2.IMREAD_COLOR)


def augment(img: np.ndarray, alpha: np.ndarray | None, rng: np.random.Generator,
            overlay_pool: list[tuple[np.ndarray, np.ndarray]] | None = None,
            label: str | None = None) -> tuple[np.ndarray, np.ndarray | None]:
    """Make a GT tile look like an arbitrary query: rescale (screens draw ~2 px
    per tile px), rotate / flip, crop, colour and blur changes, re-compression.
    Satellite tiles sometimes get a hybrid label layer drawn on top, as the
    Google Maps satellite screen does. Returns (image, alpha)."""
    if label == "satellite" and overlay_pool and rng.random() < 0.5:
        ov, oa = overlay_pool[rng.integers(len(overlay_pool))]
        if oa.shape == img.shape[:2]:      # tiles only; screenshots already have labels
            img = img.copy()
            img[oa] = ov[oa]
    # transparent layer: sometimes flattened (alpha lost), on white or black
    if alpha is not None and rng.random() < 0.3:
        bg = 255 if rng.random() < 0.6 else 0
        img = img.copy()
        img[~alpha] = bg
        alpha = None

    s = float(np.exp(rng.uniform(np.log(0.6), np.log(2.5))))
    h, w = img.shape[:2]
    nh, nw = max(32, int(h * s)), max(32, int(w * s))
    interp = cv2.INTER_AREA if s < 1 else cv2.INTER_CUBIC
    img = cv2.resize(img, (nw, nh), interpolation=interp)
    if alpha is not None:
        alpha = cv2.resize(alpha.astype(np.uint8), (nw, nh), interpolation=cv2.INTER_NEAREST) > 0

    k = int(rng.integers(4))
    img = np.ascontiguousarray(np.rot90(img, k))
    if alpha is not None:
        alpha = np.ascontiguousarray(np.rot90(alpha, k))
    if rng.random() < 0.5:
        img = img[:, ::-1].copy()
        alpha = None if alpha is None else alpha[:, ::-1].copy()
    if rng.random() < 0.3:
        ang = rng.uniform(-45, 45)
        h, w = img.shape[:2]
        M = cv2.getRotationMatrix2D((w / 2, h / 2), ang, 1.0)
        img = cv2.warpAffine(img, M, (w, h), borderMode=cv2.BORDER_REFLECT)
        if alpha is not None:
            alpha = cv2.warpAffine(alpha.astype(np.uint8), M, (w, h),
                                   flags=cv2.INTER_NEAREST, borderMode=cv2.BORDER_REFLECT) > 0
    # random crop 60-100 %
    h, w = img.shape[:2]
    f = rng.uniform(0.6, 1.0)
    ch, cw = max(32, int(h * f)), max(32, int(w * f))
    y0, x0 = int(rng.integers(h - ch + 1)), int(rng.integers(w - cw + 1))
    img = img[y0:y0 + ch, x0:x0 + cw]
    alpha = None if alpha is None else alpha[y0:y0 + ch, x0:x0 + cw]

    # photometric: brightness / contrast / saturation, mild
    if rng.random() < 0.7:
        hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV).astype(np.float32)
        hsv[..., 1] *= rng.uniform(0.8, 1.2)
        hsv[..., 2] = hsv[..., 2] * rng.uniform(0.85, 1.15) + rng.uniform(-12, 12)
        img = cv2.cvtColor(np.clip(hsv, 0, 255).astype(np.uint8), cv2.COLOR_HSV2BGR)
    if rng.random() < 0.2:
        img = cv2.GaussianBlur(img, (0, 0), rng.uniform(0.5, 1.2))
    if rng.random() < 0.5:
        img = _jpeg(img, int(rng.integers(40, 95)))
    return img, alpha
