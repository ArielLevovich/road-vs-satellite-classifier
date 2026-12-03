"""Map type of a raster: drawn / satellite / hybrid, plus "empty".

The type decides which GT class a query is matched against, so it is the first
step for every query. Label convention (see maptype_data.py):
  drawn      drawn map: the GT "road" and "terrain" folders. The GT terrain
             tiles are pixel-identical to the road tiles (same z/x/y, mean abs
             diff ~0.7 = JPEG noise), so the two cannot be told apart from
             pixels and are one class. "drawn" searches both GT folders.
  satellite  imagery, with or without labels drawn on top
  hybrid     a transparent label layer (no imagery under it)
  empty      nothing to match (uniform sea/field, fully transparent)

Model (`MapTypeClassifier`):
  * EfficientNet-B0 (ImageNet) embedding averaged over several views of the
    image (whole + grid crops), robust to scale, rotation and colour shifts
  * + the 11 interpretable features below (alpha-aware: transparency is a
    decisive cue for hybrid that a CNN on RGB cannot see)
  * -> standardise -> multinomial logistic regression (calibrated probabilities)
  Every input is JPEG re-encoded first (`prepare`), so the model cannot use the
  GT file formats (road/hybrid PNG, terrain/satellite JPEG) as a shortcut.

(Legacy 3-class map-type model; its training script was removed. Without a
saved model `classify` falls back to the hand-set heuristic.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import cv2
import numpy as np

CLASSES = ("drawn", "satellite", "hybrid")
# model class -> GT folders to search
GT_FOLDERS = {"drawn": ["road", "terrain"], "satellite": ["satellite"], "hybrid": ["hybrid"]}
# GT folder -> model class
FOLDER_TO_CLASS = {"road": "drawn", "terrain": "drawn", "satellite": "satellite",
                   "hybrid": "hybrid"}
DEFAULT_MODEL = Path(__file__).resolve().parents[1] / "models" / "maptype.joblib"

FEATURE_NAMES = (
    "n_colors",        # distinct colors after 4-bit quantization, log10
    "top8_share",      # share of pixels covered by the 8 most common colors
    "flat_frac",       # pixels with ~zero gradient (flat fill)
    "soft_frac",       # pixels with small but non-zero gradient (shading, hillshade)
    "edge_density",    # Canny edge pixels
    "texture",         # median gradient magnitude (high for imagery)
    "sat_mean",        # mean HSV saturation
    "green_frac",      # vegetation-like hue
    "overlay_frac",    # flat bright/yellow/orange pixels on a textured image (hybrid roads)
    "lap_energy",      # std of Laplacian, the structure available to match
    "transparent_frac",  # share of transparent pixels (overlay layers)
)
OVERLAY_MIN_TRANSPARENT = 0.2
EMPTY_MAX_OPAQUE = 0.01        # transparent layer with almost nothing drawn
CANDIDATE_MASS = 0.95          # candidates = smallest set of classes with this probability


@dataclass
class MapTypeResult:
    label: str              # one of CLASSES or "empty"
    informative: bool
    scores: dict            # per-class probability (trained) or score (heuristic)
    features: dict
    candidates: list = field(default_factory=list)   # model classes worth searching
    confidence: float = float("nan")


# ------------------------------------------------------------ hand features

def features(img_bgr: np.ndarray, valid: np.ndarray | None = None) -> np.ndarray:
    """Features over the whole (alpha-composited) image. `valid` only feeds
    transparent_frac; restricting the stats to opaque pixels would make an
    overlay layer look like pure edges."""
    img = img_bgr if img_bgr.ndim == 3 else cv2.cvtColor(img_bgr, cv2.COLOR_GRAY2BGR)
    transparent = 0.0 if valid is None else 1.0 - float(valid.mean())
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY).astype(np.float32)
    gx = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3)
    g = np.hypot(gx, gy).ravel()

    q = (img.reshape(-1, 3) >> 4).astype(np.int32)
    codes = q[:, 0] << 8 | q[:, 1] << 4 | q[:, 2]
    counts = np.bincount(codes, minlength=4096)
    n_colors = np.log10(max((counts > 0).sum(), 1))
    top8 = np.sort(counts)[-8:].sum() / max(len(codes), 1)

    flat = g < 4
    soft = (g >= 4) & (g < 40)
    edges = cv2.Canny(gray.astype(np.uint8), 50, 150).ravel() > 0

    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    h, s, v = (hsv[..., i].ravel().astype(np.float32) for i in range(3))
    green = (h > 30) & (h < 90) & (s > 40) & (v > 40)

    # hybrid: flat, bright overlay (white/yellow/orange roads, label halos)
    # sitting on an otherwise textured image
    bright_flat = flat & (v > 200) & ((s < 40) | ((h > 10) & (h < 35) & (s > 80)))
    textured = 1.0 - flat.mean()
    overlay = bright_flat.mean() * textured

    lap = cv2.Laplacian(cv2.GaussianBlur(gray, (0, 0), 1.0), cv2.CV_32F)

    return np.array([n_colors, top8, flat.mean(), soft.mean(), edges.mean(),
                     float(np.median(g)), s.mean() / 255.0, green.mean(),
                     overlay, float(lap.std()), transparent], dtype=np.float64)


def is_informative(f: np.ndarray) -> bool:
    """Enough structure to match? Uniform sea/field tiles fail this."""
    fd = dict(zip(FEATURE_NAMES, f))
    return fd["edge_density"] > 0.005 and fd["lap_energy"] > 1.0


def heuristic_type(f: np.ndarray) -> tuple[str, dict]:
    """Fallback rules when no trained model exists. Imagery = many colors, little
    flat fill. Drawn maps = few colors, lots of flat fill. Transparent layer = hybrid."""
    fd = dict(zip(FEATURE_NAMES, f))
    if fd["transparent_frac"] > OVERLAY_MIN_TRANSPARENT:
        return "hybrid", {"drawn": 0.0, "satellite": 0.0, "hybrid": 1.0}
    imagery = np.clip((fd["n_colors"] - 2.3) / 0.8, 0, 1) * 0.5 + np.clip(
        (0.6 - fd["flat_frac"]) / 0.4, 0, 1) * 0.5
    scores = {"drawn": 1 - imagery, "satellite": imagery, "hybrid": 0.0}
    return max(scores, key=scores.get), scores


# ------------------------------------------------------------ CNN embedding

_JPEG_Q = 90
_SIDE = 224


def prepare(img_bgr: np.ndarray) -> np.ndarray:
    """JPEG re-encode (removes the PNG/JPEG difference between GT classes)."""
    ok, buf = cv2.imencode(".jpg", img_bgr, [cv2.IMWRITE_JPEG_QUALITY, _JPEG_Q])
    return cv2.imdecode(buf, cv2.IMREAD_COLOR)


def views(img_bgr: np.ndarray, max_views: int = 5) -> list[np.ndarray]:
    """Square views of the image, each resized to 224: the central square, plus
    for large images a grid of squares of ~tile size (a map screenshot is
    several tiles; one squashed view would lose the fine detail)."""
    h, w = img_bgr.shape[:2]
    s = min(h, w)
    out = [img_bgr[(h - s) // 2:(h - s) // 2 + s, (w - s) // 2:(w - s) // 2 + s]]
    if s >= 400 and max_views > 1:
        c = max(256, s // 2)
        ys = np.linspace(0, h - c, 2 if h < 2.2 * c else 3).astype(int)
        xs = np.linspace(0, w - c, 2).astype(int)
        grid = [img_bgr[y:y + c, x:x + c] for y in ys for x in xs]
        step = max(1, len(grid) // (max_views - 1))
        out += grid[::step][:max_views - 1]
    return [cv2.resize(v, (_SIDE, _SIDE), interpolation=cv2.INTER_AREA
                       if v.shape[0] > _SIDE else cv2.INTER_CUBIC) for v in out]


CNN_WEIGHTS = DEFAULT_MODEL.parent / "efficientnet_b0.pth"


class Embedder:
    """EfficientNet-B0 global-pooled features (1280-d).

    Weights are read from a local file (models/efficientnet_b0.pth, the
    torchvision ImageNet weights), never downloaded, so this runs offline.
    """

    def __init__(self, threads: int = 2, weights: str | Path = CNN_WEIGHTS):
        import torch
        import torchvision
        weights = Path(weights)
        if not weights.exists():
            raise FileNotFoundError(
                f"CNN weights not found at {weights}. Copy efficientnet_b0.pth "
                "(torchvision efficientnet_b0_rwightman-7f5810bc.pth) there.")
        torch.set_num_threads(threads)
        m = torchvision.models.efficientnet_b0(weights=None)
        m.load_state_dict(torch.load(weights, map_location="cpu", weights_only=True))
        m.classifier = torch.nn.Identity()
        self.model = m.eval()
        self.torch = torch
        self.mean = np.array([0.485, 0.456, 0.406], np.float32)
        self.std = np.array([0.229, 0.224, 0.225], np.float32)

    def __call__(self, batch_bgr: list[np.ndarray]) -> np.ndarray:
        x = np.stack([v[..., ::-1].astype(np.float32) / 255.0 for v in batch_bgr])
        x = ((x - self.mean) / self.std).transpose(0, 3, 1, 2)
        with self.torch.inference_mode():
            return self.model(self.torch.from_numpy(np.ascontiguousarray(x))).numpy()

    def image_vector(self, img_bgr: np.ndarray, max_views: int = 5) -> np.ndarray:
        """Mean embedding over the views of one image."""
        return self([prepare(v) for v in views(img_bgr, max_views)]).mean(axis=0)


def full_vector(emb: Embedder, img_bgr: np.ndarray, valid: np.ndarray | None,
                max_views: int = 5) -> np.ndarray:
    """Model input: [CNN embedding, hand features]."""
    return np.concatenate([emb.image_vector(img_bgr, max_views),
                           features(prepare(img_bgr), valid)])


# ------------------------------------------------------------ trained model

class MapTypeClassifier:
    def __init__(self, C: float = 0.5):
        from sklearn.linear_model import LogisticRegression
        from sklearn.pipeline import make_pipeline
        from sklearn.preprocessing import StandardScaler
        self.clf = make_pipeline(StandardScaler(),
                                 LogisticRegression(C=C, max_iter=3000, class_weight="balanced"))
        self._emb: Embedder | None = None

    def fit(self, X: np.ndarray, y: np.ndarray, sample_weight=None) -> "MapTypeClassifier":
        kw = {} if sample_weight is None else {"logisticregression__sample_weight": sample_weight}
        self.clf.fit(X, y, **kw)
        return self

    @property
    def classes_(self):
        return list(self.clf.classes_)

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        return self.clf.predict_proba(X)

    def predict_one(self, x: np.ndarray) -> tuple[str, dict]:
        p = self.predict_proba(x[None])[0]
        scores = {c: float(v) for c, v in zip(self.classes_, p)}
        return max(scores, key=scores.get), scores

    @property
    def embedder(self) -> Embedder:
        if self._emb is None:
            self._emb = Embedder()
        return self._emb

    def save(self, path: str | Path = DEFAULT_MODEL, meta: dict | None = None):
        import joblib
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        joblib.dump({"clf": self.clf, "meta": meta or {}}, path)

    @classmethod
    def load(cls, path: str | Path = DEFAULT_MODEL) -> "MapTypeClassifier":
        import joblib
        d = joblib.load(path)
        m = cls()
        m.clf = d["clf"]
        m.meta = d.get("meta", {})
        return m


_DEFAULT: MapTypeClassifier | None = None


def default_model() -> MapTypeClassifier | None:
    """The saved model, loaded once; None if it was never trained."""
    global _DEFAULT
    if _DEFAULT is None and DEFAULT_MODEL.exists():
        _DEFAULT = MapTypeClassifier.load(DEFAULT_MODEL)
    return _DEFAULT


def candidates_from(scores: dict, mass: float = CANDIDATE_MASS) -> list[str]:
    """Smallest set of classes, most likely first, whose probability reaches `mass`."""
    out, tot = [], 0.0
    for c, p in sorted(scores.items(), key=lambda kv: -kv[1]):
        out.append(c)
        tot += p
        if tot >= mass:
            break
    return out


def classify(img_bgr: np.ndarray, valid: np.ndarray | None = None,
             model: MapTypeClassifier | None | str = "default") -> MapTypeResult:
    """model="default" uses the saved model if there is one; None forces the heuristic."""
    if isinstance(model, str):
        model = default_model()
    f = features(img_bgr, valid)
    fd = dict(zip(FEATURE_NAMES, f.round(4)))
    opaque = 1.0 if valid is None else float(valid.mean())
    if opaque < EMPTY_MAX_OPAQUE:
        return MapTypeResult("empty", False, {}, fd, [], 1.0)
    if model is not None:
        x = full_vector(model.embedder, img_bgr, valid)
        label, scores = model.predict_one(x)
    else:
        label, scores = heuristic_type(f)
    info = is_informative(f) or fd["transparent_frac"] > OVERLAY_MIN_TRANSPARENT
    cands = candidates_from(scores) if model is not None else [label]
    if not info:
        label = "empty"
    return MapTypeResult(label, info, scores, fd, cands, float(max(scores.values()) if scores else 1.0))
