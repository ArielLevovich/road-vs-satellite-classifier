"""Raster classifier: drawn (GT road + terrain) vs satellite, with a threshold.

Every image gets one independent score per class, 0..1. The scores do NOT have
to add up to 1, so an image that looks like neither class (a photo of a person)
can score low on both:

    score[c] = p[c] * familiarity[c]

  p[c]            logistic regression on [CNN embedding, hand features]:
                  "is it class c rather than the other class".
  familiarity[c]  how much the image looks like the training images of class c,
                  the product of two parts, each 1 inside the range seen on
                  real tiles and decaying to 0 outside it:
                  * CNN part: mean cosine distance to the k nearest class-c
                    training images vs the same distance for held-out tiles.
                  * image-statistics part (models trained with stats): the
                    share of edge pixels (too little detail = not a map) and of
                    pure-white pixels (a white page is not a map), vs the
                    range of the class-c tiles.

Decision: the class with the highest score if that score >= threshold,
otherwise None ("no classification"). There is no "empty" class.

Training uses RASTER tiles only. Non-map photos (data/non_map) are never
trained on; they are only used to test that they stay below the threshold.

Road and terrain are one class because the GT terrain tiles are pixel-identical
to the road tiles (all 4,063 terrain tiles, mean abs diff 0.67 = JPEG noise).
"""
from __future__ import annotations

from pathlib import Path

import numpy as np

CLASSES = ("drawn", "satellite")
NONMAP = "nonmap"                  # training label for "not a map" examples (never an output)
FOLDER_TO_CLASS = {"road": "drawn", "terrain": "drawn", "satellite": "satellite"}
DEFAULT_THRESHOLD = 0.7
ROOT = Path(__file__).resolve().parents[1]
DEFAULT_MODEL = ROOT / "models" / "raster_classifier.joblib"
NON_MAP_DIR = ROOT / "data" / "non_map"
N_CNN = 1280                       # first 1280 values of a vector = CNN embedding
KNN = 5
STAT_NAMES = ("edges", "white")


def image_stats(img_bgr: np.ndarray) -> np.ndarray:
    """[share of edge pixels, share of pure-white pixels] of a BGR image."""
    import cv2
    img = img_bgr if img_bgr.ndim == 3 else cv2.cvtColor(img_bgr, cv2.COLOR_GRAY2BGR)
    g = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    return np.array([(cv2.Canny(g, 50, 150) > 0).mean(), (img.min(axis=2) >= 252).mean()])


def _unit(a: np.ndarray) -> np.ndarray:
    a = np.atleast_2d(a[..., :N_CNN]).astype(np.float32)
    return a / np.maximum(np.linalg.norm(a, axis=1, keepdims=True), 1e-9)


def _knn_dist(q: np.ndarray, ref: np.ndarray, k: int, skip_self: bool = False) -> np.ndarray:
    """Mean cosine distance from each row of q to its k nearest rows of ref."""
    out = np.empty(len(q), np.float32)
    for i in range(0, len(q), 2048):
        d = 1.0 - q[i:i + 2048] @ ref.T
        kk = min(k + skip_self, d.shape[1])
        part = np.partition(d, kk - 1, axis=1)[:, :kk]
        part.sort(axis=1)
        out[i:i + 2048] = part[:, int(skip_self):].mean(axis=1)
    return out


class RasterClassifier:
    def __init__(self, C: float = 0.5, k: int = KNN):
        self.C, self.k = C, k
        self.models: dict = {}
        self.ref: dict = {}          # class -> unit CNN embeddings of its training images
        self.tau: dict = {}          # class -> 99th pct distance of held-out (or leave-one-out) tiles
        self.scale: dict = {}        # class -> decay length beyond tau
        self.stat_rng: dict = {}     # class -> image-statistics range (empty = not used)
        self.meta: dict = {}
        self._emb = None

    # ------------------------------------------------------------ training
    def fit(self, X: np.ndarray, y: np.ndarray, sample_weight=None,
            X_cal: np.ndarray | None = None, y_cal: np.ndarray | None = None,
            S: np.ndarray | None = None, S_cal: np.ndarray | None = None) -> "RasterClassifier":
        """y holds CLASSES, or NONMAP for "not a map" examples: those are only
        negatives of every class model, never familiarity references.

        X_cal / y_cal (optional): held-out RASTER tiles, not trained on, used only to
        set the familiarity range (tau, scale) from how far *unseen* tiles of a class
        are from its training tiles. Without them the range comes from leave-one-out
        distances inside the training set (too loose when it holds near-duplicates).
        S / S_cal (optional): image_stats() of the rows of X / X_cal. Their range on
        the class-c tiles becomes the image-statistics part of familiarity:
          edges : 1 down to the 1st percentile of held-out tiles, then decays
          white : 1 up to the highest value of any training / held-out tile, then decays
        """
        from sklearn.linear_model import LogisticRegression
        from sklearn.pipeline import make_pipeline
        from sklearn.preprocessing import StandardScaler
        y = np.asarray(y)
        for c in CLASSES:
            m = make_pipeline(StandardScaler(), LogisticRegression(
                C=self.C, max_iter=3000, class_weight="balanced"))
            kw = {} if sample_weight is None else {"logisticregression__sample_weight": sample_weight}
            m.fit(X, (y == c).astype(int), **kw)
            self.models[c] = m
            ref = _unit(X[y == c])
            self.ref[c] = ref
            if X_cal is not None and np.any(np.asarray(y_cal) == c):
                d = _knn_dist(_unit(X_cal[np.asarray(y_cal) == c]), ref, self.k)
            else:
                d = _knn_dist(ref, ref, self.k, skip_self=True) if len(ref) > 1 else np.zeros(1)
            self.tau[c] = float(np.quantile(d, 0.99))
            self.scale[c] = float(max(np.quantile(d, 0.99) - np.median(d), 0.01))
        if S is not None:
            # "is it a map at all", not "which class": one range for all map tiles
            # (per class, satellite tiles have <10% pure white, but a satellite
            # phone screenshot has ~13% white UI)
            Sh = S_cal if S_cal is not None else S
            yh = np.asarray(y_cal if S_cal is not None else y)
            edge_lo = float(min(np.quantile(Sh[yh == c, 0], 0.01) for c in CLASSES))
            white_hi = float(max(S[np.isin(y, CLASSES), 1].max(), Sh[np.isin(yh, CLASSES), 1].max()))
            for c in CLASSES:
                self.stat_rng[c] = {"edge_lo": edge_lo, "edge_scale": max(edge_lo / 4, 1e-3),
                                    "white_hi": white_hi, "white_scale": 0.1}
        return self

    # ------------------------------------------------------------ scoring
    def parts(self, X: np.ndarray, S: np.ndarray | None = None) -> dict:
        """Per class: p, familiarity, score (arrays over the rows of X).
        S = image_stats() per row; needed by models trained with stats."""
        X = np.atleast_2d(X)
        u = _unit(X)
        if self.stat_rng and S is None:
            raise ValueError("this model also needs image_stats() (S) for every row")
        out = {}
        for c in CLASSES:
            p = self.models[c].predict_proba(X)[:, 1]
            d = _knn_dist(u, self.ref[c], self.k)
            fam_cnn = np.exp(-np.maximum(d - self.tau[c], 0) / self.scale[c])
            fam_stats = np.ones(len(X))
            if self.stat_rng:
                r, S2 = self.stat_rng[c], np.atleast_2d(S)
                fam_stats = (np.exp(-np.maximum(r["edge_lo"] - S2[:, 0], 0) / r["edge_scale"])
                             * np.exp(-np.maximum(S2[:, 1] - r["white_hi"], 0) / r["white_scale"]))
            fam = fam_cnn * fam_stats
            out[c] = {"p": p, "familiarity": fam, "score": p * fam, "dist": d,
                      "fam_cnn": fam_cnn, "fam_stats": fam_stats}
        return out

    def scores(self, X: np.ndarray, S: np.ndarray | None = None) -> np.ndarray:
        """(n, len(CLASSES)) independent scores."""
        pr = self.parts(X, S)
        return np.stack([pr[c]["score"] for c in CLASSES], axis=1)

    @staticmethod
    def decide(scores: np.ndarray, threshold: float = DEFAULT_THRESHOLD) -> np.ndarray:
        """Class name per row, or "none" when no score reaches the threshold."""
        scores = np.atleast_2d(scores)
        best = scores.argmax(axis=1)
        lab = np.array(CLASSES, dtype=object)[best]
        lab[scores.max(axis=1) < threshold] = "none"
        return lab

    # ------------------------------------------------------------ images
    @property
    def embedder(self):
        if self._emb is None:
            from .maptype import Embedder
            self._emb = Embedder()
        return self._emb

    def classify_image(self, img_bgr: np.ndarray, valid: np.ndarray | None = None,
                       threshold: float = DEFAULT_THRESHOLD) -> dict:
        from .maptype import full_vector
        x = full_vector(self.embedder, img_bgr, valid)
        st = image_stats(img_bgr)
        pr = self.parts(x, st[None])
        scores = {c: float(pr[c]["score"][0]) for c in CLASSES}
        best = max(scores, key=scores.get)
        return {"label": best if scores[best] >= threshold else None,
                "threshold": threshold, "scores": scores,
                "p": {c: float(pr[c]["p"][0]) for c in CLASSES},
                "familiarity": {c: float(pr[c]["familiarity"][0]) for c in CLASSES},
                "familiarity_cnn": {c: float(pr[c]["fam_cnn"][0]) for c in CLASSES},
                "familiarity_stats": {c: float(pr[c]["fam_stats"][0]) for c in CLASSES},
                "image_stats": dict(zip(STAT_NAMES, map(float, st)))}

    # ------------------------------------------------------------ io
    def save(self, path: str | Path = DEFAULT_MODEL):
        import joblib
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        joblib.dump({k: getattr(self, k) for k in
                     ("C", "k", "models", "ref", "tau", "scale", "stat_rng", "meta")}, path)

    @classmethod
    def load(cls, path: str | Path = DEFAULT_MODEL) -> "RasterClassifier":
        import joblib
        d = joblib.load(path)
        m = cls(d["C"], d["k"])
        for k, v in d.items():
            setattr(m, k, v)
        return m


def non_map_files(folder: Path = NON_MAP_DIR) -> list[Path]:
    exts = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}
    return sorted(p for p in Path(folder).glob("**/*") if p.suffix.lower() in exts)
