"""Drawn-vs-satellite classifier: scores, threshold decision, save/load."""
import numpy as np

from rasterloc.raster_classifier import CLASSES, RasterClassifier


def _data(n=60, seed=0):
    rng = np.random.default_rng(seed)
    a = rng.normal(0, 1, (n, 1291)); a[:, 0] += 6
    b = rng.normal(0, 1, (n, 1291)); b[:, 1] += 6
    return np.vstack([a, b]), np.array(["drawn"] * n + ["satellite"] * n)


def test_decide_threshold_and_no_classification():
    s = np.array([[0.9, 0.1], [0.2, 0.75], [0.4, 0.45]])
    assert list(RasterClassifier.decide(s, 0.7)) == ["drawn", "satellite", "none"]
    assert list(RasterClassifier.decide(s, 0.3)) == ["drawn", "satellite", "satellite"]


def test_scores_are_independent_and_low_far_from_training():
    X, y = _data()
    m = RasterClassifier().fit(X, y)
    s = m.scores(X)
    assert s.shape == (len(X), len(CLASSES))
    assert (m.decide(s, 0.5) == y).mean() > 0.95
    far = np.zeros((1, 1291)); far[0, 5] = 300.0          # unlike any training image
    assert m.scores(far).max() < 0.5
    assert m.decide(m.scores(far), 0.5)[0] == "none"


def test_save_load_roundtrip(tmp_path):
    X, y = _data()
    m = RasterClassifier().fit(X, y)
    m.save(tmp_path / "m.joblib")
    m2 = RasterClassifier.load(tmp_path / "m.joblib")
    assert np.allclose(m.scores(X[:5]), m2.scores(X[:5]))
