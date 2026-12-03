"""Image -> vector helpers used by the classifier: tile areas, views, augmentation, CNN."""
import numpy as np

from rasterloc.maptype import prepare, views
from rasterloc.maptype_data import augment, effective_label, screen_map_crop, tile_group


def test_effective_label():
    assert effective_label("terrain", 18) == "drawn"
    assert effective_label("road") == "drawn"
    assert effective_label("satellite") == "satellite"


def test_tile_group_shares_place():
    # a z18 tile and its z16 ancestor fall in the same z14 area (used for the train / test split)
    assert tile_group(18, 156400, 106300) == tile_group(16, 156400 >> 2, 106300 >> 2)
    assert tile_group(18, 156400, 106300) != tile_group(18, 156400 + 64, 106300)


def test_augment_and_views_shapes():
    rng = np.random.default_rng(0)
    img = rng.integers(0, 255, (256, 256, 3), np.uint8)
    for _ in range(20):
        im, a = augment(img, None, rng, label="road")
        assert im.ndim == 3 and im.dtype == np.uint8 and min(im.shape[:2]) >= 32
    vs = views(np.zeros((965, 720, 3), np.uint8))        # a screenshot -> several 224 views
    assert len(vs) > 1 and all(v.shape == (224, 224, 3) for v in vs)
    assert len(views(img)) == 1                           # a tile -> one view
    assert prepare(img).shape == img.shape


def test_screen_map_crop():
    assert screen_map_crop(np.zeros((1600, 720, 3), np.uint8)).shape[0] > 800


def test_embedder_loads_local_weights_offline(tmp_path):
    import pytest
    from rasterloc.maptype import CNN_WEIGHTS, Embedder
    if not CNN_WEIGHTS.exists():
        pytest.skip("no local CNN weights")
    with pytest.raises(FileNotFoundError):
        Embedder(weights=tmp_path / "missing.pth")
    v = Embedder().image_vector(np.full((300, 300, 3), 128, np.uint8))
    assert v.shape == (1280,) and np.isfinite(v).all()
