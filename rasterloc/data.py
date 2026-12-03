"""Loading rasters from a zip or a folder.

Two kinds of input:
  * query rasters: arbitrary images to locate (the zip we have now)
  * GT dataset:    ~100 images per class, classes road / terrain / satellite / hybrid,
                   with known location

Images are read straight from the zip (no extraction to disk). The zip is
treated as untrusted: size limits per member, no path handling, and only
image decoding by Pillow.

Every image comes out as a RasterItem with a BGR uint8 image (OpenCV
convention). Transparent pixels are composited on white, and the alpha
mask is kept, because transparent areas carry no information and should be
excluded from matching (doc: gap type 5).
"""
from __future__ import annotations

import io
import re
import zipfile
from dataclasses import dataclass, field
from pathlib import Path, PurePosixPath
from typing import Iterator

import numpy as np
from PIL import Image

IMAGE_EXT = {".png", ".jpg", ".jpeg", ".webp", ".tif", ".tiff", ".bmp", ".gif"}
SIDECAR_EXT = {".pgw", ".jgw", ".tfw", ".wld", ".aux.xml", ".prj", ".json", ".csv", ".txt"}
MAX_MEMBER_BYTES = 64 * 1024 * 1024
MAX_PIXELS = 60_000_000
Image.MAX_IMAGE_PIXELS = MAX_PIXELS

CLASSES = ("road", "terrain", "satellite", "hybrid")
_CLASS_ALIASES = {
    "road": "road", "roadmap": "road", "map": "road", "streets": "road",
    "terrain": "terrain", "topo": "terrain",
    "satellite": "satellite", "satelite": "satellite", "sat": "satellite",
    "imagery": "satellite", "aerial": "satellite",
    "hybrid": "hybrid",
}
# z/x/y.png, z_x_y.png, z-x-y.png (also with a prefix such as "tile_15_19563_13286.png")
_TILE_RE = re.compile(r"(?:^|[/_\-])(\d{1,2})[/_\-](\d{1,7})[/_\-](\d{1,7})\.[A-Za-z]+$")


@dataclass
class RasterItem:
    name: str                       # path inside the zip / folder
    image: np.ndarray               # H x W x 3, BGR, uint8
    alpha: np.ndarray | None        # H x W bool, True = opaque; None if fully opaque
    fmt: str                        # PNG / JPEG / ...
    mode: str                       # original Pillow mode (P, RGB, RGBA, L, ...)
    label: str | None = None        # GT class from the folder name, if any
    tile: tuple[int, int, int] | None = None   # (z, x, y) parsed from the name, if any
    meta: dict = field(default_factory=dict)

    @property
    def shape(self):
        return self.image.shape

    @property
    def valid(self) -> np.ndarray:
        """Pixels that may be used in matching."""
        return np.ones(self.image.shape[:2], bool) if self.alpha is None else self.alpha


def decode_image(data: bytes) -> tuple[np.ndarray, np.ndarray | None, str, str]:
    """bytes -> (BGR image, alpha mask or None, format, original mode)."""
    with Image.open(io.BytesIO(data)) as im:
        fmt, mode = im.format or "?", im.mode
        if getattr(im, "n_frames", 1) > 1:
            im.seek(0)  # first frame only (animated GIF / multipage TIFF)
        has_alpha = mode in ("RGBA", "LA", "PA") or "transparency" in im.info
        if has_alpha:
            rgba = np.asarray(im.convert("RGBA"))
            a = rgba[..., 3].astype(np.float32) / 255.0
            rgb = rgba[..., :3].astype(np.float32) * a[..., None] + 255.0 * (1 - a[..., None])
            rgb = np.rint(rgb).astype(np.uint8)
            alpha = rgba[..., 3] > 127
            if alpha.all():
                alpha = None
        else:
            rgb = np.asarray(im.convert("RGB"))
            alpha = None
    return np.ascontiguousarray(rgb[..., ::-1]), alpha, fmt, mode


def parse_tile(name: str) -> tuple[int, int, int] | None:
    m = _TILE_RE.search(name)
    if not m:
        return None
    z, x, y = map(int, m.groups())
    if z > 23 or x >= 2 ** z or y >= 2 ** z:
        return None
    return z, x, y


def parse_label(name: str) -> str | None:
    """GT class from any folder component (or the filename prefix)."""
    parts = PurePosixPath(name).parts
    for part in parts[:-1]:
        lab = _CLASS_ALIASES.get(part.lower())
        if lab:
            return lab
    stem = PurePosixPath(name).stem.lower()
    for alias, lab in _CLASS_ALIASES.items():
        if re.match(rf"{alias}(?:[_\-\d]|$)", stem):
            return lab
    return None


def _skip(name: str) -> bool:
    p = PurePosixPath(name)
    return (name.endswith("/") or "__MACOSX" in p.parts
            or p.name.startswith(".") or p.name.lower() == "thumbs.db")


def _is_image(name: str) -> bool:
    return PurePosixPath(name).suffix.lower() in IMAGE_EXT


def _make_item(name: str, data: bytes) -> RasterItem:
    img, alpha, fmt, mode = decode_image(data)
    return RasterItem(name=name, image=img, alpha=alpha, fmt=fmt, mode=mode,
                      label=parse_label(name), tile=parse_tile(name),
                      meta={"bytes": len(data)})


def list_zip(path: str | Path) -> dict:
    """Summary of the zip contents without decoding: images, sidecars, others."""
    out = {"images": [], "sidecars": [], "other": []}
    with zipfile.ZipFile(path) as zf:
        for info in zf.infolist():
            if _skip(info.filename):
                continue
            n = info.filename.lower()
            if _is_image(n):
                out["images"].append(info.filename)
            elif any(n.endswith(e) for e in SIDECAR_EXT):
                out["sidecars"].append(info.filename)
            else:
                out["other"].append(info.filename)
    return out


def iter_zip(path: str | Path, errors: list | None = None) -> Iterator[RasterItem]:
    """Yield every decodable image in the zip. Failures go to `errors` as (name, msg)."""
    with zipfile.ZipFile(path) as zf:
        for info in sorted(zf.infolist(), key=lambda i: i.filename):
            name = info.filename
            if _skip(name) or not _is_image(name):
                continue
            if info.file_size > MAX_MEMBER_BYTES:
                if errors is not None:
                    errors.append((name, f"too large ({info.file_size} bytes)"))
                continue
            try:
                with zf.open(info) as f:
                    data = f.read(MAX_MEMBER_BYTES + 1)
                yield _make_item(name, data)
            except Exception as e:  # corrupt / unsupported / decompression bomb
                if errors is not None:
                    errors.append((name, f"{type(e).__name__}: {e}"))


def iter_dir(path: str | Path, errors: list | None = None) -> Iterator[RasterItem]:
    root = Path(path)
    for p in sorted(root.rglob("*")):
        if not p.is_file() or not _is_image(p.name):
            continue
        name = p.relative_to(root).as_posix()
        if _skip(name):
            continue
        try:
            yield _make_item(name, p.read_bytes())
        except Exception as e:
            if errors is not None:
                errors.append((name, f"{type(e).__name__}: {e}"))


def iter_rasters(path: str | Path, errors: list | None = None) -> Iterator[RasterItem]:
    """A zip or a folder, whichever `path` is."""
    p = Path(path)
    if p.is_dir():
        return iter_dir(p, errors)
    if zipfile.is_zipfile(p):
        return iter_zip(p, errors)
    raise ValueError(f"{path} is neither a folder nor a zip file")


def load_gt(path: str | Path, errors: list | None = None) -> dict[str, list[RasterItem]]:
    """GT dataset grouped by class. Images whose class can't be read go under None."""
    groups: dict = {c: [] for c in CLASSES}
    groups[None] = []
    for it in iter_rasters(path, errors):
        groups.setdefault(it.label, []).append(it)
    return groups
