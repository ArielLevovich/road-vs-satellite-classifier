"""Phone screenshots of a map app: masking the app's UI (doc: gap type 5).

A screenshot is a map with UI drawn on top: status bar, search bar, floating
buttons, a bottom sheet, thumbnails. Those pixels must not take part in
matching. The layout is fixed per app/version, so a layout template is the
simplest reliable mask.

Template coordinates are in "reference pixels" of a 720 px wide screen. They
scale with the screenshot width (UI scales with screen density). Each element
is anchored to the top or the bottom edge, so taller/shorter phones still work
as long as the app layout is the same.

GMAPS_ANDROID was measured on 720x1600 Google Maps screenshots (Dec 2026,
Explore tab). Add new templates for other apps (Waze, ...) or layouts.
"""
from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np


@dataclass(frozen=True)
class UIElement:
    name: str
    kind: str          # "rect" or "circle"
    anchor: str        # "top" or "bottom": which edge the y values are measured from
    x0: float
    y0: float
    x1: float = 0      # rect: x1, y1 = opposite corner; circle: x1 = radius
    y1: float = 0
    pad: float = 6     # extra margin (shadows, antialiasing)


GMAPS_ANDROID = (
    UIElement("status_bar", "rect", "top", 0, 0, 720, 56),
    UIElement("search_bar", "rect", "top", 20, 58, 700, 154),
    UIElement("layers_button", "circle", "top", 656, 234, 40),
    UIElement("map_fade_bottom", "rect", "bottom", 0, 1600 - 1258, 720, 0),  # bottom sheet + nav bar
    UIElement("location_button", "rect", "bottom", 596, 1600 - 1012, 692, 1600 - 1106),
    UIElement("directions_button", "rect", "bottom", 596, 1600 - 1132, 692, 1600 - 1228),
    UIElement("left_badge", "circle", "bottom", 14, 1600 - 1102, 28),
    UIElement("streetview_thumb", "rect", "bottom", 22, 1600 - 1126, 198, 1600 - 1232),
    UIElement("watermark", "rect", "bottom", 28, 1600 - 1190, 236, 1600 - 1240),
)
REF_WIDTH = 720
# Google Maps centers the camera on the screen area above the Android nav bar,
# not on the full screen. Measured on 25 matched road screenshots (Dec 2026):
# the true point is 44.5 +- 1.5 px (at 720 px width) above the screen center.
GMAPS_ANDROID_NAV_BAR = 89


def camera_point(shape: tuple[int, int], nav_bar: float = GMAPS_ANDROID_NAV_BAR) -> tuple[float, float]:
    """Screen pixel (x, y) that the map app centers on (the reported location)."""
    h, w = shape[:2]
    return w / 2, (h - nav_bar * w / REF_WIDTH) / 2


def ui_mask(shape: tuple[int, int], template=GMAPS_ANDROID) -> np.ndarray:
    """True where the map is visible; False on UI."""
    h, w = shape[:2]
    s = w / REF_WIDTH
    valid = np.ones((h, w), np.uint8)

    def y(v, anchor):
        return v * s if anchor == "top" else h - v * s

    for e in template:
        p = e.pad * s
        if e.kind == "rect":
            ya, yb = sorted((y(e.y0, e.anchor), y(e.y1, e.anchor)))
            xa, xb = sorted((e.x0 * s, e.x1 * s))
            cv2.rectangle(valid, (int(xa - p), int(ya - p)), (int(xb + p), int(yb + p)), 0, -1)
        else:
            cv2.circle(valid, (int(e.x0 * s), int(y(e.y0, e.anchor))), int(e.x1 * s + p), 0, -1)
    return valid.astype(bool)


def map_region(mask: np.ndarray) -> tuple[slice, slice]:
    """Bounding rows/cols of the largest band of fully visible map rows,
    for methods that need a plain rectangle (e.g. FFT-based correlation)."""
    rows = mask.mean(axis=1) > 0.6
    best, cur, start = (0, 0), 0, 0
    for i, r in enumerate(np.r_[rows, False]):
        if r:
            if cur == 0:
                start = i
            cur += 1
        else:
            if cur > best[1] - best[0]:
                best = (start, i)
            cur = 0
    return slice(*best), slice(0, mask.shape[1])


def overlay_mask(img: np.ndarray, mask: np.ndarray) -> np.ndarray:
    """Visual check: UI areas tinted red."""
    out = img.copy()
    red = np.zeros_like(out)
    red[..., 2] = 255
    out[~mask] = (0.45 * out[~mask] + 0.55 * red[~mask]).astype(np.uint8)
    return out
