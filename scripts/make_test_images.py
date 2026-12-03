"""Generate a TEST-ONLY set of misleading non-map images -> data/misleading/<kind>/.

Never used for training. Used to choose / check the threshold on many kinds
of images that are not maps but could look like one:

  code      IDE / editor screenshots (light and dark themes, real source files)
  console   log / browser-console screenshots (error rows, links, like DevTools)
  document  text pages (white, off-white, cream paper; 1-2 columns; headings)
  table     spreadsheets / tables with grid lines
  chart     matplotlib plots: lines, bars, scatter, pie, CONTOUR (terrain-like), heatmaps
  diagram   boxes-and-arrows diagrams and slides (light and dark)
  webui     web / app pages: nav bars, cards, buttons, forms, mostly-empty pages
  photo     crops / rescales / colour shifts of the scikit-learn photos
  texture   flat colours, gradients, noise, stripes, grids, floor-plan-like line drawings

    python scripts/make_test_images.py [--per-kind 40]
"""
from __future__ import annotations

import argparse
import glob
import shutil
import textwrap
import zlib
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "data" / "misleading"
FONT_DIR = "/usr/share/fonts/dejavu-sans-fonts"
MONO = "/opt/app-root/lib/python3.12/site-packages/matplotlib/mpl-data/fonts/ttf/DejaVuSansMono.ttf"

WORDS = ("the of and to in is for that with on as by this are be from at or an model data map city "
         "report results figure table method we our using road satellite tile error value test "
         "system network image train loss accuracy section analysis shown above below").split()


def font(size, mono=False, bold=False):
    if mono and Path(MONO).exists():
        return ImageFont.truetype(MONO, size)
    name = "DejaVuSans-Bold.ttf" if bold else "DejaVuSans.ttf"
    return ImageFont.truetype(f"{FONT_DIR}/{name}", size)


def sentence(rng, n=None):
    return " ".join(rng.choice(WORDS, n or rng.integers(6, 14)))


def save(img: Image.Image | np.ndarray, kind: str, i: int):
    d = OUT / kind
    d.mkdir(parents=True, exist_ok=True)
    if isinstance(img, np.ndarray):
        img = Image.fromarray(img)
    img.convert("RGB").save(d / f"{kind}_{i:03d}.png")


def screen_size(rng):
    return [(1920, 1080), (1366, 768), (1280, 800), (1080, 2400), (1200, 1600), (800, 600)][rng.integers(6)]


# ------------------------------------------------------------------ generators

SOURCES = sorted(glob.glob(str(ROOT / "rasterloc" / "*.py")) + glob.glob(str(ROOT / "scripts" / "*.py")))


def code(rng, i):
    w, h = screen_size(rng)
    i = i + int(rng.integers(0, 1000))       # different files for train / test sets
    dark = rng.random() < 0.5
    bg, fg = ((30, 30, 30), (212, 212, 212)) if dark else ((255, 255, 255), (36, 41, 46))
    kw = (86, 156, 214) if dark else (0, 92, 197)
    st = (206, 145, 120) if dark else (163, 21, 21)
    cm = (106, 153, 85) if dark else (106, 115, 125)
    im = Image.new("RGB", (w, h), bg)
    dr = ImageDraw.Draw(im)
    side = int(w * rng.uniform(0.12, 0.2))
    dr.rectangle([0, 0, side, h], fill=(37, 37, 38) if dark else (243, 243, 243))
    for k in range(25):
        dr.text((10, 40 + k * 22), Path(SOURCES[(i + k) % len(SOURCES)]).name, font=font(13), fill=(150, 150, 150))
    lines = Path(SOURCES[i % len(SOURCES)]).read_text().splitlines()
    start = rng.integers(0, max(1, len(lines) - 60))
    fs = int(rng.integers(12, 18))
    f = font(fs, mono=True)
    for k, line in enumerate(lines[start:start + h // (fs + 6)]):
        y = 30 + k * (fs + 6)
        dr.text((side + 8, y), f"{start + k + 1:4d}", font=f, fill=(110, 110, 110))
        s = line.strip()
        col = cm if s.startswith("#") else st if ('"' in s or "'" in s) else kw if s.split(" ")[0] in (
            "def", "class", "import", "from", "return", "if", "for") else fg
        dr.text((side + 60, y), line[:160], font=f, fill=col)
    return im


def console(rng, i):
    w, h = screen_size(rng)
    dark = rng.random() < 0.3
    bg = (36, 36, 36) if dark else (255, 255, 255)
    im = Image.new("RGB", (w, h), bg)
    dr = ImageDraw.Draw(im)
    dr.rectangle([0, 0, w, 60], fill=(60, 60, 60) if dark else (241, 243, 244))
    for k, t in enumerate(["Elements", "Console", "Sources", "Network", "Performance", "Memory"]):
        dr.text((20 + k * 110, 20), t, font=font(14), fill=(200, 200, 200) if dark else (60, 60, 60))
    fs = int(rng.integers(11, 16))
    f = font(fs, mono=True)
    y = 70
    while y < h - 20:
        kind = rng.choice(["err", "warn", "info", "trace"], p=[.25, .15, .3, .3])
        n = 1 if kind != "trace" else int(rng.integers(3, 12))
        row_h = (fs + 5) * n + 6
        if kind == "err":
            dr.rectangle([0, y, w, y + row_h], fill=(78, 36, 36) if dark else (255, 240, 240))
        elif kind == "warn":
            dr.rectangle([0, y, w, y + row_h], fill=(70, 60, 20) if dark else (255, 251, 229))
        for j in range(n):
            col = {"err": (255, 128, 128) if dark else (220, 38, 38), "warn": (200, 160, 40),
                   "info": (220, 220, 220) if dark else (40, 40, 40), "trace": (120, 120, 200)}[kind]
            dr.text((30 + 20 * (j > 0), y + 3 + j * (fs + 5)),
                    ("at " if kind == "trace" else "Uncaught TypeError: ") + sentence(rng, 6), font=f, fill=col)
            dr.text((w - 260, y + 3 + j * (fs + 5)), f"chunk-{rng.integers(1e6):x}.js:{rng.integers(9999)}",
                    font=f, fill=(90, 120, 220))
        y += row_h + 2
        dr.line([0, y - 1, w, y - 1], fill=(70, 70, 70) if dark else (230, 230, 230))
    if rng.random() < 0.5:   # a desktop task bar
        dr.rectangle([0, h - 48, w, h], fill=(220, 230, 240))
    return im


def document(rng, i):
    w, h = (850, 1100) if rng.random() < 0.6 else (1240, 1754)
    paper = [(255, 255, 255), (250, 250, 248), (245, 240, 228), (238, 238, 238)][rng.integers(4)]
    im = Image.new("RGB", (w, h), paper)
    dr = ImageDraw.Draw(im)
    cols = 1 if rng.random() < 0.6 else 2
    fs = int(rng.integers(11, 20))
    f, fb = font(fs), font(int(fs * 1.6), bold=True)
    m = int(w * 0.08)
    colw = (w - 2 * m - (cols - 1) * 30) // cols
    dr.text((m, m), sentence(rng, 5).title(), font=fb, fill=(20, 20, 20))
    for c in range(cols):
        x, y = m + c * (colw + 30), m + int(fs * 3.5)
        while y < h - m:
            if rng.random() < 0.12:
                dr.text((x, y), sentence(rng, 4).title(), font=font(int(fs * 1.2), bold=True), fill=(20, 20, 20))
                y += int(fs * 2.2)
            for line in textwrap.wrap(" ".join(sentence(rng) for _ in range(6)), int(colw / (fs * 0.55))):
                dr.text((x, y), line, font=f, fill=(30, 30, 30))
                y += int(fs * 1.5)
                if y > h - m:
                    break
            y += fs
    if rng.random() < 0.3:   # photo of paper: slight shading
        a = np.asarray(im).astype(np.float32)
        a *= np.linspace(0.85, 1.0, w)[None, :, None]
        im = Image.fromarray(a.clip(0, 255).astype(np.uint8))
    return im


def table(rng, i):
    w, h = screen_size(rng)
    im = Image.new("RGB", (w, h), (255, 255, 255))
    dr = ImageDraw.Draw(im)
    cw, rh = int(rng.integers(70, 140)), int(rng.integers(20, 30))
    head = (rng.random() < 0.5)
    for r in range(h // rh):
        for c in range(w // cw):
            x, y = c * cw, r * rh
            if r == 0 and head:
                dr.rectangle([x, y, x + cw, y + rh], fill=(33, 115, 70))
            elif r % 2 and rng.random() < 0.7:
                dr.rectangle([x, y, x + cw, y + rh], fill=(242, 246, 252))
            dr.rectangle([x, y, x + cw, y + rh], outline=(210, 210, 210))
            txt = sentence(rng, 1) if c == 0 else f"{rng.normal(100, 50):.2f}"
            dr.text((x + 5, y + 4), txt, font=font(12), fill=(255, 255, 255) if (r == 0 and head) else (30, 30, 30))
    return im


def chart(rng, i):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    kind = ["line", "bar", "scatter", "pie", "contour", "contourf", "heatmap", "hist"][i % 8]
    fig, ax = plt.subplots(figsize=(rng.uniform(6, 12), rng.uniform(4, 8)), dpi=100)
    x = np.linspace(0, 10, 200)
    if kind == "line":
        for _ in range(rng.integers(1, 5)):
            ax.plot(x, np.cumsum(rng.normal(0, 1, 200)))
        ax.grid(rng.random() < 0.5)
    elif kind == "bar":
        ax.bar(range(12), rng.random(12))
    elif kind == "scatter":
        ax.scatter(rng.normal(size=300), rng.normal(size=300), c=rng.random(300), s=10)
    elif kind == "pie":
        ax.pie(rng.random(5), labels=[sentence(rng, 1) for _ in range(5)])
    elif kind in ("contour", "contourf", "heatmap"):
        g = np.linspace(-3, 3, 200)
        X, Y = np.meshgrid(g, g)
        Z = sum(rng.uniform(.5, 2) * np.exp(-((X - rng.uniform(-2, 2)) ** 2 + (Y - rng.uniform(-2, 2)) ** 2)
                                             / rng.uniform(.3, 2)) for _ in range(5))
        if kind == "contour":
            cs = ax.contour(X, Y, Z, 15, cmap=["terrain", "viridis", "gray"][rng.integers(3)])
            ax.clabel(cs, fontsize=7)
        elif kind == "contourf":
            ax.contourf(X, Y, Z, 20, cmap=["terrain", "Blues", "YlGn"][rng.integers(3)])
        else:
            ax.imshow(Z, cmap=["viridis", "hot", "coolwarm"][rng.integers(3)])
    else:
        ax.hist(rng.normal(size=1000), 40)
    ax.set_title(sentence(rng, 4))
    fig.canvas.draw()
    a = np.asarray(fig.canvas.buffer_rgba())[..., :3].copy()
    plt.close(fig)
    return a


def diagram(rng, i):
    w, h = (1280, 720) if rng.random() < 0.7 else (1024, 768)
    dark = rng.random() < 0.4
    bg = (54, 57, 63) if dark else (255, 255, 255)
    fg = (230, 230, 230) if dark else (40, 40, 40)
    im = Image.new("RGB", (w, h), bg)
    dr = ImageDraw.Draw(im)
    dr.text((40, 30), sentence(rng, 4).title(), font=font(36, bold=True), fill=fg)
    boxes = []
    for _ in range(rng.integers(3, 9)):
        x, y = rng.integers(40, w - 240), rng.integers(120, h - 100)
        col = [(66, 133, 244), (52, 168, 83), (251, 188, 4), (234, 67, 53), (200, 200, 200)][rng.integers(5)]
        dr.rounded_rectangle([x, y, x + 200, y + 70], 12, fill=col if rng.random() < .5 else None, outline=col, width=3)
        dr.text((x + 12, y + 25), sentence(rng, 2), font=font(16), fill=fg)
        boxes.append((x + 100, y + 35))
    for a, b in zip(boxes, boxes[1:]):
        dr.line([a, b], fill=fg, width=3)
    if rng.random() < 0.5:   # ellipses like the momentum slide
        cx, cy = w // 2, h // 2 + 40
        for r in range(1, 5):
            dr.ellipse([cx - 120 * r, cy - 50 * r, cx + 120 * r, cy + 50 * r], outline=(230, 230, 100), width=3)
    return im


def webui(rng, i):
    w, h = screen_size(rng)
    bg = [(255, 255, 255), (246, 247, 249), (243, 244, 246), (250, 250, 250)][rng.integers(4)]
    im = Image.new("RGB", (w, h), bg)
    dr = ImageDraw.Draw(im)
    empty = rng.random() < 0.35            # mostly-empty pages like an app with no data
    bar = [(255, 255, 255), (33, 37, 41), (13, 110, 253)][rng.integers(3)]
    dr.rectangle([0, 0, w, 64], fill=bar)
    dr.line([0, 64, w, 64], fill=(220, 220, 220))
    tc = (255, 255, 255) if bar != (255, 255, 255) else (40, 40, 40)
    for k in range(rng.integers(2, 6)):
        dr.text((30 + k * 120, 22), sentence(rng, 1).title(), font=font(16), fill=tc)
    if rng.random() < 0.6:   # a slider / control row
        y = 100
        dr.rectangle([w // 3, y, w - 40, y + 60], fill=(255, 255, 255), outline=(225, 225, 225))
        dr.text((w // 3 + 20, y + 20), "Threshold", font=font(18), fill=(40, 40, 40))
        dr.rounded_rectangle([w // 3 + 140, y + 26, w - 120, y + 34], 4, fill=(200, 200, 200))
        dr.ellipse([w // 2, y + 20, w // 2 + 20, y + 40], fill=(13, 110, 253))
    if not empty:
        for _ in range(rng.integers(2, 9)):
            x, y = rng.integers(20, max(21, w - 380)), rng.integers(190, max(191, h - 260))
            dr.rounded_rectangle([x, y, x + 360, y + 220], 10, fill=(255, 255, 255), outline=(225, 225, 225))
            dr.text((x + 16, y + 16), sentence(rng, 3).title(), font=font(18, bold=True), fill=(30, 30, 30))
            for k in range(4):
                dr.text((x + 16, y + 56 + k * 24), sentence(rng, 5), font=font(13), fill=(90, 90, 90))
            dr.rounded_rectangle([x + 16, y + 170, x + 130, y + 204], 6, fill=(13, 110, 253))
            dr.text((x + 30, y + 178), "Submit", font=font(14), fill=(255, 255, 255))
    return im


def photo(rng, i):
    from sklearn.datasets import load_sample_images
    ims = load_sample_images().images
    a = ims[i % 2]
    h, w = a.shape[:2]
    s = rng.uniform(0.3, 1.0)
    ch, cw = int(h * s), int(w * s)
    y, x = rng.integers(0, h - ch + 1), rng.integers(0, w - cw + 1)
    a = a[y:y + ch, x:x + cw].astype(np.float32)
    if rng.random() < 0.5:
        a = a[:, ::-1]
    a = a * rng.uniform(0.7, 1.3, 3)[None, None] + rng.uniform(-30, 30)
    if rng.random() < 0.3:
        a = a.mean(2, keepdims=True).repeat(3, 2)
    return a.clip(0, 255).astype(np.uint8)


def texture(rng, i):
    w, h = 800, 600
    kind = i % 10
    if kind == 0:
        a = np.full((h, w, 3), rng.integers(0, 256, 3), np.uint8)
    elif kind == 1:
        g = np.linspace(0, 1, w)[None, :, None]
        a = (rng.integers(0, 256, 3) * g + rng.integers(0, 256, 3) * (1 - g)).repeat(h, 0)
    elif kind == 2:
        a = rng.normal(rng.integers(50, 200), rng.uniform(5, 60), (h, w, 3))
    elif kind == 3:
        a = np.full((h, w, 3), 255.0)
        a[:, (np.arange(w) // rng.integers(5, 40)) % 2 == 0] = rng.integers(0, 256, 3)
    elif kind == 4:                       # graph paper
        a = np.full((h, w, 3), (250, 252, 255), np.float32)
        s = rng.integers(10, 40)
        a[::s] = (170, 200, 230)
        a[:, ::s] = (170, 200, 230)
    elif kind in (5, 6):                  # floor plan / line drawing on white
        im = Image.new("RGB", (w, h), (255, 255, 255))
        dr = ImageDraw.Draw(im)
        for _ in range(rng.integers(8, 25)):
            x, y = rng.integers(0, w, 2), rng.integers(0, h, 2)
            dr.rectangle([min(x), min(y), max(x), max(y)], outline=(0, 0, 0), width=int(rng.integers(1, 5)))
        for _ in range(rng.integers(3, 10)):
            dr.text((rng.integers(0, w - 100), rng.integers(0, h - 20)), sentence(rng, 1), font=font(14), fill=(0, 0, 0))
        return im
    elif kind == 7:                       # hand sketch: random curves
        im = Image.new("RGB", (w, h), (255, 255, 255))
        dr = ImageDraw.Draw(im)
        for _ in range(rng.integers(5, 20)):
            pts = np.cumsum(rng.normal(0, 15, (30, 2)), 0) + rng.integers(100, 500, 2)
            dr.line([tuple(p) for p in pts], fill=tuple(int(v) for v in rng.integers(0, 150, 3)), width=2)
        return im
    elif kind == 8:                       # checkerboard
        s = rng.integers(10, 80)
        m = ((np.arange(h)[:, None] // s + np.arange(w)[None] // s) % 2).astype(bool)
        a = np.where(m[..., None], rng.integers(0, 256, 3), rng.integers(0, 256, 3)).astype(np.float32)
    else:                                 # blurred colour blobs
        import cv2
        a = cv2.GaussianBlur(rng.uniform(0, 255, (h // 20, w // 20, 3)).astype(np.float32), (0, 0), 2)
        a = cv2.resize(a, (w, h))
    return np.asarray(a).clip(0, 255).astype(np.uint8)


HEB = ("שלום עולם מודל נתונים תוצאות המשפט הפרש אצלך הבדל גדולה בעיה שפה רשמית מפה עיר כביש "
       "לוויין אימון בדיקה הסתברות תשובה שאלה טבלה סעיף ניתוח מערכת רשת תמונה").split()


def mixed(rng, n):
    """Hebrew / English sentence (glyph shapes are what matters here)."""
    heb = rng.random() < 0.6
    return " ".join(rng.choice(HEB if (heb and rng.random() < 0.8) else WORDS) for _ in range(n))


def _scrollbar(dr, w, h, rng):
    dr.rectangle([w - 14, 0, w, h], fill=(241, 241, 241))
    y = rng.integers(0, h // 2)
    dr.rounded_rectangle([w - 11, y, w - 3, y + h // 4], 4, fill=(193, 193, 193))


def article(rng, i):
    """Web article / chat answer: mixed Hebrew-English text, headings, a table, off-white page."""
    w, h = screen_size(rng)
    bg = [(255, 255, 255), (250, 249, 245), (249, 249, 249), (247, 246, 242), (252, 252, 250)][rng.integers(5)]
    im = Image.new("RGB", (w, h), bg)
    dr = ImageDraw.Draw(im)
    fs = int(rng.integers(14, 22))
    m = int(w * rng.uniform(0.02, 0.15))
    y = int(rng.integers(10, 40))
    while y < h - 20:
        r = rng.random()
        if r < 0.15:
            dr.text((m, y), mixed(rng, 6), font=font(int(fs * 1.4), bold=True), fill=(20, 20, 20))
            y += int(fs * 2.4)
        elif r < 0.35:                     # a table with horizontal rules
            ncol, nrow = int(rng.integers(3, 6)), int(rng.integers(3, 7))
            cw = (w - 2 * m) // ncol
            for rr in range(nrow):
                for c in range(ncol):
                    txt = mixed(rng, 3) if c in (0, 1) else f"{rng.random():.3f}"
                    dr.text((m + c * cw, y), txt, font=font(fs, bold=(rr == 0)), fill=(30, 30, 30))
                y += int(fs * 2.4)
                dr.line([m, y - int(fs * 0.7), w - m, y - int(fs * 0.7)], fill=(215, 215, 215))
            y += fs
        else:
            for _ in range(int(rng.integers(1, 4))):
                dr.text((m, y), mixed(rng, int(rng.integers(6, 12))), font=font(fs), fill=(35, 35, 35))
                y += int(fs * 1.7)
            y += fs
    if rng.random() < 0.6:
        _scrollbar(dr, w, h, rng)
    if rng.random() < 0.4:                 # line numbers of a side panel
        for k in range(h // 24):
            dr.text((w - 50, 10 + k * 24), str(50 + k), font=font(12), fill=(150, 150, 150))
    if rng.random() < 0.3:                 # floating round button
        cx, cy = w // 2, h - 60
        dr.ellipse([cx - 22, cy - 22, cx + 22, cy + 22], fill=(255, 255, 255), outline=(200, 200, 200))
    return im


def browser(rng, i):
    """Browser window: tabs, address bar, then a page (article, form or nearly empty)."""
    w, h = [(1920, 1080), (1366, 768), (1600, 900)][rng.integers(3)]
    page = [article, webui, document, table][rng.integers(4)](rng, i)
    page = page if isinstance(page, Image.Image) else Image.fromarray(page)
    page = page.convert("RGB").resize((w, h - 130))
    im = Image.new("RGB", (w, h), (222, 225, 230))
    dr = ImageDraw.Draw(im)
    for k in range(int(rng.integers(2, 8))):
        x = 10 + k * 230
        dr.rounded_rectangle([x, 6, x + 220, 40], 8, fill=(255, 255, 255) if k == 0 else (210, 214, 220))
        dr.text((x + 30, 15), mixed(rng, 2), font=font(13), fill=(60, 60, 60))
    dr.rectangle([0, 42, w, 84], fill=(255, 255, 255))
    dr.rounded_rectangle([120, 48, w - 200, 78], 15, fill=(241, 243, 244))
    dr.text((140, 55), "https://" + "".join(rng.choice(list("abcdefghij"), 12)) + ".com/" + mixed(rng, 1),
            font=font(14), fill=(60, 60, 60))
    im.paste(page, (0, 86))
    if rng.random() < 0.5:                 # Windows task bar
        dr.rectangle([0, h - 44, w, h], fill=(238, 241, 246))
        for k in range(10):
            dr.rounded_rectangle([w // 2 - 200 + k * 40, h - 38, w // 2 - 172 + k * 40, h - 8], 5,
                                 fill=tuple(int(v) for v in rng.integers(60, 230, 3)))
    return im


def blank(rng, i):
    """White / near-white pictures with very little content."""
    w, h = screen_size(rng)
    c = int(rng.choice([255, 255, 254, 252, 250, 248, 245, 242, 238, 230]))
    tint = rng.integers(-4, 5, 3) if rng.random() < 0.4 else np.zeros(3, int)
    im = Image.new("RGB", (w, h), tuple(int(v) for v in np.clip(c + tint, 0, 255)))
    dr = ImageDraw.Draw(im)
    for _ in range(int(rng.integers(0, 5))):
        r = rng.random()
        col = tuple(int(v) for v in rng.integers(0, 256, 3))
        x, y = int(rng.integers(0, w - 200)), int(rng.integers(0, h - 60))
        if r < 0.3:
            dr.text((x, y), mixed(rng, int(rng.integers(1, 6))), font=font(int(rng.integers(12, 40))), fill=col)
        elif r < 0.5:
            dr.rectangle([0, y, w, y + int(rng.integers(20, 120))], fill=col)
        elif r < 0.7:
            dr.ellipse([x, y, x + 60, y + 60], fill=col)
        elif r < 0.85:
            dr.line([0, y, w, y], fill=col, width=int(rng.integers(1, 4)))
        else:
            dr.rounded_rectangle([x, y, x + 180, y + 50], 8, outline=col, width=2)
    a = np.asarray(im)
    if rng.random() < 0.3:
        a = cv2_jpeg(a, int(rng.integers(40, 90)))
    return a


def cv2_jpeg(a, q):
    import cv2
    return cv2.imdecode(cv2.imencode(".jpg", a, [cv2.IMWRITE_JPEG_QUALITY, q])[1], cv2.IMREAD_UNCHANGED)


KINDS = {"code": code, "console": console, "document": document, "table": table, "chart": chart,
         "diagram": diagram, "webui": webui, "photo": photo, "texture": texture,
         "article": article, "browser": browser, "blank": blank}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--per-kind", type=int, default=40)
    ap.add_argument("--set", choices=["test", "train"], default="test",
                    help="test -> data/misleading (seed 0, never trained on); "
                         "train -> data/nonmap_train (seed 1, the 'not a map' training class)")
    a = ap.parse_args()
    global OUT
    OUT = ROOT / "data" / ("misleading" if a.set == "test" else "nonmap_train")
    seed = 0 if a.set == "test" else 1_000_003
    if OUT.exists():
        shutil.rmtree(OUT)
    OUT.mkdir(parents=True)
    (OUT / "README.txt").write_text(
        "Generated by scripts/make_test_images.py. " +
        ("TEST ONLY - never used for training.\n" if a.set == "test"
         else "Training images of the 'not a map' class (different seed from data/misleading).\n"))
    for kind, fn in KINDS.items():
        rng = np.random.default_rng(zlib.crc32(kind.encode()) + seed)
        for i in range(a.per_kind):
            save(fn(rng, i), kind, i)
        print(kind, a.per_kind, flush=True)


if __name__ == "__main__":
    main()
