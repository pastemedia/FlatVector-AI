"""Offline book illustration styles and reusable page assets."""

from dataclasses import dataclass
from pathlib import Path
import json, re
import numpy as np
import cv2
from PIL import Image

DEFAULT = "Semi-flat Education"
LINE = "Colouring Book"
DIAGRAM = "Educational Diagram"
BOOK = {
    DEFAULT: (30, 78, 52),
    "Textbook Flat": (18, 65, 62),
    "Children's Storybook": (42, 86, 48),
    "Editorial Illustration": (28, 66, 58),
    DIAGRAM: (12, 94, 25),
    LINE: (2, 98, 25),
}
PROMPTS = {
    DEFAULT: "educational book illustration, expressive faces, natural proportions, simple background, two tone shading, crisp edges",
    "Children's Storybook": "children storybook illustration, warm expressive characters, gentle shadows, simple backgrounds, clean shapes",
    "Editorial Illustration": "editorial art, strong graphic silhouettes, muted colors, flat shading",
    "Textbook Flat": "textbook illustration, plain background, solid colors, clean shapes",
}
SHADES = {DEFAULT: 2, "Children's Storybook": 3, "Editorial Illustration": 2}


@dataclass(frozen=True)
class Page:
    tones: int = 0
    outlines: bool = False
    colors: tuple = ()
    character: str = ""
    left: int = 50
    top: int = 95
    height: int = 55


def save_palette(path, colors):
    Path(path).write_text(
        json.dumps({"colors": list(colors)}, indent=2), encoding="utf8"
    )


def load_palette(path):
    obj = json.loads(Path(path).read_text(encoding="utf8"))
    colors = obj.get("colors") if isinstance(obj, dict) else None
    if (
        not isinstance(colors, list)
        or not 1 <= len(colors) <= 64
        or not all(
            isinstance(c, str) and re.fullmatch("#[0-9a-fA-F]{6}", c) for c in colors
        )
    ):
        raise ValueError("Choose a FlatVector palette with 1–64 hex colours.")
    return tuple(dict.fromkeys(c.upper() for c in colors))


def extract(im, n):
    arr = np.asarray(im.convert("RGBA"))
    px = arr[:, :, :3][arr[:, :, 3] >= 128]
    if not len(px):
        raise ValueError("Empty palette reference.")
    p = Image.fromarray(px.reshape(-1, 1, 3)).quantize(n)
    return tuple(
        "#%02X%02X%02X" % rgb
        for _, rgb in sorted(p.convert("RGB").getcolors(256), reverse=True)
    )


def map_colors(px, colors):
    rgb = np.array([list(bytes.fromhex(c[1:])) for c in colors], dtype="uint8")
    # A 5-bit lookup table bounds memory independently of page size.
    grid = np.indices((32, 32, 32), dtype="uint8").reshape(3, -1).T * 8 + 4

    def lab(a):
        return cv2.cvtColor(a[None], cv2.COLOR_RGB2LAB)[0].astype("f")

    lut = np.empty_like(grid)
    target = lab(rgb)
    for i in range(0, len(grid), 2048):
        diff = lab(grid[i : i + 2048])[:, None] - target[None]
        lut[i : i + 2048] = rgb[np.argmin((diff * diff).sum(2), axis=1)]
    r, g, b = (px >> 3).astype("uint16").T
    return lut[r * 1024 + g * 32 + b]


def levels(px, n, tones):
    # Quantize base colours, then retain discrete lightness bands per base.
    tones = min(n, tones)
    p = Image.fromarray(px.reshape(-1, 1, 3)).quantize(max(1, n // tones))
    base = np.asarray(p.convert("RGB")).reshape(-1, 3)
    if tones == 1:
        return base
    light = cv2.cvtColor(px.reshape(-1, 1, 3), cv2.COLOR_RGB2GRAY).ravel().astype("f")
    mid = cv2.cvtColor(base.reshape(-1, 1, 3), cv2.COLOR_RGB2GRAY).ravel()
    delta = light - mid
    band = np.where(delta < -8, -24, np.where((delta > 10) & (tones == 3), 20, 0))
    return np.clip(base.astype("int16") + band[:, None], 0, 255).astype("uint8")


def finish(z, keep, style, n, page):
    gray = cv2.cvtColor(z, cv2.COLOR_RGB2GRAY)
    edges = cv2.Canny(cv2.GaussianBlur(gray, (5, 5), 1), 50, 135)
    if style == LINE:
        ink = cv2.dilate(edges, np.ones((2, 2), np.uint8))
        ink[
            keep & (cv2.erode(keep.astype("uint8"), np.ones((5, 5), np.uint8)) == 0)
        ] = 255
        z[:] = (255 - ink)[:, :, None]
        return
    if page.colors:
        # Locked swatches take precedence over the page's colour limit.
        z[keep] = map_colors(z[keep], page.colors)
    else:
        nbase = n - int(page.outlines and n > 2)
        z[keep] = levels(z[keep], nbase, page.tones or SHADES.get(style, 1))
    if page.outlines:
        dark = (
            z[keep][cv2.cvtColor(z, cv2.COLOR_RGB2GRAY)[keep].argmin()]
            if page.colors or n == 2
            else [34, 35, 43]
        )
        z[(edges > 0) & keep] = dark


def place(im, art, page):
    if art.getchannel("A").getextrema()[0] == 255:
        raise ValueError("Use a character PNG with a transparent background.")
    box = art.getbbox()
    if not box:
        raise ValueError("The character is completely transparent.")
    art = art.crop(box)
    scale = min(im.height * page.height / 100 / art.height, im.width / art.width)
    w, h = [max(1, round(k * scale)) for k in art.size]
    left = max(0, min(im.width - w, round(im.width * page.left / 100 - w / 2)))
    top = max(0, min(im.height - h, round(im.height * page.top / 100 - h)))
    out = im.copy()
    out.alpha_composite(art.resize((w, h), Image.Resampling.LANCZOS), (left, top))
    return out


def insert_character(svg, layer):
    body = layer.split("<svg", 1)[1].split(">", 1)[1].rsplit("</svg>", 1)[0]
    return svg.replace("</svg>", '<g id="recurring-character">' + body + "</g>\n</svg>")
