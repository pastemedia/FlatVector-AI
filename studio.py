"""Reference-inspired palette and deterministic quantization without dithering."""

import numpy as np
import cv2
from PIL import Image

STYLE = "Studio flat"
PALETTE = [
    "101116",
    "172331",
    "515154",
    "929397",
    "cfced0",
    "d2d3d5",
    "ffffff",
    "fff2d7",
    "ffcf9d",
    "e5aa6c",
    "c87d3d",
    "bd9982",
    "9b6338",
    "f59b29",
    "e54b40",
    "c93e30",
    "a53228",
    "0a613b",
    "20834e",
    "65aa6e",
    "a9cbb4",
    "d9e8de",
]
RGB = np.array([list(bytes.fromhex(s)) for s in PALETTE], np.uint8)


def snap(pixels, n):
    # Work on a reduced colour histogram so the search is bounded at 2048 px.
    pixels = np.ascontiguousarray(pixels)
    pal = Image.fromarray(pixels.reshape(-1, 1, 3)).quantize(colors=192)
    counts, ids = np.unique(np.array(pal), return_counts=True)
    colors = np.array(pal.getpalette(), dtype=np.uint8).reshape(-1, 3)[counts]

    def lab(c):
        return cv2.cvtColor(c[None], cv2.COLOR_RGB2LAB)[0].astype("f")

    dist = ((lab(colors)[:, None] - lab(RGB)[None]) ** 2).sum(2)
    dist = 0.25 * dist + ((colors.astype("f")[:, None] - RGB[None]) ** 2).mean(2)
    # Weighted facility selection preserves small contrasting details.
    best = np.full(len(colors), 1e6)
    chosen = []
    for _ in range(min(n, len(RGB))):
        gain = (np.maximum(best[:, None] - dist, 0) * np.sqrt(ids[:, None])).sum(0)
        i = gain.argmax()
        if gain[i] <= 0:
            break
        chosen.append(i)
        best = np.minimum(best, dist[:, i])
    lut = np.zeros((256, 3), np.uint8)
    lut[counts] = RGB[chosen][dist[:, chosen].argmin(1)]
    return lut[np.asarray(pal).ravel()]
