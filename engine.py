import io
import json
import re
from pathlib import Path

import cv2
import numpy as np
import onnxruntime as ort
import resvg_py
import vtracer
from PIL import Image, ImageOps
from pix2pix import Turbo
from book import BOOK, LINE, DIAGRAM, Page, finish
from studio import STYLE, snap

ROOT = Path(__file__).resolve().parent
PRESETS = {
    **BOOK,
    STYLE: (18, 60, 18),
    "Auto": (16, 55, 55),
    "Flat illustration": (16, 50, 65),
    "Portrait": (24, 75, 45),
    "Product": (16, 70, 40),
    "Minimal": (8, 20, 85),
    "Detailed": (32, 90, 20),
    "Logo": (12, 100, 12),
    "Poster art": (6, 40, 70),
    "Black & white": (2, 65, 45),
}
TUNE = (
    json.loads((ROOT / "tuning.json").read_text())
    if (ROOT / "tuning.json").exists()
    else {}
)
cv2.setNumThreads(2)


def read(path, size):
    with Image.open(path) as im:
        if im.width * im.height > 80000000:
            raise ValueError("Image exceeds 80 megapixels")
        im.draft("RGB", (size, size))
        im.thumbnail((size, size), Image.Resampling.LANCZOS)
        return ImageOps.exif_transpose(im).convert("RGBA")


class Engine:
    def __init__(self):
        self.session = None
        self.cached = None
        self.turbo = Turbo()
        self.last_error = ""

    def infer(self, x, gpu, studio=False):
        if self.session is None or gpu != self.gpu or studio != self.studio:
            opts = ort.SessionOptions()
            opts.intra_op_num_threads = 3
            opts.add_session_config_entry("session.intra_op.allow_spinning", "0")
            opts.enable_mem_pattern = False
            providers = ["CPUExecutionProvider"]
            if gpu and "DmlExecutionProvider" in ort.get_available_providers():
                providers.insert(0, "DmlExecutionProvider")
            self.session = ort.InferenceSession(
                str(ROOT / ("studio.onnx" if studio else "flat.onnx")),
                opts,
                providers=providers,
            )
            self.gpu = gpu
            self.studio = studio
        h, w = x.shape[:2]
        # Each tile sees context beyond its output, so seams lie outside the retained region.
        padded = np.pad(x, ((16, 16 + h % 2), (16, 16 + w % 2), (0, 0)), mode="edge")
        out = np.empty_like(x)
        for i in range(0, h, 512):
            for j in range(0, w, 512):
                tile = (
                    padded[i : i + 544, j : j + 544]
                    .transpose(2, 0, 1)[None]
                    .astype("f")
                    / 255
                )
                pred = self.session.run(None, {"rgb": tile})[0][0].transpose(1, 2, 0)
                region = out[i : i + 512, j : j + 512]
                a, b = region.shape[:2]
                region[:] = np.rint(pred[16 : 16 + a, 16 : 16 + b] * 255).astype(
                    "uint8"
                )
        return out, self.session.get_providers()[0].replace("ExecutionProvider", "")

    def prepare(self, im, style, gpu=False, backend=None, subject=""):
        # Retain the original boolean API used by the pilot tuning tool.
        if backend is None:
            backend = 3 if gpu else 2
        if style == "Auto":
            style = "Logo" if im.getcolors(256) and not subject else "Flat illustration"
        key = (im, style, backend, subject)
        if self.cached and self.cached[0][0] is im and self.cached[0][1:] == key[1:]:
            return self.cached[1]
        self.last_error = ""
        x = np.array(im.convert("RGB"))
        if style in ("Logo", DIAGRAM, LINE):
            result = x, x, "Direct"
        elif backend in (0, 1):
            target = "GPU" if backend == 0 else "CPU"
            try:
                y = self.turbo.run(x, style, subject, target)
                if style == STYLE:
                    y, _ = self.infer(y, False, True)
                result = x, y, "Pix2Pix-Turbo / " + target
            except Exception as exc:
                self.last_error = str(exc)
                self.turbo.compiled = None
                y, _ = self.infer(x, False, style == STYLE)
                result = x, y, "Light CPU fallback"
        else:
            self.turbo.compiled = None
            try:
                y, device = self.infer(x, backend == 3, style == STYLE)
            except Exception as exc:
                if backend == 2:
                    raise
                self.last_error = str(exc)
                y, device = self.infer(x, False, style == STYLE)
            result = x, y, "Light / " + device
        self.cached = key, result
        return result


def flatten(im, prepared, style, n, smooth, remove, mix=None, page=Page()):
    x, y, device = prepared
    alpha = np.array(im.getchannel("A"))
    if remove:
        # Flood only edge-connected pixels similar to a corner.
        mask = np.zeros((x.shape[0] + 2, x.shape[1] + 2), np.uint8)
        for point in [
            (0, 0),
            (im.width - 1, 0),
            (0, im.height - 1),
            (im.width - 1, im.height - 1),
        ]:
            cv2.floodFill(
                x.copy(),
                mask,
                point,
                (0, 0, 0),
                (24,) * 3,
                (24,) * 3,
                cv2.FLOODFILL_MASK_ONLY | cv2.FLOODFILL_FIXED_RANGE | 4,
            )
        alpha[mask[1:-1, 1:-1] > 0] = 0
    keep = alpha >= 128
    if not keep.any():
        raise ValueError("No visible pixels. Try disabling background removal.")
    if mix is None:
        mix = TUNE.get("mix", 0.8)
    z = cv2.addWeighted(x, 1 - mix, y, mix, 0)
    if smooth and device != "Direct":
        z = cv2.bilateralFilter(z, 7, 10 + smooth, 5)
    if style in BOOK:
        finish(z, keep, style, n, page)
    elif style == STYLE:
        z[keep] = snap(z[keep], n)
    elif style == "Black & white":
        z = cv2.threshold(cv2.cvtColor(z, cv2.COLOR_RGB2GRAY), 0, 255, cv2.THRESH_OTSU)[
            1
        ]
        z = np.repeat(z[:, :, None], 3, axis=2)
    else:
        visible = Image.fromarray(z[keep].reshape(-1, 1, 3))
        pal = visible.quantize(colors=n, method=Image.Quantize.MEDIANCUT)
        z[keep] = np.asarray(pal.convert("RGB")).reshape(-1, 3)
    z[~keep] = 0
    return Image.fromarray(np.dstack((z, keep.astype("uint8") * 255)))


def trace(flat, detail, smooth, speckle=None):
    buf = io.BytesIO()
    flat.save(buf, "PNG")
    if speckle is None:
        speckle = TUNE.get("speckle", 6)
    svg = vtracer.convert_raw_image_to_svg(
        buf.getvalue(),
        img_format="png",
        colormode="color",
        hierarchical="stacked",
        mode="spline",
        filter_speckle=round(speckle * (100 - detail) / 50),
        color_precision=8,
        layer_difference=1,
        corner_threshold=35 + int(0.6 * smooth),
        length_threshold=2.0 + smooth * 0.04,
        splice_threshold=45,
        path_precision=2,
    )
    if "<path" not in svg:
        raise ValueError("No shapes found. Increase detail.")
    if flat.getcolors(256) is None:
        return svg
    colors = np.array([c[:3] for _, c in flat.getcolors(256) if c[3]], dtype=np.int32)

    def nearest(match):
        rgb = np.array(list(bytes.fromhex(match[1])))
        best = colors[np.argmin(((colors - rgb) ** 2).sum(axis=1))]
        return 'fill="#%02X%02X%02X"' % tuple(best)

    svg = re.sub(r'fill="#([a-fA-F0-9]{6})"', nearest, svg)
    return (
        svg.replace("<svg ", f'<svg viewBox="0 0 {flat.width} {flat.height}" ', 1)
        if "viewBox" not in svg
        else svg
    )


def render(svg):
    return resvg_py.svg_to_bytes(svg_string=svg)


def palette(svg):
    return sorted(set(re.findall(r'fill="(#[a-fA-F0-9]{6})"', svg)))
