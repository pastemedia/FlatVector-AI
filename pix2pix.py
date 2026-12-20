"""Local OpenVINO Pix2Pix-Turbo sketch-to-image inference."""

from book import PROMPTS
from studio import STYLE
import hashlib
import json
import re
from pathlib import Path
import cv2
import numpy as np

PACK = Path(__file__).resolve().parent / "turbo"
WEIGHTS = "pix2pix-turbo.bin"
DIGEST = "bc927b1f1b32375e6bd123bcdca16d50181fd1cc14854579c70377e2d1bc0928"
GRAPH = "33ebc3dcccad228ec67aef4fc00cdaefde8a24faabc5ec8ded7b595cb5245378"
MODES = [
    "Auto • Intel GPU / light CPU",
    "Pix2Pix-Turbo • CPU",
    "Lightweight • CPU",
    "Lightweight • DirectML",
]
STYLES = {
    "Portrait": "portrait of a person",
    "Product": "product on a plain background",
    "Minimal": "minimalist design",
    "Detailed": "detailed art",
    "Poster art": "bold poster art",
    "Black & white": "black and white ink illustration",
}


def tokens(text):
    # CLIP BPE for the app's restricted English prompt vocabulary.
    vocab = json.loads((PACK / "vocab.json").read_text(encoding="utf8"))
    ranks = {
        tuple(line.split()): i
        for i, line in enumerate(
            (PACK / "merges.txt").read_text(encoding="utf8").splitlines()[1:]
        )
    }
    ids = [vocab["<|startoftext|>"]]
    for w in re.findall(r"[a-z]+|[0-9]|[^a-z0-9\s]+", text.lower()):
        pieces = list(w)
        pieces[-1] += "</w>"
        while len(pieces) > 1:
            pair = min(zip(pieces, pieces[1:]), key=lambda p: ranks.get(p, 10**8))
            if pair not in ranks:
                break
            new = []
            i = 0
            while i < len(pieces):
                if tuple(pieces[i : i + 2]) == pair:
                    new.append("".join(pair))
                    i += 2
                else:
                    new.append(pieces[i])
                    i += 1
            pieces = new
        ids.extend(vocab[p] for p in pieces)
    ids = ids[:76] + [vocab["<|endoftext|>"]]
    return np.array([ids + [vocab["!"]] * (77 - len(ids))], dtype=np.int64)


def condition(x):
    h, w = x.shape[:2]
    scale = 512 / max(w, h)
    a, b = max(1, round(w * scale)), max(1, round(h * scale))
    left, top = (512 - a) // 2, (512 - b) // 2
    small = cv2.resize(
        x, (a, b), interpolation=cv2.INTER_AREA if scale < 1 else cv2.INTER_LINEAR
    )
    gray = cv2.cvtColor(cv2.bilateralFilter(small, 7, 55, 5), cv2.COLOR_RGB2GRAY)
    edge = cv2.Canny(gray, 65, 150)
    canvas = np.zeros((512, 512), dtype=np.float32)
    canvas[top : top + b, left : left + a] = edge / 255.0
    return np.repeat(canvas[None, None], 3, axis=1), (left, top, a, b)


def verify(path, digest):
    with path.open("rb") as f:
        if hashlib.file_digest(f, "sha256").hexdigest() != digest:
            raise ValueError("Model integrity check failed")


class Turbo:
    def __init__(self):
        self.compiled = None
        self.device = None
        self.verified = False

    def load(self, device):
        if self.device == device and self.compiled is not None:
            return
        self.compiled = None
        import openvino as ov

        core = ov.Core()
        if not any(d.split(".")[0] == device for d in core.available_devices):
            raise RuntimeError("No compatible " + device)
        graph = PACK / "pix2pix-turbo.xml"
        if not self.verified:
            verify(graph, GRAPH)
            verify(PACK / WEIGHTS, DIGEST)
            self.verified = True
        config = {"PERFORMANCE_HINT": "LATENCY", "NUM_STREAMS": "1"}
        if device == "CPU":
            config["INFERENCE_NUM_THREADS"] = 4
        self.compiled = core.compile_model(str(graph), device, config)
        self.device = device

    def run(self, x, style, subject, device):
        self.load(device)
        sketch, (left, top, w, h) = condition(x)
        prompt = f"{subject or STYLES.get(style, '')}, flat vector illustration, simple shapes, solid colors, clean edges, graphic design, plain background"
        if style in PROMPTS:
            prompt = f"{subject}, {PROMPTS[style]}"
        if style == STYLE:
            prompt = f"{subject or 'everyday objects'}, minimalist flat vector illustration, crisp geometric silhouettes, solid color blocks, light gray background, warm peach wood, coral red, navy blue, leaf green, simple cast shadows"
        data = {
            "c_t": sketch,
            "prompt_tokens": tokens(prompt),
            "noise_map": np.random.default_rng(92).standard_normal(
                (1, 4, 64, 64), dtype=np.float32
            ),
        }
        out = self.compiled(data)[0]
        if out.shape != (1, 3, 512, 512) or not np.isfinite(out).all():
            raise ValueError("Invalid Turbo output")
        rgb = out[0, :, top : top + h, left : left + w].transpose(1, 2, 0)
        rgb = np.clip((rgb + 1) * 127.5, 0, 255).astype("uint8")
        return cv2.resize(rgb, (x.shape[1], x.shape[0]), interpolation=cv2.INTER_CUBIC)
