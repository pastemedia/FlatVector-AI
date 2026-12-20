"""Evaluate rendered results, with independent tuning and test samples."""

import io, json
import numpy as np
from PIL import Image
from engine import Engine, flatten, trace, render
from train_studio import pair
from studio import STYLE


def evaluate(seed, studio, smooth=53):
    e = Engine()
    r = np.random.default_rng(seed)
    samples = []
    for _ in range(32):
        src, y = pair(r)
        im = Image.fromarray(np.rint(src * 255).astype("uint8")).convert("RGBA")
        prep = e.prepare(im, STYLE if studio else "Flat illustration", backend=2)
        flat = flatten(im, prep, STYLE, 18, smooth, False)
        samples.append((flat, y))
    return samples


def score(samples, detail, smooth=53):
    losses = []
    for flat, y in samples:
        svg = trace(flat, detail, smooth)
        pred = (
            np.asarray(Image.open(io.BytesIO(render(svg))).convert("RGB"), dtype="f")
            / 255
        )
        edge = sum(
            np.abs(np.diff(pred, axis=d) - np.diff(y, axis=d)).mean() for d in (0, 1)
        )
        losses.append(
            np.abs(pred - y).mean() + 0.65 * edge + 0.00025 * svg.count("<path")
        )
    return float(np.mean(losses))


if __name__ == "__main__":
    scores = {}
    for smooth in [18, 35, 53, 72]:
        validation = evaluate(921, True, smooth)
        for d in [60, 76, 92]:
            scores[(d, smooth)] = score(validation, d, smooth)
    best = min(scores, key=scores.get)
    result = dict(settings=best, scores={str(k): v for k, v in scores.items()})
    for name, adapt in [("original", False), ("adapted", True)]:
        result[name] = score(evaluate(9871, adapt, best[1]), *best)
    print(json.dumps(result, indent=2))
