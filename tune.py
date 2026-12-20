"""Search renderer-scored model blend and tracing options on independent examples."""

import io
import json
from pathlib import Path

import numpy as np
import optuna
from PIL import Image

from engine import Engine, flatten, render, trace
from train import synthetic


def score(svg, target):
    pred = (
        np.asarray(Image.open(io.BytesIO(render(svg))).convert("RGB"), dtype=float)
        / 255
    )
    mae = np.abs(pred - target).mean()
    edges = sum(
        np.abs(np.diff(pred, axis=d) - np.diff(target, axis=d)).mean() for d in (0, 1)
    )
    return float(mae + 0.4 * edges + 0.0003 * svg.count("<path") + 0.0000006 * len(svg))


def evaluate():
    engine = Engine()

    def examples(seed):
        rng = np.random.default_rng(seed)
        for i in range(12):
            x, y = synthetic(rng)
            im = Image.fromarray(np.rint(x * 255).astype("uint8")).convert("RGBA")
            yield im, engine.prepare(im, "Flat illustration", False), y

    train = list(examples(951))
    test = list(examples(765))

    def measure(rows, mix, speckle):
        scores = []
        for im, prep, y in rows:
            flat = flatten(im, prep, "Flat illustration", 12, 40, False, mix)
            scores.append(score(trace(flat, 50, 40, speckle), y))
        return float(np.mean(scores))

    search = {"mix": [0.0, 0.5, 0.8, 1.0], "speckle": [1, 2, 4, 6]}
    optuna.logging.set_verbosity(optuna.logging.WARNING)
    study = optuna.create_study(sampler=optuna.samplers.GridSampler(search, seed=17))
    study.optimize(
        lambda t: measure(
            train, **{k: t.suggest_categorical(k, v) for k, v in search.items()}
        ),
        n_trials=16,
    )
    result = study.best_params
    result["test_loss"] = measure(test, **result)
    result["no_model_loss"] = measure(test, 0.0, result["speckle"])
    result["direct_loss"] = float(
        np.mean([score(trace(im, 50, 40, result["speckle"]), y) for im, _, y in test])
    )
    print(result)
    Path("tuning.json").write_text(json.dumps(result, indent=2))


if __name__ == "__main__":
    evaluate()
