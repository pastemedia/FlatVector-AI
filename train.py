"""Train a residual image translator. Optional aligned input/target PNG pairs."""

import argparse
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image, ImageDraw
from torch import nn


class Generator(nn.Module):
    def __init__(self):
        super().__init__()
        self.enc = nn.Sequential(nn.Conv2d(3, 16, 3, padding=1), nn.ReLU())
        self.mid = nn.Sequential(
            nn.Conv2d(16, 32, 4, 2, 1),
            nn.ReLU(),
            nn.Conv2d(32, 32, 3, padding=1),
            nn.ReLU(),
            nn.Conv2d(32, 16, 3, padding=1),
            nn.ReLU(),
        )
        self.dec = nn.Sequential(
            nn.Conv2d(32, 16, 3, padding=1), nn.ReLU(), nn.Conv2d(16, 3, 3, padding=1)
        )

    def forward(self, x):
        a = self.enc(x)
        b = F.interpolate(
            self.mid(a), scale_factor=2, mode="bilinear", align_corners=False
        )
        return (x + self.dec(torch.cat([a, b], 1))).clamp(0, 1)


def synthetic(r):
    def color():
        return tuple(int(i) for i in r.integers(0, 256, 3))

    im = Image.new("RGB", (64, 64), color())
    draw = ImageDraw.Draw(im)
    for _ in range(10):
        x, y = map(int, r.integers(-20, 55, 2))
        w, h = map(int, r.integers(5, 50, 2))
        r.choice([draw.rectangle, draw.ellipse])((x, y, x + w, y + h), fill=color())
    y = np.asarray(im, dtype="f") / 255
    noise = r.normal(0, r.uniform(0.01, 0.15), y.shape)
    shading = np.asarray(
        Image.fromarray(r.normal(0, 0.065, (5, 5)).astype("f")).resize((64, 64))
    )
    return np.clip(y + noise + shading[:, :, None], 0, 1), y


def train(args):
    torch.manual_seed(42)
    torch.set_num_threads(3)
    r = np.random.default_rng(42)
    net = Generator()
    if args.resume:
        net.load_state_dict(
            torch.load(args.resume, map_location="cpu", weights_only=True)
        )
    opt = torch.optim.Adam(net.parameters(), lr=0.002)
    files = sorted((args.data / "input").glob("*.png")) if args.data else []
    if args.data and not files:
        raise ValueError("Missing input PNGs")

    def pair():
        if not files:
            return synthetic(r)
        p = r.choice(files)
        a, b = [
            Image.open(f).convert("RGB") for f in (p, args.data / "target" / p.name)
        ]
        if a.size != b.size or min(a.size) < 64:
            raise ValueError(p)
        x, y = [int(r.integers(n - 63)) for n in a.size]
        return [np.array(im.crop((x, y, x + 64, y + 64))) / 255 for im in (a, b)]

    for step in range(1, args.steps + 1):
        x, y = [
            torch.tensor(np.stack(z), dtype=torch.float32).permute(0, 3, 1, 2)
            for z in zip(*(pair() for _ in range(8)))
        ]
        pred = net(x)
        loss = F.l1_loss(pred, y) + 0.4 * sum(
            F.l1_loss(pred.diff(dim=d), y.diff(dim=d)) for d in (2, 3)
        )
        opt.zero_grad()
        loss.backward()
        opt.step()
        if step % 100 == 0 or step == args.steps:
            print(step, loss.item(), flush=True)
            torch.save(net.state_dict(), "model.pt")
            axes = {0: "batch", 2: "height", 3: "width"}
            torch.onnx.export(
                net.eval(),
                x[:1],
                "flat.onnx",
                input_names=["rgb"],
                output_names=["flat"],
                dynamic_axes={"rgb": axes, "flat": axes},
                opset_version=17,
                dynamo=False,
            )
            net.train()


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--steps", type=int, default=1000)
    p.add_argument("--data", type=Path)
    p.add_argument("--resume")
    train(p.parse_args())
