"""Fine-tune the output image translator on shaded-to-flat geometry pairs."""

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image, ImageDraw
from studio import PALETTE
from train import Generator


def pair(r):
    color = lambda: "#" + str(r.choice(PALETTE))
    img = Image.new("RGB", (64, 64), color())
    d = ImageDraw.Draw(img)
    for _ in range(7):
        x, y = map(int, r.integers(-15, 58, 2))
        w, h = map(int, r.integers(6, 48, 2))
        fill = color()
        if r.random() < 0.4:
            d.ellipse((x, y, x + w, y + h), fill)
        elif r.random() < 0.5:
            d.rounded_rectangle((x, y, x + w, y + h), 2, fill)
            d.line((x + 2, y + 3, x + w - 2, y + 3), color(), 1)
        else:
            d.polygon([(x, y), (x + w, y), (x + w - 5, y + h), (x - 5, y + h)], fill)
        if r.random() < 0.35:
            d.line((x, y, x + w, y + h), color(), int(r.integers(1, 4)))
    target = np.array(img, dtype="f") / 255
    gradient = np.asarray(
        Image.fromarray(r.normal(0, 0.085, (4, 4)).astype("f")).resize((64, 64))
    )
    src = (
        target
        + gradient[:, :, None]
        + r.normal(0, 0.034, target.shape)
        + r.normal(0, 0.035, (1, 1, 3))
    )
    return np.clip(src, 0, 1), target


def batch(r, n=6):
    return [
        torch.tensor(np.stack(a), dtype=torch.float32).permute(0, 3, 1, 2)
        for a in zip(*(pair(r) for _ in range(n)))
    ]


def loss(pred, y):
    return F.l1_loss(pred, y) + 0.65 * sum(
        F.l1_loss(pred.diff(dim=d), y.diff(dim=d)) for d in (2, 3)
    )


if __name__ == "__main__":
    torch.set_num_threads(3)
    torch.manual_seed(15)
    net = Generator()
    net.load_state_dict(torch.load("model.pt", map_location="cpu", weights_only=True))
    opt = torch.optim.Adam(net.parameters(), lr=0.00065)
    r = np.random.default_rng(303)
    a, b = batch(np.random.default_rng(888), 64)
    best = float("inf")
    for step in range(401):
        if step % 50 == 0:
            with torch.no_grad():
                score = loss(net(a), b).item()
            print(step, score, flush=True)
            if score < best:
                best = score
                torch.save(net.state_dict(), "studio.pt")
        if step == 400:
            break
        x, y = batch(r)
        opt.zero_grad()
        loss(net(x), y).backward()
        opt.step()
    net.load_state_dict(torch.load("studio.pt", weights_only=True))
    axes = {0: "batch", 2: "height", 3: "width"}
    torch.onnx.export(
        net.eval(),
        a[:1],
        "studio.onnx",
        input_names=["rgb"],
        output_names=["flat"],
        dynamic_axes={"rgb": axes, "flat": axes},
        opset_version=17,
        dynamo=False,
    )
