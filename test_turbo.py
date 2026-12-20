import os
import unittest
from unittest.mock import patch
import io
import socket

import numpy as np
from PIL import Image, ImageDraw
from engine import Engine, flatten, trace, render, palette
from pix2pix import Turbo, condition, tokens, PACK, WEIGHTS


class TurboTests(unittest.TestCase):
    def setUp(self):
        self.image = Image.new("RGBA", (256, 160), "white")
        draw = ImageDraw.Draw(self.image)
        draw.rectangle((60, 70, 195, 135), fill="red")
        draw.polygon([(50, 70), (128, 19), (205, 70)], fill="navy")
        draw.rectangle((110, 90, 140, 135), fill="black")
        self.engine = Engine()

    def test_input(self):
        sketch, rect = condition(np.asarray(self.image.convert("RGB")))
        self.assertEqual(rect, (0, 96, 512, 320))
        self.assertEqual(sketch.shape, (1, 3, 512, 512))
        self.assertEqual(set(np.unique(sketch)), {0, 1})
        self.assertEqual(
            tokens("a photo of a cat")[0, :7].tolist(),
            [49406, 320, 1125, 539, 320, 2368, 49407],
        )
        self.assertEqual(tokens("cat " * 100).shape, (1, 77))

    def test_failure(self):
        with patch.object(Turbo, "run", side_effect=MemoryError("allocation failed")):
            prep = self.engine.prepare(self.image, "Product", backend=1)
            self.assertEqual(prep[2], "Light CPU fallback")
            self.assertIn("allocation", self.engine.last_error)
            self.assertIn(
                "<path",
                trace(flatten(self.image, prep, "Product", 8, 50, False), 70, 45),
            )

    def test_cache(self):
        with patch.object(
            Turbo, "run", return_value=np.ones((160, 256, 3), dtype=np.uint8)
        ) as run:
            for prompt in ["house", "house", "red house"]:
                self.engine.prepare(self.image, "Product", backend=0, subject=prompt)
            self.engine.prepare(self.image, "Logo", backend=0)
            self.engine.prepare(self.image, "Product", backend=2)
            self.assertEqual(run.call_count, 2)

    @unittest.skipUnless(os.getenv("TEST_TURBO") == "1", "Opt-in full model smoke test")
    def test_model(self):
        self.assertTrue((PACK / WEIGHTS).exists())
        with patch.object(
            socket.socket, "connect", side_effect=AssertionError("network attempted")
        ):
            prepared = self.engine.prepare(
                self.image, "Semi-flat Education", backend=1, subject="red house"
            )
            self.assertEqual(prepared[2], "Pix2Pix-Turbo / CPU", self.engine.last_error)
            self.assertGreater(prepared[1].std(), 5)
            flat = flatten(self.image, prepared, "Semi-flat Education", 12, 50, False)
            svg = trace(flat, 60, 45)
            self.assertLessEqual(len(palette(svg)), 12)
            self.assertNotIn("<image", svg)
            self.assertEqual(Image.open(io.BytesIO(render(svg))).size, self.image.size)
