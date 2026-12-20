import unittest
from unittest.mock import patch
from PIL import Image
import numpy as np
from engine import Engine, flatten, palette, trace
from studio import STYLE, PALETTE


class StudioTest(unittest.TestCase):
    def test_adapt(self):
        e = Engine()
        x = np.random.default_rng(99).integers(0, 256, (117, 193, 3), dtype="uint8")
        im = Image.fromarray(x).convert("RGBA")
        with patch.object(e.turbo, "run", return_value=x):
            prep = e.prepare(im, STYLE, backend=1)
        self.assertTrue(e.studio)
        self.assertTrue(prep[2].startswith("Pix2Pix"))
        for n in [2, 8, 18]:
            out = trace(flatten(im, prep, STYLE, n, 53, False), 76, 53)
            colors = palette(out)
            self.assertTrue(0 < len(colors) <= n)
            self.assertTrue(all(c[1:].lower() in PALETTE for c in colors))
        e.prepare(im, "Flat illustration", backend=2)
        self.assertFalse(e.studio)
