import io
import os
import tempfile
import unittest

os.environ["QT_QPA_PLATFORM"] = "offscreen"
from unittest.mock import patch

import numpy as np
from PIL import Image, ImageDraw

from app import QApplication, QColor, QColorDialog, QFileDialog, Window
from engine import PRESETS, Engine, flatten, palette, render, trace


class Test(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.app = QApplication([])
        cls.engine = Engine()
        cls.im = Image.new("RGBA", (121, 113), "white")
        draw = ImageDraw.Draw(cls.im)
        draw.ellipse((20, 10, 100, 95), fill="orange")
        draw.rectangle((50, 40, 75, 75), fill="navy")

    def test_presets(self):
        for style, (n, d, s) in PRESETS.items():
            with self.subTest(style=style):
                prep = self.engine.prepare(self.im, style, False)
                flat = flatten(self.im, prep, style, n, s, True)
                svg = trace(flat, d, s)
                self.assertTrue(0 < len(palette(svg)) <= n)
                self.assertNotIn("<image", svg)
                png = Image.open(io.BytesIO(render(svg)))
                self.assertEqual(png.size, self.im.size)
                self.assertEqual(png.getpixel((0, 0))[3], 0)
                self.assertEqual(png.getpixel((60, 60))[3], 255)

    def test_tiles(self):
        im = np.random.default_rng(42).integers(0, 256, (73, 543, 3), dtype=np.uint8)
        arr, _ = self.engine.infer(im, False)
        self.assertEqual(arr.shape, im.shape)
        rgba = Image.fromarray(im).convert("RGBA")
        self.assertLessEqual(
            len(
                palette(
                    trace(
                        flatten(rgba, (im, arr, "CPU"), "Product", 8, 50, False), 50, 50
                    )
                )
            ),
            8,
        )

    def test_ui(self):
        with tempfile.TemporaryDirectory() as temp:
            path = temp + "/example.png"
            self.im.save(path)
            w = Window()
            w.load(path)
            w.generate()
            self.assertTrue(w.job.wait(15000))
            self.app.processEvents()
            original = w.svg
            with patch.object(QColorDialog, "getColor", return_value=QColor("#00ffff")):
                w.replace(palette(original)[0])
            self.assertNotEqual(w.svg, original)
            w.history(-1)
            self.assertEqual(w.svg, original)
            w.history(1)
            self.assertIn("#00ffff", w.svg)
            with (
                patch.object(
                    QFileDialog, "getOpenFileNames", return_value=([path], "")
                ),
                patch.object(QFileDialog, "getExistingDirectory", return_value=temp),
            ):
                w.batch()
                self.assertTrue(w.job.wait(15000))
                self.app.processEvents()
                self.assertTrue(os.path.isfile(temp + "/example.svg"))
            w.close()
