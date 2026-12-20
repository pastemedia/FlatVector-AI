import os

os.environ["QT_QPA_PLATFORM"] = "offscreen"
import tempfile, unittest, io
from pathlib import Path
from xml.etree import ElementTree as ET
from unittest.mock import patch
import numpy as np
from PIL import Image, ImageDraw
from app import Window, QApplication, QFileDialog
from book import Page, DEFAULT, LINE, load_palette, save_palette, extract, levels
from book_dialog import BookDialog
from engine import palette, render


class BookTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.app = QApplication.instance() or QApplication([])

    def test_tones(self):
        px = np.repeat(np.arange(256, dtype=np.uint8)[:, None], 3, axis=1)
        for t in (1, 2, 3):
            y = levels(px, t, t)
            self.assertEqual(len(np.unique(y, axis=0)), t)

    def test_book(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            hero = Image.new("RGBA", (100, 100))
            d = ImageDraw.Draw(hero)
            d.ellipse((30, 5, 70, 45), fill="red")
            d.rectangle((24, 45, 76, 95), fill="navy")
            path = root / "hero.png"
            hero.save(path)
            pages = []
            for i, color in enumerate(["white", "beige"]):
                im = Image.new("RGB", (280, 200), color)
                ImageDraw.Draw(im).rectangle((0, 140, 280, 200), fill="green")
                f = root / f"page{i}.png"
                im.save(f)
                pages.append(str(f))
            colors = extract(hero, 8) + ("#FFFFFF", "#008000")
            save_palette(root / "colors.json", colors)
            locked = load_palette(root / "colors.json")
            w = Window()
            self.assertEqual(w.style.currentText(), DEFAULT)
            w.page = Page(2, True, locked, str(path))
            dialog = BookDialog(w, w.page, (), 30)
            self.assertEqual(dialog.result_page(), w.page)
            with (
                patch.object(QFileDialog, "getOpenFileNames", return_value=(pages, "")),
                patch.object(QFileDialog, "getExistingDirectory", return_value=tmp),
                patch.object(w, "error", side_effect=AssertionError),
            ):
                w.batch()
                self.assertTrue(w.job.wait(30000))
                self.app.processEvents()
            groups = []
            for i in (0, 1):
                svg = (root / f"page{i}.svg").read_text()
                self.assertTrue(set(palette(svg)) <= set(locked))
                group = ET.fromstring(svg).find(".//*[@id='recurring-character']")
                self.assertIsNotNone(group)
                groups.append(ET.tostring(group))
                img = Image.open(io.BytesIO(render(svg)))
                self.assertEqual(img.getpixel((140, 105))[:3], (255, 0, 0))
            self.assertEqual(groups[0], groups[1])
            w.style.setCurrentText(LINE)
            svg = w.process(Path(pages[0]), w.settings())[2]
            self.assertEqual(set(palette(svg)), {"#FFFFFF", "#000000"})
            w.close()
