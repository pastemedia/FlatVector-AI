import sys
from numpy import asarray
import traceback
from pathlib import Path

from PIL.ImageQt import ImageQt
from PySide6.QtCore import Qt, QThread, Signal
from PySide6.QtGui import QColor, QPainter, QPixmap
from PySide6.QtWidgets import (
    QApplication,
    QCheckBox,
    QColorDialog,
    QComboBox,
    QFileDialog,
    QGraphicsScene,
    QGraphicsView,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QMainWindow,
    QMessageBox,
    QProgressBar,
    QPushButton,
    QSlider,
    QSpinBox,
    QVBoxLayout,
    QWidget,
)

from pix2pix import MODES
from PIL import Image
from book import BOOK, DEFAULT, LINE, Page, place, insert_character
from book_dialog import BookDialog
from studio import STYLE, RGB
from engine import PRESETS, Engine, flatten, palette, read, render, trace

FILTER = "Images (*.jpg *.jpeg *.png *.webp *.bmp *.tif *.tiff)"


class Work(QThread):
    done = Signal(object)
    progress = Signal(str)

    def __init__(self, fn):
        super().__init__()
        self.fn = fn

    def run(self):
        try:
            self.done.emit(self.fn(self.progress.emit))
        except BaseException:
            self.done.emit(traceback.format_exc())


class Canvas(QGraphicsView):
    def __init__(self):
        super().__init__()
        self.setScene(QGraphicsScene(self))
        self.setDragMode(QGraphicsView.ScrollHandDrag)
        self.setRenderHint(QPainter.SmoothPixmapTransform)
        self.setTransformationAnchor(QGraphicsView.AnchorUnderMouse)

    def showImage(self, p):
        self.scene().clear()
        self.scene().addPixmap(p)
        self.setSceneRect(self.scene().itemsBoundingRect())
        self.fit()

    def fit(self):
        self.fitInView(self.sceneRect(), Qt.KeepAspectRatio)

    def wheelEvent(self, e):
        f = 1.18 if e.angleDelta().y() > 0 else 1 / 1.18
        if 0.01 < self.transform().m11() * f < 100:
            self.scale(f, f)

    def resizeEvent(self, e):
        super().resizeEvent(e)
        self.fit()


class Window(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("FlatVector AI  •  Book edition")
        self.resize(1160, 760)
        self.setAcceptDrops(True)
        self.engine = Engine()
        self.path = self.source = self.svg = self.job = None
        root = QWidget()
        self.setCentralWidget(root)
        outer = QVBoxLayout(root)
        outer.setContentsMargins(22, 20, 22, 16)
        bar = QHBoxLayout()
        outer.addLayout(bar)

        def button(layout, label, fn):
            b = QPushButton(label)
            b.clicked.connect(fn)
            layout.addWidget(b)
            return b

        bar.addWidget(QLabel('<b style="font-size:20pt">FlatVector</b>  AI'))
        bar.addStretch()
        button(bar, "Open image", self.openFile)
        button(bar, "Batch SVG", self.batch)
        button(bar, "Undo", lambda: self.history(-1))
        button(bar, "Redo", lambda: self.history(1))
        button(bar, "Export PNG", lambda: self.save("png"))
        button(bar, "Export SVG", lambda: self.save("svg")).setObjectName("primary")
        main = QHBoxLayout()
        outer.addLayout(main, 1)
        center = QVBoxLayout()
        main.addLayout(center, 1)
        row = QHBoxLayout()
        center.addLayout(row)
        self.mode = QComboBox()
        self.mode.addItems(["Compare", "Original", "Flat artwork", "Vector"])
        self.mode.currentIndexChanged.connect(self.preview)
        row.addWidget(self.mode)
        self.split = QSlider(Qt.Horizontal)
        self.split.setRange(0, 100)
        self.split.setValue(50)
        self.split.valueChanged.connect(self.preview)
        row.addWidget(self.split)
        self.canvas = Canvas()
        button(row, "Fit", self.canvas.fit)
        center.addWidget(self.canvas, 1)
        self.canvas.scene().addText(
            "Drop a photo or illustration here"
        ).setDefaultTextColor(QColor("#aab8ce"))
        self.colors = QHBoxLayout()
        self.colors.setSpacing(2)
        center.addLayout(self.colors)
        panel = QWidget()
        panel.setFixedWidth(285)
        main.addWidget(panel)
        side = QVBoxLayout(panel)
        side.setSpacing(6)
        side.addWidget(QLabel("<b>ILLUSTRATION</b>"))
        self.style = QComboBox()
        self.style.addItems(list(PRESETS))
        side.addWidget(self.style)
        self.size = QComboBox()
        self.size.addItems(["512", "1024", "2048"])
        self.size.setCurrentIndex(1)
        side.addWidget(QLabel("Maximum edge • px"))
        side.addWidget(self.size)
        self.controls = []
        self.sliders = []
        for title, low, high in [
            ("Colours", 2, 64),
            ("Detail", 0, 100),
            ("Smoothness", 0, 100),
        ]:
            side.addWidget(QLabel(title))
            pair = QHBoxLayout()
            side.addLayout(pair)
            slider = QSlider(Qt.Horizontal)
            box = QSpinBox()
            for widget in [slider, box]:
                widget.setRange(low, high)
                pair.addWidget(widget)
            slider.valueChanged.connect(box.setValue)
            box.valueChanged.connect(slider.setValue)
            self.controls.append(box)
            self.sliders.append(slider)
        self.style.currentTextChanged.connect(self.defaults)
        self.page = Page()
        self.book_button = button(row, "Book settings", self.configure_book)
        self.defaults(DEFAULT)
        self.bg = QCheckBox("Remove solid background")
        self.backend = QComboBox()
        self.backend.addItems(MODES)
        self.backend.setCurrentIndex(3)
        self.subject = QLineEdit()
        self.subject.setMaxLength(100)
        self.subject.setPlaceholderText("Subject, e.g. red bicycle")
        self.subject.setToolTip(
            "English description for Pix2Pix-Turbo only. Logo mode bypasses generation."
        )
        self.backend.currentIndexChanged.connect(
            lambda i: self.subject.setEnabled(i < 2)
        )
        self.subject.setEnabled(False)
        side.addWidget(self.bg)
        side.addWidget(QLabel("<b>ENGINE</b>"))
        side.addWidget(self.backend)
        side.addWidget(self.subject)
        side.addWidget(QLabel("Powered by Stability AI"))
        side.addStretch()
        button(side, "Generate SVG", self.generate).setObjectName("primary")
        self.status = QLabel("Ready   /   All processing stays on this device")
        outer.addWidget(self.status)
        self.busy = QProgressBar()
        self.busy.setRange(0, 0)
        self.busy.setFixedHeight(4)
        outer.addWidget(self.busy)
        self.busy.hide()
        self.setStyleSheet("""
        QWidget{background:#192131;color:#e2eaf7;font:10pt 'Segoe UI'}
        QGraphicsView{background:#101623;border:1px solid #39445a;border-radius:10px}
        QPushButton,QComboBox,QSpinBox,QLineEdit{background:#29364d;border:1px solid #394962;border-radius:6px;padding:9px}
        QPushButton:hover{background:#405675}
        QPushButton#primary{background:#65e1bc;color:#102b2a;font-weight:bold}
        QSlider::groove:horizontal{height:5px;background:#35465c}
        QSlider::handle:horizontal{background:#65e1bc;width:14px;margin:-5px 0;border-radius:7px}
        """)

    def configure_book(self):
        dialog = BookDialog(
            self, self.page, palette(self.svg or ""), self.controls[0].value()
        )
        if dialog.exec():
            self.page = dialog.result_page()
            self.book_button.setText(
                "Book settings •" if self.page != Page() else "Book settings"
            )
            self.status.setText(
                "Book settings updated. Generate to apply to this page."
            )

    def defaults(self, s):
        if hasattr(self, "book_button"):
            self.book_button.setEnabled(s in BOOK)
        for widget in (self.controls[0], self.sliders[0]):
            widget.setEnabled(s != LINE)

        self.controls[0].setMaximum(len(RGB) if s == STYLE else 64)
        self.sliders[0].setMaximum(self.controls[0].maximum())
        for box, val in zip(self.controls, PRESETS[s]):
            box.setValue(val)

    def dragEnterEvent(self, e):
        if self.centralWidget().isEnabled() and e.mimeData().hasUrls():
            e.acceptProposedAction()

    def dropEvent(self, e):
        if self.centralWidget().isEnabled():
            self.load(e.mimeData().urls()[0].toLocalFile())

    def openFile(self):
        self.load(QFileDialog.getOpenFileName(self, "Open", "", FILTER)[0])

    def load(self, path):
        if not path:
            return
        try:
            im = read(path, int(self.size.currentText()))
        except Exception as e:
            return self.error(e)
        self.path, self.source, self.svg = Path(path), im, None
        self.loaded = int(self.size.currentText())
        self.swatches()
        self.preview()
        self.status.setText(self.path.name + "   /   Choose a preset and generate")

    def error(self, e):
        QMessageBox.warning(self, "FlatVector", str(e))

    def settings(self):
        return (
            self.style.currentText(),
            int(self.size.currentText()),
            *[b.value() for b in self.controls],
            self.bg.isChecked(),
            self.backend.currentIndex(),
            self.subject.text().strip(),
            self.page,
        )

    def process(self, path, settings):
        style, size, n, d, s, bg, backend, subject, page = settings
        im = (
            self.source
            if path == self.path and size == getattr(self, "loaded", None)
            else read(path, size)
        )
        prepared = self.engine.prepare(im, style, backend=backend, subject=subject)
        flat = flatten(im, prepared, style, n, s, bg, page=page)
        svg = trace(flat, d, s)
        if style in BOOK and page.character:
            art = read(page.character, 2048)
            layer = place(Image.new("RGBA", im.size), art, page)
            direct = (asarray(layer.convert("RGB")),) * 2 + ("Direct",)
            overlay = flatten(layer, direct, style, n, s, False, page=page)
            svg = insert_character(svg, trace(overlay, max(95, d), s))
            flat.alpha_composite(overlay)
        return im, flat, svg, prepared[2]

    def run(self, fn):
        if self.job and self.job.isRunning():
            return
        self.centralWidget().setEnabled(False)
        self.status.setText("Processing locally…")
        self.busy.show()
        self.job = Work(fn)
        self.job.progress.connect(self.status.setText)
        self.job.done.connect(self.finish)
        self.job.start()

    def generate(self):
        if not self.path:
            return self.openFile()
        cfg = self.settings()
        self.run(lambda progress: self.process(self.path, cfg))

    def finish(self, result):
        self.centralWidget().setEnabled(True)
        self.busy.hide()
        self.status.setText("Ready")
        if isinstance(result, str):
            return self.error(result)
        if isinstance(result, list):
            self.status.setText(result[0])
            if len(result) > 1:
                self.error("\n".join(result[1:11]))
            return
        self.source, self.flat, self.svg, self.device = result
        self.status.setToolTip(self.engine.last_error)
        self.loaded = int(self.size.currentText())
        self.stack = [self.svg]
        self.pos = 0
        self.updateSvg()

    def updateSvg(self):
        self.svg = self.stack[self.pos]
        self.png = render(self.svg)
        self.swatches()
        self.preview()
        self.status.setText(
            f"{self.device}   /   {len(palette(self.svg))} colours   /   {self.svg.count('<path')} paths   /   {len(self.svg) / 1024:.1f} KB   /   Click a colour to replace it"
        )

    def swatches(self):
        while self.colors.count():
            self.colors.takeAt(0).widget().deleteLater()
        for c in palette(self.svg or ""):
            b = QPushButton()
            b.setMinimumWidth(1)
            b.setFixedHeight(26)
            b.setStyleSheet(f"background:{c};padding:0;border-radius:3px")
            b.setToolTip(c)
            b.clicked.connect(lambda _, c=c: self.replace(c))
            self.colors.addWidget(b)

    def replace(self, c):
        new = QColorDialog.getColor(QColor(c), self)
        if new.isValid():
            self.stack = self.stack[: self.pos + 1] + [
                self.svg.replace('fill="' + c + '"', 'fill="' + new.name() + '"')
            ]
            self.history(1)

    def history(self, delta):
        if self.svg and 0 <= self.pos + delta < len(self.stack):
            self.pos += delta
            self.updateSvg()

    def preview(self):
        if self.source is None:
            return
        p = QPixmap.fromImage(ImageQt(self.source))
        mode = self.mode.currentIndex()
        if self.svg and mode != 1:
            if mode == 2:
                p = QPixmap.fromImage(ImageQt(self.flat))
            else:
                v = QPixmap()
                v.loadFromData(self.png)
                if mode == 3:
                    p = v
                else:
                    cut = p.width() * self.split.value() // 100
                    painter = QPainter(p)
                    painter.setCompositionMode(QPainter.CompositionMode_Source)
                    painter.setClipRect(cut, 0, p.width(), p.height())
                    painter.drawPixmap(0, 0, v)
                    painter.setPen(QColor("#65e1bc"))
                    painter.drawLine(cut, 0, cut, p.height())
                    painter.end()
        self.canvas.showImage(p)

    def save(self, ext):
        if not self.svg:
            return self.error("Generate the illustration first.")
        path = QFileDialog.getSaveFileName(
            self,
            "Export",
            str(self.path.with_name(self.path.stem + "-flat." + ext)),
            f"{ext.upper()} (*.{ext})",
        )[0]
        if path:
            try:
                Path(path).write_bytes(self.png if ext == "png" else self.svg.encode())
            except OSError as e:
                self.error(e)

    def batch(self):
        files = QFileDialog.getOpenFileNames(self, "Batch", "", FILTER)[0]
        if not files:
            return
        folder = QFileDialog.getExistingDirectory(self, "Output folder")
        if not folder:
            return
        cfg = self.settings()

        def task(progress):
            errors = []
            devices = set()
            for i, f in enumerate(files, 1):
                progress(f"{i} / {len(files)}   {Path(f).name}")
                try:
                    _, _, svg, device = self.process(Path(f), cfg)
                    devices.add(device)
                    with (Path(folder) / (Path(f).stem + ".svg")).open(
                        "x", encoding="utf8"
                    ) as out:
                        out.write(svg)
                except BaseException as e:
                    errors.append(f"{f}: {e}")
            return [
                f"Saved {len(files) - len(errors)} of {len(files)} SVGs • "
                + ", ".join(sorted(devices))
            ] + errors

        self.run(task)

    def closeEvent(self, e):
        if self.job and self.job.isRunning():
            e.ignore()


if __name__ == "__main__":
    app = QApplication(sys.argv)
    window = Window()
    window.show()
    sys.exit(app.exec())
