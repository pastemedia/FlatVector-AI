from pathlib import Path
from PySide6.QtWidgets import (
    QDialog,
    QFormLayout,
    QHBoxLayout,
    QLabel,
    QComboBox,
    QSpinBox,
    QPushButton,
    QCheckBox,
    QFileDialog,
    QMessageBox,
    QDialogButtonBox,
)
from book import Page, load_palette, save_palette, extract
from engine import read


class BookDialog(QDialog):
    def __init__(self, parent, page, current, n):
        super().__init__(parent)
        self.setWindowTitle("Book settings")
        self.setMinimumWidth(475)
        self.colors = page.colors
        self.character = page.character
        self.n = n
        form = QFormLayout(self)
        self.tone = QComboBox()
        self.tone.addItems(["Use preset", "Flat", "Two tones", "Three tones"])
        self.tone.setCurrentIndex(page.tones)
        form.addRow("Shading", self.tone)
        self.ink = QCheckBox("Outline strong edges")
        self.ink.setChecked(page.outlines)
        form.addRow("", self.ink)
        form.addRow(
            QLabel(
                "<b>Book palette</b> • Locked colours override shading and colour count."
            )
        )
        self.summary = QLabel()
        form.addRow(self.summary)

        def row(items):
            bar = QHBoxLayout()
            for label, fn in items:
                b = QPushButton(label)
                b.clicked.connect(fn)
                bar.addWidget(b)
            form.addRow(bar)

        row(
            [
                ("From reference", self.reference),
                ("From current SVG", lambda: self.setcolors(tuple(current))),
                ("Unlock", lambda: self.setcolors(())),
            ]
        )
        row([("Load palette", self.load), ("Save palette", self.save)])
        form.addRow(
            QLabel(
                "<b>Recurring character</b> • Use the same transparent PNG on every page."
            )
        )
        self.art = QLabel()
        form.addRow(self.art)
        row([("Choose PNG", self.choose), ("Remove", lambda: self.setart(""))])
        self.coords = []
        for label, value in [
            ("Horizontal centre", page.left),
            ("Feet position from top", page.top),
            ("Character height", page.height),
        ]:
            box = QSpinBox()
            box.setRange(5 if label == "Character height" else 0, 100)
            box.setSuffix("%")
            box.setValue(value)
            form.addRow(label, box)
            self.coords.append(box)
        buttons = QDialogButtonBox(QDialogButtonBox.Ok | QDialogButtonBox.Cancel)
        buttons.accepted.connect(self.accept)
        buttons.rejected.connect(self.reject)
        form.addRow(buttons)
        self.setcolors(page.colors)
        self.setart(page.character)

    def setcolors(self, colors):
        if len(colors) > 64:
            return QMessageBox.warning(
                self,
                "Palette",
                "Reduce the combined artwork to 64 colours or fewer first.",
            )
        self.colors = colors
        self.summary.setText(
            f"{len(colors)} locked colours" if colors else "Automatic colours per page"
        )

    def setart(self, path):
        self.character = path
        self.art.setText(Path(path).name if path else "No character overlay")

    def choose(self):
        path = QFileDialog.getOpenFileName(
            self, "Character", "", "Transparent PNG (*.png)"
        )[0]
        if path:
            self.setart(path)

    def reference(self):
        path = QFileDialog.getOpenFileName(
            self,
            "Palette reference",
            "",
            "Images (*.png *.jpg *.jpeg *.webp *.bmp *.tif *.tiff)",
        )[0]
        if path:
            try:
                self.setcolors(extract(read(path, 512), self.n))
            except Exception as e:
                QMessageBox.warning(self, "Palette", str(e))

    def load(self):
        path = QFileDialog.getOpenFileName(
            self, "Load palette", "", "Palette (*.json)"
        )[0]
        if path:
            try:
                self.setcolors(load_palette(path))
            except Exception as e:
                QMessageBox.warning(self, "Palette", str(e))

    def save(self):
        if not self.colors:
            return QMessageBox.information(
                self, "Palette", "Choose a reference or a generated SVG palette first."
            )
        path = QFileDialog.getSaveFileName(
            self, "Save palette", "book.json", "Palette (*.json)"
        )[0]
        if path:
            try:
                save_palette(path, self.colors)
            except OSError as e:
                QMessageBox.warning(self, "Palette", str(e))

    def result_page(self):
        return Page(
            self.tone.currentIndex(),
            self.ink.isChecked(),
            self.colors,
            self.character,
            *[box.value() for box in self.coords],
        )
