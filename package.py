"""Create portable runtime. Pass --base to stage before building setup."""

import sys
import zipfile
from pathlib import Path

wheels, embed, out = map(Path, sys.argv[1:4])
prefix = "FlatVector/runtime/"
with zipfile.ZipFile(out, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=3) as z:
    with zipfile.ZipFile(embed) as py:
        for f in py.namelist():
            z.writestr(prefix + f, py.read(f))
    for p in sorted(wheels.rglob("*")):
        if not p.is_file():
            continue
        name = p.relative_to(wheels).as_posix()
        if name.startswith(
            (
                "PySide6/qml/",
                "PySide6/examples/",
                "PySide6/translations/",
                "bin/",
                "openvino_telemetry/",
            )
        ):
            continue
        if p.suffix in (".pyi", ".pyc", ".lib"):
            continue
        z.write(p, prefix + name)
    for f in [
        "boot.py",
        "app.py",
        "book.py",
        "book_dialog.py",
        "engine.py",
        "flat.onnx",
        "studio.onnx",
        "studio.py",
        "tuning.json",
        "pix2pix.py",
    ]:
        z.write(f, prefix + f)
    for p in Path("turbo").iterdir():
        if p.is_file() and p.suffix != ".bin":
            z.write(p, prefix + p.as_posix())
    for f in ["FlatVector.exe", "README.md"]:
        z.write(f, "FlatVector/" + f)
if "--base" not in sys.argv:
    from finish_package import finish

    finish(out)
