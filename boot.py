import ctypes
import os
import runpy
import traceback
from pathlib import Path

base = Path(__file__).resolve().parent
try:
    os.chdir(base)
    handles = [
        os.add_dll_directory(str(base / p))
        for p in ["PySide6", "onnxruntime/capi", "shiboken6", "openvino/libs"]
    ]
    os.environ["QT_QPA_PLATFORM_PLUGIN_PATH"] = str(base / "PySide6/plugins/platforms")
    runpy.run_module("app", run_name="__main__")
except Exception:
    ctypes.windll.user32.MessageBoxW(
        None, traceback.format_exc(), "FlatVector startup", 16
    )
