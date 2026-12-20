# FlatVector AI Books • Windows x64
**Powered by Stability AI**

Extract the whole ZIP to a short local path such as C:\FlatVector. Open FlatVector.exe directly or run Install.exe from the extracted directory to copy the program to the current user's Programs folder. Allow about 4 GB for each extracted or installed copy. To uninstall an installed copy, open %LOCALAPPDATA%\Programs\FlatVectorBooks\Uninstall.exe. The binaries are unsigned. Windows N editions may need Media Feature Pack for OpenCV.

The app reads the bundled model files directly. It has no model downloader, login, update service or cloud conversion. The first full-model conversion checks the 2.84 GB weights and compiles the graph, which can take several minutes. A machine with 16 GB RAM and a recent x64 processor is recommended. Close competing memory-intensive applications first.

## Book illustration

Open the source artwork and select Semi-flat Education (default), Textbook Flat, Children's Storybook, Editorial Illustration, Educational Diagram or Colouring Book. The last two bypass the generative model to keep the source geometry. Colouring Book traces contrast edges in black and white. Check for open lines, unintended marks and fine lettering before printing.

For 4 GB GPUs the default is Lightweight DirectML with CPU fallback. This uses the small ONNX model, with two-tone shading by default and three tones in Storybook. Book settings lets you override the tone count and outline strong edges. Flat fills and shading follow the light and dark areas already present in the input. Avoid using Turbo for accurate lettering or faces.

1. Generate a representative page, adjust SVG fills, then open Book settings and choose From current SVG. Alternatively choose From reference and load a colour guide. Save palette to a JSON file to reuse it across sessions. A locked palette restricts all pages to those colours, overriding shading and colour count. Colouring Book always uses black and white.
2. To repeat a character, choose a transparent PNG in Book settings. Position it with horizontal centre, feet position from the top, and height as percentages of the page. The app fits it inside the page and traces it as a separate SVG group named recurring-character. The same pose is reused. Different poses require corresponding artwork. The palette and placement stay active for the current session. Regenerate after changes.
3. Batch SVG uses the same settings on all selected backgrounds. Without a palette lock the background and character receive separate colour budgets. Files are RGB. Soft-proof for the intended printing process in your layout editor.

## Studio flat • additional style

This preset uses a small residual CNN fine-tuned on 2,400 generated shading-to-flat pairs inspired by the desk illustration. The photo or the full Turbo result passes through studio.onnx, then a 22-colour palette limits shading and texture. The reference guided the design by eye. Its pixels were not used as training data. The Pix2Pix-Turbo weights remain unchanged. The palette intentionally changes colours, including blues and skin tones. To retain more source colours use the original Flat illustration preset. For faithful layout select Lightweight CPU. For reinterpretation use Turbo with a short subject such as "home office with books and a desk lamp".

Developers can run python train_studio.py and python evaluate_studio.py from the source directory. The test compares the original and adapted CNNs using the same palette on synthetic shapes, not real photo pairs.

## Engine selection

* Auto uses Pix2Pix-Turbo on an OpenVINO-compatible Intel GPU. If unavailable, it uses the small CPU model. Check the status bar after conversion. Hover over it for a fallback reason.
* Pix2Pix-Turbo • CPU runs the full model even on a computer without an Intel GPU. This is slower. A runtime or integrity error switches to the small CPU model.
* Lightweight • CPU runs the bundled 111 KB ONNX model. Lightweight • DirectML requests acceleration for that same small model on supported Windows GPUs. NVIDIA and AMD cards do not accelerate the full model in this release.
* Logo bypasses AI. The Auto illustration preset also bypasses AI for images with up to 256 colours unless a subject is supplied. Select Flat illustration to always attempt the selected engine.

## Conversion

Open or drop an image. For a Turbo conversion, enter a short English subject with the desired colours, such as "red bicycle". The engine uses an edge sketch and a fixed flat illustration prompt. It can change details, colours, faces and text. Use Logo or Lightweight for fidelity. This is a general sketch model, without dedicated flat-art fine-tuning.

Choose the output size and preset, then Generate SVG. The original aspect ratio is preserved. The Turbo graph works at 512 pixels square with padding. Higher processing sizes resize its output before tracing. Switch between Compare, Original, Flat artwork and Vector. Zoom with the mouse wheel and drag to pan. Change an individual SVG fill by clicking its colour chip. Undo and Redo apply to recolouring only. Regenerating or loading a new image resets edits. Export the current result as SVG or PNG.

Use Batch SVG for multiple files. A subject, if supplied, applies to the whole batch. Existing destination files are skipped and reported. The solid background option removes corner-connected areas of similar colour. It may remove foreground objects touching corners. Alpha is thresholded at 128. Text is traced as shapes. Maximum input size is 80 megapixels.

## Model and licensing

The model is the third-party OpenVINO export of Pix2Pix-Turbo at https://huggingface.co/rippertnt/pix2pix-turbo-ov/tree/8604d7fd26f3e1ab0bde7c13711d5127f2d8c9f8 . See runtime/turbo/Notice.txt and LICENSE.md. Check applicable rights before redistribution. The SD-Turbo Community License requires registration for commercial use and has an annual revenue threshold of US $1 million. See https://stability.ai/community-license for details.

Qt and PySide6 6.8.3 are dynamically loaded under LGPLv3. Compatible rebuilt libraries may be substituted. Source is available at https://download.qt.io/archive/qt/6.8/6.8.3/ and https://download.qt.io/official_releases/QtForPython/ . OpenVINO is Apache-2.0. VTracer is MIT or Apache-2.0. Other notices are in the package metadata.

## Building from source

Use Python 3.12 and requirements-dev.txt. Copy pix2pix-turbo.bin from the extracted package's runtime/turbo into the source turbo directory. Run python app.py or python -m unittest -v. Set TEST_TURBO=1 to include the full CPU inference test. The training and tuning scripts apply only to the synthetic lightweight model. The application does not train at runtime.

For Windows packaging, install requirements.txt with pip --target wheels --no-compile on Windows x64. Include LGPL-3 and GPL-3 license texts in wheels. Use the official Python 3.12.10 x64 embedded ZIP as embed.zip, Zig 0.13 and NSIS 3.11.

    python -m ziglang cc -target x86_64-windows-gnu -municode -Wl,--subsystem,windows -Os launcher.c -o FlatVector.exe
    python package.py wheels embed.zip ../FlatVector-Turbo.zip --base
    python stage.py ../FlatVector-Turbo.zip
    makensis setup.nsi
    python finish_package.py ../FlatVector-Turbo.zip

Use a fresh output archive for every build. Validate installer, GPU selection, design editor imports and offline operation on Windows before production deployment.

### Getting the full Turbo model from a source checkout

The default lightweight engine works with the included ONNX models. For full Turbo inference and Windows packaging, place [the pinned OpenVINO weights](https://huggingface.co/rippertnt/pix2pix-turbo-ov/resolve/8604d7fd26f3e1ab0bde7c13711d5127f2d8c9f8/pix2pix-turbo.bin) in `turbo/pix2pix-turbo.bin` before going offline. The expected SHA-256 is `bc927b1f1b32375e6bd123bcdca16d50181fd1cc14854579c70377e2d1bc0928`. See [the model licence](turbo/LICENSE.md) and [attribution](turbo/Notice.txt).
