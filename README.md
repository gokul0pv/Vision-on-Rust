# Vision on Rust

An object detector of our own, with training and inference in Rust. It
replaces the Ultralytics YOLO package (AGPL-3.0) in Vision Station's per-job
"advanced" training, the **Model teaching run**. Since December 2026 it is
Vision Station's default trainer (Settings > General > AI engine).

*(Formerly "Vision Forge". The exe is still `vforge.exe` and model files are
still `.vfm`, so models and settings made before the rename keep working.)*

![Train view](docs/images/window_train.png)

## Results

Both jobs below are real inspection jobs. Each model was tested by Vision
Station's own teaching-run test:
- Is every checked part and text found on 16 good pictures, and on copies
  with the board moved?
- When a part is painted out, is it **not** found any more?

![Results](docs/images/results.svg)

![Training curve](docs/images/training.svg)

## How it is used

![Pipeline](docs/images/pipeline.svg)

Vision Station starts `vforge train` as a child process. It reads the same
JSON-lines progress messages its Ultralytics worker sent, and installs the
exported ONNX. Vision Station looks for the exe at `models/forge/vforge.exe`,
or at the path in `VS_FORGE`. Put `WebView2Loader.dll` beside the exe.

## Status

![Status](docs/images/status.svg)

## Licence position

| Piece | Source | Licence |
|---|---|---|
| Network, loss, assignment, augmentation, training loop, ONNX writer | written here | MIT OR Apache-2.0 |
| Tensor / autodiff / GPU library | [burn](https://github.com/tracel-ai/burn) 0.22.1 | MIT OR Apache-2.0 |
| Weights | trained from scratch on the job's own pictures | yours |

No Ultralytics code is used. No Ultralytics weights (`yolo11*.pt`,
`yolo26*.pt`, YOLOE) are used or needed. The design follows published papers
(CSPNet, PANet, FCOS, TOOD, GIoU); ideas in papers are not covered by a
software licence.

## The window

| Pictures | Check |
|---|---|
| ![Pictures](docs/images/window_pictures.png) | ![Check](docs/images/window_check.png) |

`run.bat` (or `vforge` with no arguments) opens the window: a web page in
WebView2, served by the exe itself from `ui/index.html`. Set
`VFORGE_UI_DIR=ui` to serve the page from disk while editing it;
`vforge ui --browser` opens it in the browser instead.

1. **Pictures**: a folder in the images/labels layout, or *Make pictures*
   from a Vision Station job side. That makes the same training pictures a
   Model teaching run makes (`tools/vs_bridge.py`, run with Vision Station's
   own code).
2. **Train**: model size, input, epochs, batch, missing-part practice and
   mosaic, with a live trace and an epoch table. Training runs as a child
   `vforge train` process; Stop ends it, and so does closing the window.
3. **Check**: the model on any test picture (labels dashed), plus the
   *Vision Station test*, which runs the teaching run's own validation on
   this model and on the job's current model side by side.
4. **Export**: ONNX plus a small JSON (classes, input size, metrics).

![Export](docs/images/window_export.png)

The pictures in these screenshots are drawn test boards, not real ones.

Settings live in `%APPDATA%\VisionForge\settings.json`. Models go under
`%USERPROFILE%\VisionForge\runs` and pictures made from jobs under
`%USERPROFILE%\VisionForge\pictures`.

## Layout

```
src/model.rs    network (backbone, pyramid, decoupled head; sizes t n s m l)
src/assign.rs   task-aligned assignment of grid points to objects
src/data.rs     dataset loading (images/ + labels/, data.yaml), mosaic, affine, colour, erase
src/train.rs    training loop, AdamW, warm-up + cosine, EMA, JSON-lines progress
src/eval.rs     decoding, NMS, precision / recall / mAP50 / mAP50-95
src/weights.rs  .vfm model files
src/onnx.rs     ONNX export (protobuf written by hand; batch norm folded)
src/server.rs   the window: local HTTP API + WebView2 (tao/wry)
ui/index.html   the page (plain HTML/CSS/JS, no build step)
tools/vs_bridge.py  Vision Station side: make pictures from a job, run its own test
docs/images/    the pictures in this README
```

## Commands

```
vforge [ui] [--browser]
vforge train  --data <folder|data.yaml> --out <folder> [--size n] [--imgsz 640] [--epochs 60] [--batch 16] [--start model.vfm]
vforge val    --model best.vfm --data <folder>
vforge predict --model best.vfm --image pic.png [--conf 0.25]
vforge export --model best.vfm [--out model.onnx]
vforge bench  [--size n] [--imgsz 640] [--batch 16]
```

`train` prints one JSON object per line: `start`, `batch`, `epoch`,
`export`, `done` or `error`. These are the same messages Vision Station's
training worker sends, so `vforge` can stand in for it.

The exported ONNX has Vision Station's detector layout:
- input `images`: [1, 3, S, S], RGB, values 0..1
- output `output0`: [1, 4 + classes, N]: centre x, centre y, width and
  height, then each class's probability

`VFORGE_DEVICE` = `vulkan` (default, any modern GPU) | `cuda` | `wgpu` | `cpu`.

A label file may contain a line `partial`, meaning only some of that
picture's objects are labelled:
- its unlabelled places are left out of the class loss instead of being
  taught as background;
- mosaics never mix it with fully labelled pictures.

Use it for your own boards, where only the checked parts are boxed.

## Build (this PC: Rust GNU toolchain, no MSVC)

`build.bat` (what `run.bat` calls when there is no exe yet). It needs:
- the Rust GNU toolchain
- MSYS2 binutils in `%LOCALAPPDATA%\mingw-binutils`
- GCC in `%LOCALAPPDATA%\mingw-gcc` (winlibs 16.2, msvcrt build), for the C
  code of the kernel and autotune disk cache (burn feature `persistence`)

Backends: `VFORGE_DEVICE` = `vulkan` (default) | `cuda` | `wgpu` | `cpu`. CUDA
runs without a CUDA Toolkit: see [vendor/README.md](vendor/README.md) for the
patched cubecl-cuda and the files it needs beside the exe.

The repo already handles these traps:

* `.cargo/config.toml` links with `--no-gc-sections`. Otherwise GNU ld drops
  the link sections where burn's GPU compiler (cubecl → pliron → linkme)
  registers its type interfaces, and the first GPU kernel panics with
  *"Expected type … to implement dyn MaybeVectorizedType"*.
* The burn features `autotune` and `fusion` are needed for speed (4× faster
  here).
* Release builds strip symbols: 240 MB → 137 MB.
* The exe imports `WebView2Loader.dll`. `run.bat` copies the x64 loader from
  the webview2-com-sys build output into `target\release`.
