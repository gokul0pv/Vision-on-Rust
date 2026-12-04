# Vision Forge

An own object detector — training and inference in Rust — written to replace
the Ultralytics YOLO package (AGPL-3.0) in Vision Station's per-job
"advanced" training.

## Licence position

| Piece | Source | Licence |
|---|---|---|
| Network, loss, assignment, augmentation, training loop, ONNX writer | written here | MIT OR Apache-2.0 |
| Tensor / autodiff / GPU library | [burn](https://github.com/tracel-ai/burn) 0.22.1 | MIT OR Apache-2.0 |
| Weights | trained from scratch on the job's own pictures | yours |

No Ultralytics code, no Ultralytics weights (`yolo11*.pt`, `yolo26*.pt`,
YOLOE) are used or needed. The design follows published papers (CSPNet,
PANet, FCOS, TOOD, GIoU); ideas in papers are not covered by a software
licence.

## Layout

```
src/model.rs    network (backbone, pyramid, decoupled head; sizes t n s m l)
src/assign.rs   task-aligned assignment of grid points to objects
src/data.rs     dataset loading (images/ + labels/, data.yaml), mosaic, affine, colour
src/train.rs    training loop, AdamW, warm-up + cosine, EMA, JSON-lines progress
src/eval.rs     decoding, NMS, precision / recall / mAP50 / mAP50-95
src/weights.rs  .vfm model files
src/onnx.rs     ONNX export (protobuf written by hand; batch norm folded)
src/server.rs   the window: local HTTP API + WebView2 (tao/wry)
ui/index.html   the page (plain HTML/CSS/JS, no build step)
tools/vs_bridge.py  Vision Station side: make pictures from a job, run its own test
```

## The window

`run.bat` (or `vforge` with no arguments) opens the window — a web page in
WebView2 served by the exe itself (`ui/index.html`; `VFORGE_UI_DIR=ui`
serves it from disk while editing; `vforge ui --browser` uses the browser).

1. **Pictures** — a folder in the images/labels layout, or *Make pictures*
   from a Vision Station job side: the same training pictures a Model
   teaching run makes (`tools/vs_bridge.py`, run with Vision Station's own code).
2. **Train** — size, input, epochs, batch, missing-part practice, mosaic;
   live trace and epoch table. Training runs as a child `vforge train`;
   Stop kills it, closing the window too.
3. **Check** — the model on any test picture (labels dashed), and the
   *Vision Station test*: the teaching run's own validation for this model
   and the job's current model side by side.
4. **Export** — ONNX + a small JSON (classes, input size, metrics).

Settings live in `%APPDATA%\VisionForge\settings.json`; models under
`%USERPROFILE%\VisionForge\runs`, pictures made from jobs under
`%USERPROFILE%\VisionForge\pictures`.

## Commands

```
vforge [ui] [--browser]
vforge train  --data <folder|data.yaml> --out <folder> [--size n] [--imgsz 640] [--epochs 60] [--batch 16]
vforge val    --model best.vfm --data <folder>
vforge predict --model best.vfm --image pic.png [--conf 0.25]
vforge export --model best.vfm [--out model.onnx]
vforge bench  [--size n] [--imgsz 640] [--batch 16]
```

`train` prints one JSON object per line — `start`, `batch`, `epoch`,
`export`, `done`, `error` — the same messages Vision Station's training
worker sends, so it can stand in for it. The exported ONNX has Vision
Station's detector layout: input `images` [1,3,S,S] RGB 0..1, output
`output0` [1, 4+classes, N] = centre x, centre y, width, height, class
probabilities.

`VFORGE_DEVICE` = `vulkan` (default, any modern GPU) | `wgpu` | `cpu`.

## Build (this PC: Rust GNU toolchain, no MSVC)

```
set PATH=%USERPROFILE%\.cargo\bin;%LOCALAPPDATA%\mingw-binutils\bin;%PATH%
cargo build --release
```

Traps, already handled in the repo:

* `.cargo/config.toml` links with `--no-gc-sections`. GNU ld otherwise drops
  the link sections that burn's GPU compiler (cubecl → pliron → linkme)
  registers its type interfaces in, and the first GPU kernel panics with
  *"Expected type … to implement dyn MaybeVectorizedType"*.
* burn features `autotune` and `fusion` are needed for speed (4× here).
