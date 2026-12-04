# vendor/cubecl-cuda

[cubecl-cuda](https://github.com/tracel-ai/cubecl) 0.11.1 (MIT OR Apache-2.0),
patched in `Cargo.toml` through `[patch.crates-io]`.

**The change:** the LLVM/pliron PTX backend (`cubecl-llvm`) is made optional
behind a new feature `llvm`, which is off. Without it, kernels go through
CUDA C++ and NVRTC, the crate's other complete backend.

**Why:** `cubecl-llvm` links a prebuilt LLVM (`tracel-llvm-bundler`). Its
Windows bundle is built with MSVC, so it cannot link into this project's GNU
toolchain.

**Changed files:** `Cargo.toml`, `src/compiler.rs`, `src/runtime.rs` and
`src/compute/context.rs`. Each LLVM-only enum variant, match arm and import is
behind `#[cfg(feature = "llvm")]`, and `PtxVersion` is a stub without it.
Compare with the crates.io source to see the exact diff.

**What the CUDA backend needs at run time:**
- `nvrtc64_130_0.dll` and `nvrtc-builtins64_133.dll` beside the exe, from
  NVIDIA's PyPI wheel `nvidia-cuda-nvrtc` 13.3.x. Pick a version no newer
  than the driver's CUDA version (`nvidia-smi`).
- A `cuda\include` folder beside the exe, holding the `include` trees of the
  wheels `nvidia-cuda-runtime` and `nvidia-cuda-cccl` 13.3.x. The exe sets
  `CUDA_PATH` to it when `CUDA_PATH` is not already set.
- `VFORGE_DEVICE=cuda` selects the backend.
