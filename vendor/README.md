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
  wheels `nvidia-cuda-runtime`, `nvidia-cuda-cccl` and `nvidia-cuda-crt`
  13.3.x (CUDA 13 moved the `crt/` headers, e.g. `crt/mma.h`, into their own
  wheel; without them the first matrix kernel fails to compile). The exe sets
  `CUDA_PATH` to it when `CUDA_PATH` is not already set.
- `VFORGE_DEVICE=cuda` selects the backend.

# vendor/cubecl-environment

[cubecl-environment](https://github.com/tracel-ai/cubecl) 0.11.1 (MIT OR
Apache-2.0), patched in `Cargo.toml` through `[patch.crates-io]`.

**The change:** `src/persistence/turso.rs`, `open_database`: the cache
database is opened with `experimental_multiprocess_wal(!cfg!(windows))`
instead of `true`.

**Why:** Turso's Windows IO backend does not support the multi-process WAL.
Every open fell back to read-only on an empty file and failed with "no such
table: meta", so compiled kernels and autotune results were kept in memory
only. A CUDA run then compiled its kernels (about 20 minutes) every time.
`VFORGE_LOG=warn` shows such cache messages on stderr.

**Cache location:** `cubecl.toml` beside the exe (or in the working
directory) with `[compilation] cache = true` and `[environment] path =
"global"` puts it in `%LOCALAPPDATA%\cubecl`.
