# GPU & Render Runtime (Rust)

Rust rendering stack: weave-rt device model, WGPU-shaped API, HLSL-to-QSL shader compiler, firmware layer, demos, WATT runtime and wave translator.

> One repository, one subproject. Part of a fine-grained portfolio extracted
> from the WeaveSummer monorepo (source commit `a68ec4a0ce57ee1e455592095faafa563aa9da41`).

## What is in here

| Component | Files | Size |
|---|---:|---:|
| `watt-rt` | 36 | 823 KiB |
| `weave-shader` | 17 | 280 KiB |
| `weave-rt` | 18 | 130 KiB |
| `wave-translator` | 20 | 76 KiB |
| `weave-demo` | 5 | 53 KiB |
| `weave-fw` | 11 | 37 KiB |
| `weave-wgpu` | 8 | 33 KiB |
| `qcviz-rs` | 2 | 8 KiB |
| `(root)` | 1 | 0 KiB |

118 files, 1.4 MiB.

## Quick start

```bash
git clone https://github.com/yuhang997613/render-runtime.git
cd render-runtime
python verify.py
```

## Verification

`python verify.py` checks every file hash in `PROVENANCE.json`, compiles the
Python sources and resolves README links. CI runs the same check.

## Provenance

Extracted from the WeaveSummer monorepo at commit `a68ec4a0ce57ee1e455592095faafa563aa9da41`. Every file's
source path, source hash and export hash is recorded in `PROVENANCE.json`.

## License

MIT.
