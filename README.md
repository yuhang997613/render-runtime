# Weave GPU — Wave Renderer, WGPU Stack & Shader Toolchain

[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

Rust crates (weave-rt, weave-wgpu, weave-shader, weave-fw, watt-rt, wave-translator, qcviz) plus the Python wave-field renderer, fusion charts, ray-tracing benchmarks and HLSL→QSL shader chain.

> **中文简介**：本仓库是 WeaveSummer 全栈计算架构拆分出的「Wave Renderer, WGPU Stack & Shader Toolchain」子项目，
> 保留原始目录布局与导入路径，以便与同系列其它仓库并排开发。

This repository is one slice of the **WeaveSummer** research portfolio — a
full-stack compute-fabric project spanning silicon, ISA, compiler, operating
system, renderer and wave-domain AI. The monorepo remains the integration
tree; this repository is the publication unit for one coherent subsystem.

## What is in here

| Component | Files | Size |
|---|---:|---:|
| `watt-rt` | 36 | 823 KiB |
| `(root)` | 14 | 302 KiB |
| `weave-shader` | 17 | 280 KiB |
| `weave-rt` | 18 | 130 KiB |
| `wave-translator` | 20 | 76 KiB |
| `weave-demo` | 5 | 53 KiB |
| `weave-fw` | 11 | 37 KiB |
| `weave-wgpu` | 8 | 33 KiB |
| `qcviz-rs` | 2 | 8 KiB |
| `qcviz_rs` | 3 | 3 KiB |

- **Imported slice**: 134 files, 1.7 MiB.
- **Tests**: 2 test modules.
- **Primary language**: Rust.

## Quick start

```bash
git clone <this-repo>
cd weave-gpu
python verify.py          # dependency-free self-check
make verify               # same, via make
```

Language-specific instructions live in [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md)
and in the per-component README files carried over from the monorepo.

## Repository layout

The original monorepo directory names are preserved verbatim, so existing
imports (`import nostos`, `include "qis_pkg.vh"`, bare top-level module names)
keep working when the repository root is on `sys.path` / `-I`.

## Dependencies on sibling WeaveSummer repositories

This slice is complete for reading and for the checks in `verify.py`. Code
paths that integrate with other subsystems expect the sibling repositories to
be checked out **next to this one** (for example `../weave-core`). Detected
cross-repo imports:

- `neurocognitive` → weave-neuro
- `pcu_wavefield_accel` → weave-rtl
- `weave_multidomain_crane` → weave-neuro
- `word2wave` → weave-neuro

See [DEPENDENCIES.md](DEPENDENCIES.md) for the full matrix and
[docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) for the module map.

## Provenance

Extracted from the WeaveSummer monorepo at commit `a68ec4a0ce57ee1e455592095faafa563aa9da41`
on 2026-11-24. Every file's SHA-256 and original path are recorded in
[PROVENANCE.json](PROVENANCE.json). Build output, datasets, model weights,
vendored toolchains and secrets were excluded by rule; see
`docs/ARCHITECTURE.md` § Provenance policy.

## License

MIT — see [LICENSE](LICENSE).
