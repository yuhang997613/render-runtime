# Weave GPU — wave-field renderer, shader toolchain and WGPU-shaped runtime

[![CI](https://github.com/yuhang997613/weave-gpu/actions/workflows/ci.yml/badge.svg)](https://github.com/yuhang997613/weave-gpu/actions/workflows/ci.yml) [![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

> Part of the **WeaveSummer** research portfolio — [all repositories](https://github.com/yuhang997613?tab=repositories).

Eight Rust crates and fourteen Python modules that make up the rendering slice of
the **WeaveSummer** research portfolio: a software model of the Weave "ZEUS"
wave-PCU device, a WGPU-shaped graphics API, an HLSL → QSL → QIS2 shader
compiler, a wave-domain runtime with ray tracing / neural upscaling / fusion
rendering, a small device firmware model, a D3D12/Vulkan command translator,
and the Python wave-field renderers that produce the performance reports.

Everything here is **research code**: it runs, it is tested, and it reports real
numbers — but nothing is a driver, nothing talks to hardware, and no crate
executes GPU machine code. See [Limitations](#limitations) before quoting a
number.

> **中文简介**：本仓库是 WeaveSummer 全栈计算架构拆分出的「Wave Renderer,
> WGPU Stack & Shader Toolchain」子系统，保留 monorepo 目录布局与导入路径。

```
  HLSL source
      │
      ├─► preprocess ─► lex ─► parse ─► reflect ─► bindings, cbuffer layout
      │                        └─► QSL generator ─► QSL text
      │                                              │
      │                       qslc (external crate)  │  lexer / HIR / MIR / LIR
      │                                              ▼
      │                                       QIS2 container
      ▼                                              │
  (watt-rt carries its own QSL front end             ▼
   and never uses this chain)          weave-rt : QisProgram::load
                                                     ▼
                                          WaveContext::execute_wave
                                                     │
                              ┌──────────────────────┴──────────────────────┐
                              ▼                                             ▼
                Rasterizer ─► framebuffer                   watt-rt : wgfx_pipeline
                (weave-demo triangle_demo)                  (WGEO / WTEX / WROP / WRT)
```

## Status at a glance

Checked on Windows, `cargo 1.96.0` / `rustc 1.96.0`, `python 3.13.5`, offline,
with the sibling `qslc` crate present as described in [Build](#build).

| Check | Result |
|---|---|
| `cargo metadata --no-deps` | **pass** with `./qslc` present, 9 packages; **fail (exit 101)** without it |
| `cargo check --workspace --all-targets` | **pass**, 0 errors, 24 warning sites (10.7 s) |
| `cargo test --workspace --exclude qslc --all-targets` | **pass**, 478 tests, 0 failed (5.1 s) |
| `cargo test --workspace --all-targets` | **fail** — only because of the external `qslc` crate's own `papers/` test |
| `python verify.py` | **PASS** (provenance, Python compile, README links) |
| Python demos | 5 of the 12 modules with a `__main__` run standalone; the other 7 import packages that live in sibling repositories |
| `cargo fmt --check` | not run — the toolchain has no `rustfmt` component; sources are provenance-locked |

The single blocking caveat is that this slice cannot resolve its own workspace
without the `qslc` crate: three crate manifests contain the provenance-locked
path dependency `qslc = { path = "../qslc" }`, which points inside this
repository. See [Build](#build) and [docs/REVIEW.md](docs/REVIEW.md) finding F1.

## What is in this repository

| Crate | Targets | Rust LOC | Tests | Depends on | Role |
|---|---|---:|---:|---|---|
| `weave-rt` | lib (`rlib`+`cdylib`) | 3,843 | 33 | `rand 0.8` | Device model: context, queues, fences, memory/eMRAM, NoC, PCU array, DRM/WDDM shims, C ABI (`ffi`), QIS2 decoder + wave executor + rasterizer |
| `weave-wgpu` | lib | 1,051 | 6 | `bitflags 2` | WebGPU-shaped API surface (adapter/device/buffer/texture/pipeline/command encoder). **Descriptor and command model only — no `wgpu` crate, no backend** |
| `weave-shader` | lib, bin `wshader`, test `qsl_dump` | 6,815 | 57 + 2 | `qslc` | HLSL subset front end (preprocessor, lexer, parser, reflector), QSL generator, optimizer, on-disk shader cache, pipeline compiler |
| `watt-rt` | lib (`rlib`+`cdylib`), test `sgemm_test` | 21,034 | 346 + 9 | `qslc`, `weave-shader`, `weave-rt` (optional feature `qis2-backend`) | The bulk of the render stack: QSL front end, shader executor, `wgfx_pipeline` (WGEO/WTEX/WROP/WRT), wave intrinsics, tensor/GEMM/FFT, wave NN/MLP, denoiser, upscaler, frame generator, Bayesian adaptive renderer, Crane wave model, scheduler, profiler |
| `weave-demo` | lib + bins `triangle_demo`, `shader_info`, `fusion_bench` | 1,162 | 6 | `weave-rt`, `weave-shader`, `watt-rt` | End-to-end demos: HLSL → QSL → QIS → ASCII framebuffer, shader introspection, fusion benchmark, e2e assertions |
| `weave-fw` | lib | 1,273 | 8 | — | Device firmware model: boot ROM + BIST, 5-domain FSM microcode, power/DVFS, thermal throttling, interrupts, mailbox, error recovery, PMU |
| `wave-translator` | lib | 2,198 | 11 | — | D3D12 and Vulkan command/pipeline/descriptor/root-signature models and a translator that emits QSL text plus a container |
| `qcviz-rs` | bin `qcviz-render` | 128 | 0 | — | Zero-dependency SVG renderer for quantum-circuit specs (`spec.txt` → `.svg`) |
| **total** | | **37,504** | **478** | | |

Non-crate directories: `qcviz_rs/` is **output**, not code — it holds
`out/circuit_bell.spec.txt`, `out/circuit_wave.spec.txt` and `out/viewer.html`
committed from an earlier `run_qcviz.py` run.

Root-level Python (14 files, 6,874 LOC):

| Module | LOC | Entry point | Needs | What it does |
|---|---:|---|---|---|
| `weave_render.py` | 906 | `python weave_render.py` | — | Wave-field 2D renderer: 6 passes (geometry/lighting/shadow/postfx/tonemap/composite), post-process stack, LOD, colour spaces, VRR, QIS op stream, resolution ladder |
| `weave_rt_render.py` | 1,226 | `python weave_rt_render.py` | `numpy` | Whitted ray tracer / Monte-Carlo path tracer / AO with BVH, 6 quality tiers, RT-vs-raster comparison |
| `weave_fusion_render.py` | 758 | `python weave_fusion_render.py` | `numpy`, `word2wave` | Bayesian wave field + Crane visual attention + heat-wave bidirectional path tracing, 6 fusion modes |
| `weave_render_pipeline_v2.py` | 507 | `python weave_render_pipeline_v2.py` | `numpy`, `word2wave` | Adaptive sampler, foveated multi-resolution, frame buffer + delta render, unified 2D/RT/fusion pipeline |
| `weave_visual_reason.py` | 600 | — | `numpy`, `word2wave` | Wave cross-attention visual reasoning, attention heat maps |
| `weave_render_benchmark.py` | 265 | — | `numpy`, `pcu_wavefield_accel` | Five-way benchmark harness over the renderers above |
| `weave_gpgpu_benchmark.py` | 542 | `python weave_gpgpu_benchmark.py` | — | Analytical roofline model: 7 workloads × CPU/GPU/Weave hardware specs |
| `weave_gaming_perf.py` | 447 | — | `numpy`, `matplotlib`, `weave_multidomain_crane` | Gaming FPS model + charts |
| `weave_fusion_charts.py` | 229 | import-time | `numpy`, `matplotlib` | Writes `charts/*.png` **at import time** |
| `watt_llm.py` | 415 | `python watt_llm.py` | — | WATT wavefield-attention LLM block: fixed-point Q8.8 ops, self-test, benchmark, H100 comparison |
| `waveflow.py` | 804 | — | `torch`, `neurocognitive` | WaveFlow model API (attention/frequency/neurocognitive waves) on PyTorch |
| `run_qcviz.py` | 80 | `python run_qcviz.py` | `truecore`, `qbase`, `circuits`, built `qcviz-render` | Circuit → base simulation → Rust SVG render chain |
| `fix_watt.py` | 7 | — | — | One-shot regex patch for a Verilog file that is **not** in this slice |
| `verify.py` | 88 | `python verify.py` | — | Repository self-check: provenance hashes, Python compile, README links |

## The render pipeline

There are four different things called "the renderer" here, and they do not
share a code path. Pick deliberately.

1. **Python wave-field renderers** (`weave_render.py` and the three modules that
   build on it). Pure-Python/numpy simulation that emits a *QIS op stream* and a
   statistics report. This is where the reports and benchmark numbers come from.
   It never executes on "hardware"; `to_qis()` is a textual listing.
2. **Rust shader pipeline** (`weave-shader` → `qslc` → `weave-rt`).
   `WeaveShaderCompiler::compile_hlsl` produces QSL, `qslc` lowers it to a QIS2
   container, `weave_rt::qis_exec::QisProgram::load` decodes it and
   `WaveContext::execute_wave` runs it. `weave-demo/triangle_demo` wires this to
   a barycentric rasterizer and prints an ASCII framebuffer.
3. **`watt-rt` graphics pipeline** (`wgfx_pipeline.rs`, 1,568 lines). WGEO
   geometry → WTEX texture → WROP blend/depth, with WRT ray tracing and eight
   render modes; outputs RGBA8 buffers. It parses QSL directly with its own
   front end (`wshader.rs`, 163 KB) rather than going through `qslc`.
4. **`weave-wgpu`**: a WGPU-shaped *description* layer — adapters, devices,
   buffers, textures, bind groups, render/compute pipelines, a command encoder
   with `WgpuCmd`s. `WeaveGpuDevice` allocates ids and tracks descriptors; it
   executes nothing.

`wave-translator` is a fifth, independent model: it records D3D12/Vulkan-shaped
commands and translates them into QSL text. Its `qis_binary` is an 8-byte header
(`0x7F 'Q' 'I' 'S'` + `u32 1`) followed by the raw QSL source — see
[docs/REVIEW.md](docs/REVIEW.md) F6. It is not a QIS2 container.

## Build

Requirements: a Rust toolchain with edition-2021 support (verified with
`rustc 1.96.0`), Python 3.9+ for the self-check. The three registry crates used
(`rand 0.8`, `bitflags 2`, plus their transitive closure) are the only external
dependencies; `cargo` can build offline from a warm registry cache.

**The workspace needs the `qslc` crate at `./qslc`.** `watt-rt`, `weave-shader`
and `weave-demo` declare `qslc = { path = "../qslc" }`; in the monorepo that path
is the real crate, in this slice `qslc` lives in its own repository
([weave-qslc](https://github.com/yuhang997613/weave-qslc)) under `qslc/`. Materialise it once:

```bash
# either copy the sibling crate, or clone/check out weave-qslc's `qslc/` here
cp -r ../weave-qslc/qslc ./qslc          # Windows: xcopy /E /I ../weave-qslc\qslc qslc

cargo metadata --no-deps --format-version 1   # 9 packages
cargo check --workspace --all-targets         # 0 errors
cargo test --workspace --exclude qslc --all-targets   # 478 passed
python verify.py                              # PASS
```

Without `./qslc`, `cargo metadata`, `cargo check` and `cargo test` all stop at
manifest load with exit 101 and
`failed to read .../weave-gpu/qslc/Cargo.toml (os error 3)`. That is a real
defect of the split, not a local misconfiguration; it is reported as F1 in
[docs/REVIEW.md](docs/REVIEW.md) and cannot be fixed from this repository,
because the three manifests that contain the path are provenance-locked.

`make` wraps the same commands: `make verify`, `make metadata`, `make check`,
`make test`, `make build`. The cargo targets assume `./qslc` is present.

## Python quickstart

The self-contained renderers need only Python (and `numpy` for the ray tracer):

```console
$ python weave_render.py
[Weave Render v2.1] ...
  Resolution: 1920x1080 (2.07 MP)
  Color: sRGB (BT.709, SDR)
  Fill Rate: 373.2 MPPS
  Passes: 8.5 MOPS/frame, 0.51 GOPS/sec
  PostFX: ['bloom', 'tonemap', 'gamma', 'contrast', 'vignette'] (1.93 MOPS)
  VRR: adaptive -> 60.0Hz
  Quality: 41 (B)
[PASS] Weave Render v2.1
```

```console
$ python weave_rt_render.py      # ~35 s: BVH build + Whitted + path trace + AO
$ python watt_llm.py             # WATT block self-test + benchmark (UTF-8 console)
$ python weave_gpgpu_benchmark.py  # analytical CPU/GPU/ZEUS roofline comparison
$ python verify.py               # repository self-check
```

Console note: the sources contain Chinese text and `watt_llm.py` prints `²`; on
a GBK console that raises `UnicodeEncodeError` (`python watt_llm.py` exits 1).
Set `PYTHONIOENCODING=utf-8` (or `chcp 65001`) and it exits 0. The other scripts
only produce mojibake, not failures.

Modules that need a sibling checkout: `waveflow.py` (`neurocognitive`,
`torch`), `weave_fusion_render.py` / `weave_render_pipeline_v2.py` /
`weave_visual_reason.py` / `weave_render_benchmark.py` (`word2wave`, and
`pcu_wavefield_accel` for the benchmark), `weave_gaming_perf.py`
(`weave_multidomain_crane`), `run_qcviz.py` (`truecore`, `qbase`, `circuits` and
a built `target/debug/qcviz-render.exe`). See
[DEPENDENCIES.md](DEPENDENCIES.md).

One import-time side effect worth knowing: **`import weave_fusion_charts`
writes four PNGs into `charts/`** because its chart generation is module-level
code, not a function. Delete the directory afterwards if you do not want it.

## Shader toolchain

`wshader` is the CLI for the HLSL front end:

```console
$ cargo run -p weave-shader --bin wshader -- in.hlsl --stage vertex --entry VSMain \
      --qsl out.qs --qis out.qis2
WSHADER-OK stage=vertex entry=VSMain qsl_bytes=172 qis_bytes=77 ms=0.7
```

A minimal vertex shader survives the whole chain (172 bytes of QSL → 77-byte
QIS2 container), and the generated QSL is readable:

```text
// weave-shader qslc-core | stage=vertex entry=VSMain
let pos: wave = wgeo(0, 0); // decl input pos: vec3 sem=POSITION
let t0: float4 = float4(pos, 1);
return t0;
barrier;
```

The supported subset is narrow, and the crate pins the gaps with tests rather
than hiding them (`weave-shader/src/lib.rs`, `test_qslc_op_coverage_gap_is_pinned`,
`test_keyword_named_registers_are_rejected_by_qslc`). Measured with `wshader`:
texture sampling fails (`wtex` arity), struct-typed entry parameters fail
(`undeclared identifier 'input.pos'`), and a resource literally named `tex`
fails (`KwTex`). Details and exact messages in
[docs/REVIEW.md](docs/REVIEW.md) F4.

Two QIS2 container versions coexist: `weave-rt` writes and accepts version
`0x0200`, the current `qslc` emits `0x0300`, and `weave-rt`'s loader rejects
every other version outright. Every QIS2 payload produced today by
`wshader` is therefore *not* loadable by the only QIS2 consumer in this slice
(F3). The committed fixtures show both sides:
`weave-shader/vertex_VSMain.qis2` is `0x0200` (loads), `fragment_PSMain.qis2` is
`0x0300` (rejected).

## Test status

478 tests across the eight crates, all green with `./qslc` present:

| Target | Tests |
|---|---:|
| `watt-rt` lib + `tests/sgemm_test.rs` | 346 + 9 |
| `weave-shader` lib + `tests/qsl_dump.rs` | 57 + 2 |
| `weave-rt` lib | 33 |
| `wave-translator` lib | 11 |
| `weave-fw` lib | 8 |
| `weave-demo` lib | 6 |
| `weave-wgpu` lib | 6 |
| `qcviz-rs` | 0 (no test module) |

`cargo test --workspace` additionally runs the external `qslc` crate's 155
tests, one of which fails by design in a split repository (it reads the
monorepo's `papers/` corpus). That failure belongs to `qslc`, not to this slice,
which is why CI and the README use `--exclude qslc`.

The tests are behavioural witnesses over the *software models*: PCU power
numbers, 5-domain FSM cycling, memory allocator invariants, QIS2 encode/decode
round-trips, PSO cache LRU, resource-state barriers, HLSL parse/reflect/generate
cases. They do not, and cannot, validate silicon behaviour.

## Limitations

- **No hardware, no driver, no GPU.** `weave-rt` models a 256×256 (65,536)
  PCU device in software; `weave-wgpu` never calls `wgpu`; `qcviz-rs` writes
  SVG. Numbers such as 260 TOPS, 4 GB eMRAM or 1.9 Gbps are model outputs.
- **The workspace does not resolve without the sibling `qslc` crate** (F1).
- **The shader chain's output is rejected by the runtime** — QIS2 `0x0300` vs
  `0x0200` (F3) — and the QSL coverage is a narrow subset (F4).
- **`weave-demo` reports success for shaders whose QIS2 step failed**: it prints
  `[OK] Vertex shader compiled: 0 bytes QIS binary` and then rasterizes with
  hand-written `HLT` programs (F5).
- **Python import graph is half-broken in this slice**: four modules fail on
  `word2wave` (one imports it directly, three transitively), one imports
  `weave_multidomain_crane`, one imports `neurocognitive`, one imports
  `truecore`/`qbase`/`circuits`; none of those are shipped here (F8).
- **Two independent QSL front ends** (`weave-shader` uses `qslc`; `watt-rt`
  re-implements one in `wshader.rs`) and **two independent graphics pipelines**
  (`weave-wgpu` descriptors, `watt-rt` wgfx) — neither pair is reconciled (F9).
- **Sources are not rustfmt-formatted** and the toolchain here has no `rustfmt`;
  formatting was not applied because the sources are provenance-locked.
- The Python renderers are **single-threaded**; only `numpy` vectorises. There is
  no thread spawn anywhere in the Rust crates either (F10).

## Provenance

Extracted from the WeaveSummer monorepo at commit
`a68ec4a0ce57ee1e455592095faafa563aa9da41` on 2026-11-24. `PROVENANCE.json`
records the SHA-256 and original path of all 134 imported files (1,786,579
bytes); `verify.py` re-checks every hash. Those files are immutable here — this
README, [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md), [docs/REVIEW.md](docs/REVIEW.md),
[Cargo.toml](Cargo.toml), `Cargo.lock`, [Makefile](Makefile) and the CI workflow
are repository-level additions made during this standalone review. No
provenance entry shadows them: the `docs/` tree itself has no provenance rows.

Build output (`target/`), datasets, model weights, vendored toolchains, HSM
material and secrets were excluded by the export policy; the monorepo remains
the canonical integration tree. Cross-repository expectations are listed in
[DEPENDENCIES.md](DEPENDENCIES.md).

## Contributing, security, license

- [CONTRIBUTING.md](CONTRIBUTING.md) — run `python verify.py` before a PR; keep
  the monorepo directory layout; never hand-edit `PROVENANCE.json`.
- [SECURITY.md](SECURITY.md) — research code; report vulnerabilities privately.
- [LICENSE](LICENSE) — MIT, Copyright (c) 2026 Weave Summer.

Architecture, data flow and module-level API: [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md).
The evidence log for every claim above (command, exit code, output):
[docs/REVIEW.md](docs/REVIEW.md).