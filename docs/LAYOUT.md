# Layout — GPU & Render Runtime (Rust)

What is in each directory, which crates build without a sibling checkout, and where to
look for a given thing. All counts are from this checkout; the crate-directory figures
match the 118 files recorded in [PROVENANCE.json](../PROVENANCE.json).

---

## 1. Top level

```
render-runtime/
├── Cargo.toml              workspace root: 5 members, 3 excluded  (repository scaffolding)
├── Cargo.lock              20 packages, committed for reproducible offline builds
├── README.md               project overview, build matrix, shader example
├── Makefile                verify / check / test / demo / ci targets
├── verify.py               self-check: provenance hashes, README links, Python compile
├── PROVENANCE.json         export manifest: 118 files, 1,474,604 bytes, per-file SHA-256
├── LICENSE                 MIT
├── .gitattributes          text normalisation (CRLF) used by verify.py's hashing
├── .gitignore              /target/, __pycache__, editor state
├── gpu_hello.cu            standalone CUDA "hello" probe (not part of any build)
├── .github/workflows/ci.yml  verify + workspace check/test matrix
├── docs/
│   ├── ARCHITECTURE.md     layers, module map, memory/thread/shader contract
│   ├── LAYOUT.md           this file
│   └── REVIEW.md           findings, evidence, changes
├── weave-rt/               17 modules  ── device runtime + QIS2 interpreter
├── weave-shader/           11 modules  ── HLSL → QSL front-end + wshader CLI
├── watt-rt/                33 modules  ── WATT render runtime (graphics + neural)
├── wave-translator/        18 files    ── DX12/Vulkan-shaped translation
├── weave-fw/                9 modules  ── firmware layer
├── weave-wgpu/              5 modules  ── WGPU-shaped API + 1 example
├── weave-demo/              1 lib + 3 bins
└── qcviz-rs/                1 bin     ── quantum-circuit SVG renderer
```

Everything under `weave-*/`, `watt-rt/`, `wave-translator/` and `qcviz-rs/` except each
crate's `Cargo.toml` is byte-pinned by `PROVENANCE.json`.

## 2. Crate inventory

| Crate | Files | Size | Entry points | `#[test]` | Deps | Builds here |
|---|---:|---:|---|---:|---|:--:|
| `weave-rt` | 18 | 133,208 B (130 KiB) | `src/lib.rs` (16 `pub mod`), `cdylib` C ABI in `src/ffi.rs` | 33 | `rand 0.8` | ✅ |
| `weave-shader` | 17 | 286,374 B (280 KiB) | `src/lib.rs` (11 `pub mod`), `bin/wshader.rs`, `tests/qsl_dump.rs`, 2 `.qis2` fixtures | 59 | `qslc` (path) | ❌ |
| `watt-rt` | 36 | 842,771 B (823 KiB) | `src/lib.rs` (33 `pub mod`), `cdylib` C ABI in `src/string_world_ffi.rs`, `tests/sgemm_test.rs` | 355 | `qslc` (path), `weave-shader`, `weave-rt` (optional, `qis2-backend`) | ❌ |
| `wave-translator` | 20 | 77,652 B (76 KiB) | `src/lib.rs` (8 `pub mod`) | 11 | — | ✅ |
| `weave-demo` | 5 | 54,538 B (53 KiB) | lib `src/e2e_test.rs`; bins `triangle_demo`, `shader_info`, `fusion_bench` | 6 | `weave-rt`, `weave-shader`, `watt-rt` | ❌ |
| `weave-fw` | 11 | 38,251 B (37 KiB) | `src/lib.rs` (9 `pub mod`) | 8 | — | ✅ |
| `weave-wgpu` | 8 | 33,786 B (33 KiB) | `src/lib.rs` (5 `pub mod`), `examples/graphics_pipeline_demo.rs` | 6 | `bitflags 2` | ✅ |
| `qcviz-rs` | 2 | 7,794 B (8 KiB) | `src/main.rs` → bin `qcviz-render` | 0 | — | ✅ |

Totals: **478 `#[test]` functions**, of which **58 can run in this checkout** (the five
members) and **420 cannot** (the three `qslc`-dependent crates).

## 3. Build matrix in detail

### 3.1 Self-contained members (in the workspace)

```
weave-rt          rand 0.8          → 33 tests   cargo test -p weave-rt
weave-fw          (none)            →  8 tests   cargo test -p weave-fw
weave-wgpu        bitflags 2        →  6 tests   cargo test -p weave-wgpu
wave-translator   (none)            → 11 tests   cargo test -p wave-translator
qcviz-rs          (none)            →  0 tests   cargo test -p qcviz-rs
```

Nothing else is needed: `rand` and `bitflags` are the only registry crates in
`Cargo.lock`, and both are ordinary crates.io packages.

### 3.2 Excluded members (`qslc`-dependent)

```
weave-shader   →  qslc = { path = "../qslc" }        (59 tests, wshader CLI, qsl_dump)
watt-rt        →  qslc, weave-shader, weave-rt       (355 tests, 2 cdylib C entries)
weave-demo     →  weave-rt, weave-shader, watt-rt    (6 tests, 3 binaries)
```

`../qslc` resolves to `render-runtime/qslc`, which does not exist in this repository
(observed: `Test-Path .\qslc` → `False`). The QSL compiler lives in its own repository;
when a sibling `qslc/` checkout is placed next to this repo's crates, these three build
and all 420 tests become runnable. Until then they are listed in `workspace.exclude` so
that the whole workspace still resolves — see [REVIEW.md](REVIEW.md) F-1/F-2.

To integrate a sibling checkout, place it at `../qslc` relative to the three crates
(i.e. `render-runtime/qslc/`), then:

```bash
cargo check --offline -p weave-shader -p watt-rt -p weave-demo
cargo test  --offline -p weave-shader -p watt-rt -p weave-demo
```

(That path is *not* committed and is `.gitignore`d by omission — the directory simply
must not appear in this repository.)

### 3.3 Excluded, in the extracted tree only

Because this checkout sits inside the WeaveSummer monorepo, cargo's upward workspace
search finds the monorepo's `Cargo.toml`. The three excluded crates therefore fail here
with "current package believes it's in a workspace when it's not", while in a standalone
clone they fail with the honest root cause ("failed to get `qslc` as a dependency …
failed to load source for dependency `qslc`"). Both were observed; see
[REVIEW.md](REVIEW.md) §3.

## 4. Generated and side-effect paths

| Path | Producer | Notes |
|---|---|---|
| `target/` | cargo | git-ignored; ~5 s cold for the five members on the review machine |
| `.pso_test_cache/` | `wave-translator` test `test_disk_pso_cache` | Created and removed by the test; writes into the crate's working directory |
| `*.qis2` under `weave-shader/` | `wshader --qis out.qis2` (upriver: `qslc`) | Two fixtures are committed (77 B, 69 B) |
| `*.qsl` | `wshader --qsl out.qs` | Not committed |
| `*.svg` | `qcviz-render spec.txt out.svg` | Not committed; written wherever the caller points |
| `__pycache__/`, `*.pyc` | Python | git-ignored |

`verify.py` compiles Python sources into a temporary directory (`tempfile.mkdtemp`) and
removes it, so a verify run leaves no artefacts.

## 5. Where to look for a given thing

| Question | File |
|---|---|
| "How big is the modelled GPU?" | `weave-rt/src/context.rs` (`DeviceConfig::default`: 256×256 PCUs, 64 GiB HBM, 2200 MHz) |
| "How is memory allocated?" | `weave-rt/src/emram.rs` (bank bitmap), `weave-rt/src/memory.rs` (HBM bump + bandwidth table) |
| "What does a QIS2 program look like?" | `weave-rt/src/qis_exec.rs` (`build_binary`, `QisProgram::load`, `QisOpcode`), fixtures in `weave-shader/` |
| "How are queues and fences modelled?" | `weave-rt/src/queue.rs`, `weave-rt/src/fence.rs`, `wave-translator/src/dx12/fence.rs` |
| "What HLSL is supported?" | `weave-shader/src/hlsl_parser.rs` (`RawType`, `BinaryOp`), `weave-shader/src/qsl_stdlib.rs` |
| "What QSL is emitted?" | `weave-shader/src/qsl_gen.rs` — header + `// decl` grammar at the top of `generate()` |
| "How is QSL read back?" | `watt-rt/src/qsl_front.rs` (module docs are the spec), `watt-rt/src/wshader.rs` (`parse_qsl_*`) |
| "Where does a frame get rasterised?" | `watt-rt/src/wgeo.rs` (tiles, clipping, culling), `watt-rt/src/wgfx_pipeline.rs` (`GraphicsPipeline`) |
| "D3D12 → Weave mapping" | `wave-translator/src/dx12/root_signature.rs` (`translate_to_binding_model`), `command_translate.rs` |
| "Firmware boot order" | `weave-fw/src/boot.rs` (`BootStage`) |
| "WGPU-shaped entry points" | `weave-wgpu/src/device.rs`, `pipeline.rs`, `command_encoder.rs` |
| "What CI does" | `.github/workflows/ci.yml` |
| "What must not change" | [ARCHITECTURE.md](ARCHITECTURE.md) §7, `PROVENANCE.json` |

## 6. Repository scaffolding vs. exported artefact

| File | Owner | In `PROVENANCE.json` |
|---|---|:--:|
| `weave-*/src/**`, `weave-*/Cargo.toml`, `watt-rt/src/**`, `wave-translator/src/**`, `qcviz-rs/src/**` | upstream monorepo | ✅ |
| `weave-shader/*.qis2`, `weave-wgpu/examples/**`, `**/tests/**` | upstream monorepo | ✅ |
| `gpu_hello.cu` | upstream monorepo | ✅ |
| `README.md`, `docs/**`, `Makefile`, `.github/workflows/ci.yml` | this repository | ❌ |
| `Cargo.toml` (workspace root), `Cargo.lock` | this repository | ❌ |
| `verify.py`, `LICENSE`, `PROVENANCE.json` | this repository (export tooling) | ❌ |

The split is what makes the review pass possible: documentation and build scaffolding can
be rewritten without invalidating a single provenance hash.
