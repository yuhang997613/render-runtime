# GPU & Render Runtime (Rust)

[![CI](https://github.com/yuhang997613/render-runtime/actions/workflows/ci.yml/badge.svg)](https://github.com/yuhang997613/render-runtime/actions/workflows/ci.yml) [![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

> One repository, one subproject — part of a [29-repository research portfolio](https://github.com/yuhang997613?tab=repositories).

A CPU-executable model of a complete GPU stack: device and memory model, queue and
command submission, a WGPU-shaped API, an HLSL→QSL shader front-end, a firmware layer,
a DX12/Vulkan-shaped translation layer, and the WATT neural-render runtime that drives
all of it.

Every layer is a deterministic software model — no driver, no GPU, no network. That is
the point: the whole stack can be built, tested and driven from a laptop or a CI runner.

```
python verify.py            # repository self-check (provenance, links, Python)
cargo test --workspace      # 58 tests across the five self-contained crates
```

---

## What this is

Eight Rust crates that model the GPU stack from the PCIe transaction down to the shader
instruction, plus one Python self-check that pins the export:

| Path | Crate | Kind | Role |
|---|---|---|---|
| `weave-rt/` | `weave-rt` | lib + cdylib | Device model: 65 536-PCU array, eMRAM/HBM allocator, NoC, four command queues, 5-domain scheduler, DRM/WDDM shims, FFI, QIS2 interpreter, LLM scheduler |
| `weave-shader/` | `weave-shader` | lib + `wshader` bin | HLSL front-end: preprocess → lex → parse → reflect → QSL generation → `qslc` call → QIS2 |
| `watt-rt/` | `watt-rt` | lib + cdylib | WATT render runtime: WGEO geometry, WTEX texture, WROP ROP, WRT ray tracing, WGfxPipeline composition, wave-SIMD shader executor, tensors, WATT benchmarks |
| `wave-translator/` | `wave-translator` | lib | DX12- and Vulkan-shaped object models plus command-list, PSO, root-signature, resource-state and fence translation to the Weave model |
| `weave-fw/` | `weave-fw` | lib | Firmware: boot ROM/BIST, 5-domain microcode FSM, DVFS and power gating, thermal, interrupts, mailbox, microcode engine, ECC/watchdog recovery, PMU |
| `weave-wgpu/` | `weave-wgpu` | lib + example | WGPU-shaped safe API: adapters, devices, buffers, textures, encoders, render/compute pipelines, bundles |
| `weave-demo/` | `weave-demo` | lib + 3 bins | End-to-end demos: `triangle_demo`, `shader_info`, `fusion_bench`, plus the cross-crate `e2e_test` suite |
| `qcviz-rs/` | `qcviz-rs` | bin | Zero-dependency quantum-circuit SVG renderer (`qcviz-render`) — the one non-GPU tool in the repo |

Sizes, in the export: 118 files / 1,474,604 bytes (see [PROVENANCE.json](PROVENANCE.json)).

## Why it exists

The WeaveSummer hardware programme needs its software stack to be *reviewable* long
before any silicon exists. Each layer here is written against the same question: if the
hardware behaved exactly as specified, what would the driver, compiler and runtime have
to do? So the repo doubles as an executable specification:

- **The shader contract is testable without a GPU.** HLSL goes in, QSL comes out, `qslc`
  turns QSL into a QIS2 binary, and `weave-rt`'s interpreter runs that binary. A change
  in the shader dialect shows up as a failing test, not a visual artefact.
- **The device model is load-bearing.** Performance work (tile-based deferred rendering,
  wave-SIMD GEMM, Bayesian adaptive shading) is measured against a modelled PCU array,
  eMRAM and NoC rather than a real card, so numbers are reproducible in CI.
- **API shapes are pinned.** `weave-wgpu` deliberately mirrors WGPU's vocabulary and
  `wave-translator` mirrors D3D12's, so porting real content is a mapping exercise and
  the mapping itself is unit-tested.

## Pipeline

Rendering path — one frame, from API call to framebuffer:

```
  weave-wgpu API                    wave-translator (DX12 / Vulkan shaped)
  ┌──────────────────┐              ┌──────────────────────────────────────┐
  │ Device           │              │ command list → GraphicsCmd / VkCmd   │
  │ CommandEncoder   │              │ PSO cache, root signature, barriers  │
  │ Render/Compute   │              │ CommandTranslator                    │
  │   pipelines      │              └──────────────┬───────────────────────┘
  └────────┬─────────┘                             │
           │                                       │
           ▼                                       ▼
  ┌────────────────────────────────────────────────────────────────────────┐
  │ watt-rt  ──  WGfxPipeline                                              │
  │   WGEO (IA → VS → clip → cull → raster 8×8 tiles)                      │
  │     → WShader (32-lane wave executor: wtex/wrop/wvout/wvdiscard)       │
  │     → WTEX (address, filter, mip)   → WROP (depth/stencil, blend)      │
  │     → WRT (BVH, ray packets) for ray-traced modes                      │
  └───────────────────────────────┬────────────────────────────────────────┘
                                  ▼
  ┌────────────────────────────────────────────────────────────────────────┐
  │ weave-rt  ──  WeaveDevice                                              │
  │   CommandQueue (Graphics | Compute | Copy | Neural)                    │
  │   PcuArray 256×256 · MemoryManager (HBM3e + eMRAM) · NocScheduler      │
  │   QIS2 ExecutionContext (register file, eMRAM, rasterizer)             │
  └────────────────────────────────────────────────────────────────────────┘
```

Shader path — one shader, from HLSL to executable payload:

```
  .hlsl
    │  hlsl_preprocess   #define / #include
    │  hlsl_lexer        tokens
    │  hlsl_parser       HlslAST (structs, cbuffers, resources, entry points)
    │  shader_reflect    ShaderReflection (bindings, inputs, outputs, cbuffer layout)
    │  qsl_gen           qslc-core QSL text  (+ wave/instruction counts)
    ▼
  QSL  ──  qslc  (sibling repository, not part of this checkout)
    │     lexer → AST → HIR → MIR → QIS2 encoder
    ▼
  .qis2  (magic "QIS2", version 0x0200)
    │
    ├─ weave-rt  QisProgram::load + ExecutionContext::execute   (interpreter)
    └─ watt-rt   QslInterpreter / QIS2 ShaderBackend            (wave-SIMD executor)
```

Firmware path — what the driver talks to at boot and at runtime:

```
  host driver ──mailbox──► weave-fw
                           boot.rs      PowerOn → ClkInit → Bist → FwLoad → Handshake → Running
                           fsm5d.rs     12-step 5-domain cycle (E/P/M/Q/Th)
                           power.rs     DVFS, gating, hotspots
                           thermal.rs   zones, trips, fan curves, throttling
                           microcode.rs UcodeEngine (SETCLKF/WRITEREG/TRACE/NOP)
                           perf_counters.rs  PMU event counters
                           error_recovery.rs ECC / hang / watchdog escalation
```

## Build matrix

`cargo` here is pinned to this checkout by the root [Cargo.toml](Cargo.toml) workspace.
Without it, cargo walks up into the enclosing monorepo — see
[docs/REVIEW.md](docs/REVIEW.md) finding F-2.

| Crate | Dependencies | Resolves standalone | `check` | `test` | Tests in repo |
|---|---|:--:|:--:|:--:|---:|
| `weave-rt` | `rand 0.8` | ✅ | ✅ | ✅ | 33 |
| `weave-fw` | none | ✅ | ✅ | ✅ | 8 |
| `weave-wgpu` | `bitflags 2` | ✅ | ✅ | ✅ | 6 |
| `wave-translator` | none | ✅ | ✅ | ✅ | 11 |
| `qcviz-rs` | none | ✅ | ✅ | ✅ (0 tests) | 0 |
| `weave-shader` | `qslc` (path `../qslc`) | ❌ | ❌ | ❌ | 59 |
| `watt-rt` | `qslc`, `weave-shader` | ❌ | ❌ | ❌ | 355 |
| `weave-demo` | `weave-rt`, `weave-shader`, `watt-rt` | ❌ | ❌ | ❌ | 6 |

**420 of the 478 `#[test]` functions in this repository live in the three crates that
need `qslc`.** They are excluded from the workspace (`exclude` in the root manifest) and
from CI, and are documented in [docs/LAYOUT.md](docs/LAYOUT.md). Locally:

```
cargo check  --offline --locked --workspace --all-targets   # exit 0, 5 crates
cargo test   --offline --locked --workspace                 # exit 0, 58 tests
```

## Quick start

Requires a stable Rust toolchain (verified on 1.96.0) and Python 3.9+ (verified on 3.13.5).
No manifest declares an MSRV — see [docs/REVIEW.md](docs/REVIEW.md) F-12.
No network is needed: the only two registry crates (`rand`, `bitflags`) are ordinary
crates.io packages, and `Cargo.lock` is committed.

```bash
python verify.py                       # provenance + README links + Python compile
cargo metadata --offline --locked      # 5 workspace members, pinned to this checkout
cargo check  --offline --locked --workspace --all-targets
cargo test   --offline --locked --workspace
```

Drive the API without a GPU:

```bash
cargo run --offline -p weave-wgpu --example graphics_pipeline_demo
```

```
=== Weave GPU Graphics Pipeline Demo ===
Available adapters: 1
  Adapter 0: Weave ZEUS PC
    Vendor: 0x1EAF
    Device type: DiscreteGpu
    Backend: WeaveNative
...
=== Graphics Pipeline Demo Complete ===
```

Render a circuit diagram (writes an SVG, exit 0):

```bash
printf 'title Bell pair\nqubits 2\nop H 0 - 0 0 gate\nop CX 1 0 0 0 gate\n' > spec.txt
cargo run --offline -p qcviz-rs --bin qcviz-render -- spec.txt bell.svg
```

`make` wraps the same checks: `make verify`, `make check`, `make test`, `make demo`.

## Shader example

Input (HLSL — the dialect `weave-shader` parses):

```hlsl
Texture2D    tex  : register(t0);
SamplerState samp : register(s0);

float4 PSMain(float2 uv : TEXCOORD0) : SV_Target {
    return tex.Sample(samp, uv);
}
```

Output surface (`qslc-core` dialect, emitted by
[weave-shader/src/qsl_gen.rs](weave-shader/src/qsl_gen.rs)):

```qsl
// weave-shader qslc-core | stage=fragment entry=PSMain
let samp: scalar = 0;              // decl sampler samp: sampler slot=0
let tex: wave = wtex(0, 0);        // decl srv tex: texture2d slot=0
let uv: wave = wtex(0, 0);         // decl input uv: float2 sem=TEXCOORD0
let t0: vec4 = wtex(tex, uv);
return t0;
barrier;
```

Three properties of that contract are worth knowing, because they are the reason the
dialect looks the way it does:

1. **No wrapper syntax.** `qslc` rejects unknown `@attributes`, so the stage/entry point
   live in the header comment and *every binding declaration* rides a trailing
   `// decl <kind> <name>: <type> [slot=…] [sem=…] [count=…]` comment on the `let` that
   exists for `qslc`'s declare-before-use rule. `watt-rt/src/qsl_front.rs` reads those
   comments back into `QslMeta`.
2. **Every kernel ends on `barrier;`** — the corpus convention `qslc` expects.
3. **Declarations are not computation.** The annotated `let`s are folded into binding
   tables and dropped from the executable statement list; the stage runners seed their
   registers from those tables.

Graphic-dialect intrinsics are named, not inlined: `wtex`, `wtex_cube`, `wtex_gather`,
`wtex_sample_cmp`, `wgeo`, `wpmat`, `wddx`, `wddy`, `wfwidth`, `wsin`, `wcos`, `wsqrt`,
`wlength`, `wvdiscard`, `stream_append`, `gsm_store`, `gsm_load`, `set_edge_tess`,
`domain_location`, `uav_atomic_{add,min,max,and,or,xor,exchange}`, and the
`wave_active_{sum,min,max,all_true,any_true,ballot}`, `wave_prefix_sum`,
`wave_read_lane_at`, `wave_get_lane_index` intrinsics. Each is asserted by a test in
`weave-shader/src/lib.rs`.

The CLI front-end is `wshader`:

```bash
wshader <input.hlsl> [--stage vertex|fragment|compute] [--entry VSMain] \
                     [--qsl out.qs] [--qis out.qis2] [--qsl-only]
```

> The generated QSL above is *abridged*: the header and declaration lines are literal
> emitter output, the body is the single `wtex` call the emitter produces for
> `tex.Sample(s, uv)`. It was not regenerated in this checkout because `wshader` needs
> the `qslc` crate, which is a sibling repository (F-1).

## Applications

- **Driver/compiler bring-up without silicon.** The QSL→QIS2→`ExecutionContext` path
  lets a shader change be validated end-to-end on a CPU.
- **Rendering research with reproducible numbers.** Tile-based deferred rendering,
  wave-SIMD SGEMM/GEMM, Bayesian adaptive sampling, frame generation, neural upscaling
  and denoising are all modelled in `watt-rt` and benchmarkable in CI.
- **API-translation study.** `wave-translator` is a working map from D3D12 and Vulkan
  descriptors to one internal binding model — useful when deciding what the hardware
  actually needs to implement.
- **Firmware state-machine prototyping.** `weave-fw` exercises boot ordering, DVFS,
  thermal trips, mailbox protocols and error escalation as plain unit-tested Rust.
- **Teaching and demos.** `weave-demo` (`triangle_demo`, `shader_info`, `fusion_bench`)
  and the `weave-wgpu` example print readable traces of a full frame.
- **Documentation artefacts.** `qcviz-rs` renders circuit diagrams as dependency-free
  SVG, for papers and slides.

## Limitations

Observed in this checkout, not aspirations:

- **Three crates cannot build here.** `weave-shader`, `watt-rt` and `weave-demo` depend
  on `qslc` by path (`../qslc`), which is not part of this repository. Consequence: 420
  of 478 tests are unrunnable here, and `wshader` / the three `weave-demo` binaries
  cannot be produced. See [docs/REVIEW.md](docs/REVIEW.md) F-1.
- **Nothing talks to a real GPU.** There is no Vulkan/Metal/D3D12 backend, no
  `wgpu`-crate dependency, and no surface/presentation path. `weave-wgpu` is
  WGPU-*shaped*, not WGPU-compatible.
- **Headline performance figures are strings, not measurements.** The demo prints
  "4K Ultra … ~240 FPS" as literals. Treat model-derived cycle counts (`estimated_us`,
  `estimated_cycles`) as first-order estimates from hand-written cost tables.
- **Graphics-dialect ops compile to placeholders.** Per the emitter's own note,
  `qslc` lowers `wgeo`/`wtex`/`wpmat`/`wvconstruct` to NOP placeholders under its
  golden-corpus contract, so a QIS2 payload for a graphics shader proves the *front-end*
  contract, not executable rasterisation.
- **Single-threaded model.** `WeaveDevice` owns four `CommandQueue`s and a `PcuArray`
  by value; there is no lock-free submission, no real async, and `Clone` deep-copies the
  whole device.
- **Frozen sources.** The crate sources are byte-pinned by `PROVENANCE.json`; this
  repository's review pass may only touch documentation, the root manifest, the lockfile,
  the Makefile and CI. Nine `weave-rt` warnings (leaked `Box::from_raw` in `ffi.rs`,
  unused imports) are therefore *reported*, not fixed.

## Provenance

Exported from the WeaveSummer monorepo (`source_commit`
`a68ec4a0ce57ee1e455592095faafa563aa9da41`) on 2026-11-25T00:48:12+0800.
Every file's source path, source hash and export hash is recorded in
[PROVENANCE.json](PROVENANCE.json) — 118 files, 1,474,604 bytes. `verify.py` recomputes
every SHA-256 (normalising CRLF for text) and fails the build on any drift, which is why
documentation added by a review pass is deliberately *not* listed there.

The root [Cargo.toml](Cargo.toml), `Cargo.lock`, this README, [docs/](docs/),
the [Makefile](Makefile) and [.github/workflows/ci.yml](.github/workflows/ci.yml) are
repository scaffolding owned by this repo, not exported artefacts.

## Documentation

| Document | Contents |
|---|---|
| [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) | Crate/module map, memory model, thread and queue model, shader contract, extension points |
| [docs/LAYOUT.md](docs/LAYOUT.md) | Directory-by-directory inventory, build matrix, generated artifacts |
| [docs/REVIEW.md](docs/REVIEW.md) | Findings with evidence, severity, and what this pass changed |
| [verify.py](verify.py) | The self-check CI runs |

## License

MIT — see [LICENSE](LICENSE).
