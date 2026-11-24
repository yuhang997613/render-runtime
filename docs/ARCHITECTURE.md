# Architecture — weave-gpu

This document describes what actually exists in this repository: the crate and
module map, how data moves between the pieces, how the shader toolchain is
wired, the (single-threaded) execution model, and the edges that point at
sibling repositories. Every claim here is checkable against the files listed in
`PROVENANCE.json`; measured behaviour and defects live in
[REVIEW.md](REVIEW.md).

## 1. Scope and non-goals

**In scope.** A software model of the Weave "ZEUS" wave-PCU device; a
WGPU-shaped graphics API surface; an HLSL → QSL → QIS2 shader compiler; a
wave-domain runtime with rasterisation, ray tracing, neural upscaling and
"fusion" rendering; a device firmware model; a D3D12/Vulkan command translator;
and the Python wave-field renderers that generate the performance reports.

**Explicitly not here.**

- No GPU driver and no hardware. Nothing opens a device node; nothing submits
  work to silicon. `weave-rt::drm` and `weave-rt::wddm` are *shapes* of those
  interfaces.
- No `wgpu`, Vulkan or D3D12 library. `weave-wgpu` depends only on `bitflags`;
  `wave-translator` has **no dependencies at all**.
- No models, weights, datasets or build artefacts. `PROVENANCE.json` lists the
  134 imported files; the export policy excluded everything else.
- No shared render core between the Python and the Rust worlds. They are
  parallel, independent implementations of the same ideas.

## 2. Crate and module map

### 2.1 `weave-rt` — device model + QIS2 execution (16 modules, 3,843 LOC)

| Module | Contents | Role |
|---|---|---|
| `context.rs` | `WeaveDevice`, `DeviceConfig`, `DeviceInfo` | Owns the PCU array, memory manager, NoC and four command queues. Defaults: 256×256 PCUs, 64 GB HBM, 2,200 MHz, 600 mV |
| `device.rs` | `DeviceCaps`, `DeviceType`, `create_device`, `vendor_name` | Capability advertisement (RT, mesh shaders, VRS, 16 K textures) and a vendor-id table (`0x5756` = "Weave Computing") |
| `command.rs` | `CommandType`, `Command`, `CommandBuffer` | 11 command kinds with fixed `estimated_us` costs; `execute_on(queue)` drains into a queue |
| `queue.rs` | `QueueType`, `CommandQueue` | Graphics / Compute / Copy / Neural queues |
| `fence.rs` | `Fence`, `FenceValue` | Timeline fence over `AtomicU64`; `wait` spins with `std::thread::yield_now()` |
| `memory.rs` | `MemoryManager`, `MemoryType`, `MemoryRegion` | HBM + eMRAM allocation, bandwidth query. **`copy_gpu_to_gpu` / `copy_gpu_to_cpu` / `copy_cpu_to_gpu` / `flush_l2` are no-op stubs** |
| `emram.rs` | `EmramManager`, `EmramAllocation`, `EmramConfig` | eMRAM pool with per-domain allocation and defragmentation |
| `pcu.rs` | `PcuArray`, PCU state | 65,536 PCUs, per-PCU frequency/voltage and the power model behind the `>80 W` assertions |
| `domain.rs` | `PhysicalDomain`, `Fsm5dScheduler` | Five-domain (electronic/photonic/magnetic/quantum/thermal) PCU partition and rotation |
| `noc.rs` | `NocScheduler` | Mesh NoC routing model |
| `descriptor.rs` | `DescriptorHeap`, `DescriptorType` | Descriptor allocation |
| `ffi.rs` | C ABI: create/destroy device, program, scheduler | The only outward ABI; 5 of the repository's 17 `unsafe` blocks live here |
| `drm.rs`, `wddm.rs` | `DrmCard`, `GemObject`, `DrmIoctl`, WDDM shim | Kernel-interface *shapes*, not implementations |
| `llm_scheduler.rs` | Request scheduler over the device | Batches LLM-shaped work across queues |
| `qis_exec.rs` | `QisOpcode`, `QisProgram`, `WaveContext`, `Rasterizer`, `Vertex`, `ExecutionContext`, `build_binary` | **The executable core**: QIS2 decode/encode, wave execution, and the barycentric rasteriser used by `weave-demo` |

QIS2 instruction word (32 bits): `op` bits 0–7, `rd` 8–11, `rs1` 12–15,
`rs2` 16–19, `imm` 20–31. Opcode space: QOP `0x0*` (quantum), WOP `0x1*`
(wave), MOP `0x2*` (matrix/MoE), TOP `0x3*` (entropy tunnelling), POP `0x4*`
(photonic), EMQ `0x5*` (electro-magnetic-quantum), BRH `0x6*` (branch),
LSU `0x7*` (load/store), scalar ALU `0x9*`, SYS `0xF*` (`BARRIER 0xF0`,
`NOP 0xF1`, `HLT 0xFF`).

### 2.2 `weave-wgpu` — WGPU-shaped API surface (5 modules, 1,051 LOC)

| Module | Contents |
|---|---|
| `adapter.rs` | `WeaveAdapter::enumerate_adapters()` (one synthetic adapter named "Weave ZEUS PC", vendor `0x1EAF`), `AdapterInfo`, `Backend`, `Features`, `Limits` |
| `device.rs` | `WeaveGpuDevice`, `BufferDesc`/`TextureDesc`/`BindGroupDesc`, id newtypes minted from `AtomicU64` counters, `BufferUsage`/`TextureUsage` bitflags |
| `command_encoder.rs` | `WeaveCommandEncoder`, `RenderPass`/`ComputePass`, `WgpuCmd`, `CommandBuffer`, `copy_buffer_to_buffer` |
| `pipeline.rs` | `ShaderModuleDesc`, `ShaderSource` (Wgsl/Hlsl/Glsl/Qsl), render/compute pipeline descriptors, blend/depth/raster state, `PipelineCache` |
| `render_bundle.rs` | `RenderBundleEncoder`/`RenderBundle` — 26 lines, records nothing |

This crate validates and stores descriptions. `PipelineCache::get_or_create`
allocates a fresh id on every call, so it does not actually deduplicate shaders.
Render passes record commands; nothing replays them.

### 2.3 `weave-shader` — HLSL front end (11 modules + CLI, 6,815 LOC)

| Module | Role |
|---|---|
| `hlsl_preprocess.rs` | `Preprocessor`: `#define`, `#include` with include paths, conditional compilation |
| `hlsl_lexer.rs` | Tokens incl. HLSL semantics (`SV_Target`, `POSITION`, …) |
| `hlsl_parser.rs` | Recursive-descent parser → `HlslAST` (structs, cbuffers, `WaveBuffer`, resources, functions, statements, expressions) |
| `shader_reflect.rs` | `Reflector`: entry-point signature, IO semantics, CBV/SRV/UAV/sampler bindings, cbuffer layout |
| `qsl_gen.rs` | `QslGenerator`: AST → **qslc-core** QSL text, with `// decl …` comments carrying binding metadata |
| `qsl_optimizer.rs` | Source-level optimizer, deliberately **not** applied to the generated QSL (line-order changes broke declared-before-use; see `compiler.rs:78`) |
| `qsl_stdlib.rs` | QSL builtin signatures/arities mirrored for diagnostics |
| `pipeline.rs` | `PipelineDesc`, `PipelineCompiler`, `ShaderCache`, `CompiledPipeline` (VS/PS/CS/Wave) |
| `shader_disk_cache.rs` | `OnDiskShaderCache` keyed by description hash |
| `compiler.rs` | `WeaveShaderCompiler`: preprocess → lex → parse → reflect → generate → `qslc::QSLCompiler` → QIS2 |
| `types.rs` | `ShaderStage`, `CompiledShader { qsl_source, qis_binary, qsl_errors, reflection, … }` |
| `bin/wshader.rs` | CLI: `--stage`, `--entry`, `--qsl`, `--qis`, `--qsl-only` |

`CompiledShader` encodes an important contract: **a failed QSL→QIS2 step returns
`Ok` with an empty `qis_binary` and a populated `qsl_errors`**. Callers must
inspect `qsl_errors`; `wshader` does, `weave-demo` does not (see REVIEW F5).

### 2.4 `watt-rt` — the runtime bulk (34 modules, 21,034 LOC)

Grouped by function, since the crate is large:

| Group | Modules | Role |
|---|---|---|
| Shader front end / execution | `qsl_front.rs`, `wshader.rs` (163 KB), `shader_executor.rs` | A second, independent QSL front end (`qslc::token::Lexer` + `qslc::ast::Parser`) plus executors for vertex/geometry/hull/domain/compute/raygen/closest-hit/miss shaders |
| Graphics pipeline | `wgfx_pipeline.rs` (1,568 lines), `wgeo.rs`, `wtex.rs`, `wrop.rs`, `wrt.rs`, `scene_demo.rs` | WGEO geometry/raster → WTEX sample → WROP blend/depth, optional WRT ray tracing; 8 `RenderMode`s; RGBA8 output |
| Compute | `compute_queue.rs`, `parallel_algos.rs`, `sgemm.rs`, `wave_gemm.rs`, `conv_fft.rs`, `wave_intrinsics.rs`, `tensor.rs`, `wave_tensor.rs` | Fences/events/command lists, radix sort and scan, SGEMM, wave-domain GEMM, convolution + FFT, wave intrinsics, tensor views |
| Neural | `wave_mlp.rs`, `wave_nn.rs`, `wave_tensor.rs`, `crane_wave.rs`, `model.rs` | Wavefield attention/FFN/pooling, Crane wave model with GRU weights, Bayesian confidence maps |
| Render extras | `denoiser.rs`, `upscale.rs`, `framegen.rs`, `bayesian_render.rs`, `fusion_render.rs`, `quality.rs` | Denoiser, neural upscaler, frame generation, adaptive/Bayesian sampling, heat+wave fusion tracer, quality tiers |
| Infrastructure | `pipeline.rs`, `scheduler.rs`, `profiler.rs`, `string_world_ffi.rs`, `gpgpu_demos.rs`, `p9c_integration_test.rs` | Pipeline orchestration, scheduling, profiling, FFI, demo workloads, a compile-time-only integration test module |

### 2.5 The other four crates

| Crate | Modules | Role |
|---|---|---|
| `weave-fw` (1,273 LOC) | `boot`, `fsm5d`, `power`, `interrupt`, `microcode`, `mailbox`, `thermal`, `error_recovery`, `perf_counters` | Firmware model: boot ROM + BIST (65,536 PCUs), 12-step five-domain microcode cycle, DVFS and power gating, thermal throttling, IRQ controller, host↔FW mailbox, watchdog/ECC recovery, PMU counters |
| `weave-demo` (1,162 LOC) | lib `e2e_test.rs`; bins `triangle_demo`, `shader_info`, `fusion_bench` | End-to-end demonstration and assertion surface |
| `wave-translator` (2,198 LOC) | `dx12/` (device, queue, command list, pipeline state, root signature, descriptor heap, resource, swapchain, fence), `vk/mod.rs`, `pso_cache`, `root_signature`, `shader_hlsl`, `command_translate`, `resource_state`, `fence_tracking` | D3D12/Vulkan-shaped models and a command → QSL translator |
| `qcviz-rs` (128 LOC) | `main.rs` | `qcviz-render <spec.txt> <out.svg>`: parses `title`/`qubits`/`result`/`op` lines, emits a 940 px-wide SVG |

## 3. The shader toolchain

```
HLSL source
   │  Preprocessor  (#define / #include / #ifdef)
   ▼
HlslLexer ──► tokens ──► HlslParser ──► HlslAST
                                          ├──► Reflector ──────────► ShaderReflection
                                          │     (IO semantics, cbuffer layout,
                                          │      CBV/SRV/UAV/sampler slots)
                                          └──► QslGenerator ───────► QSL text (qslc-core)
                                                                        │
                                                       qslc::QSLCompiler │  (external crate,
                                                       lexer/parser/HIR/MIR/LIR/emitter)
                                                                        ▼
                                                                    QIS2 bytes
                                                                        │
                                          weave_rt::qis_exec::QisProgram::load
                                                                        ▼
                                                    WaveContext::execute_wave / Rasterizer
```

Three facts about this chain matter to anyone changing it:

1. **Two container dialects.** `weave-rt` writes and accepts QIS2 version
   `0x0200` (`qis_exec.rs:860`) and rejects anything else; `qslc` emits
   `0x0300` (`qslc/src/lir.rs:1276`). The magic and the instruction encoding are
   compatible; the version gate is not.
2. **The QSL subset is the contract.** `qsl_gen` emits the graphics/wave dialect
   (`wgeo`, `wtex`, `wvdot`, `wpmat`, `rwstore`, `dispatch_thread_id`, …).
   `qslc`'s HIR/MIR currently maps only part of it, so `compile_hlsl` returns
   diagnostics for the rest. `weave-shader/src/lib.rs` pins that boundary with
   two tests (`test_generated_qsl_is_accepted_by_qslc`,
   `test_qslc_op_coverage_gap_is_pinned`) instead of pretending it is complete.
3. **`watt-rt` does not use this chain.** It parses QSL itself (`wshader.rs`,
   `qsl_front.rs`) and executes it in-process, which is why its own tests pass
   for programs that the `qslc` route rejects.

QIS2 container (the `0x0200` dialect implemented by `build_binary`/`load`):

| Offset | Field |
|---:|---|
| 0 | magic `"QIS2"` (4 bytes) |
| 4 | version `u16` LE = `0x0200` |
| 6 | instruction count `u32` |
| 10 | entry point `u64` |
| 18 | `count × 4`-byte encoded instructions |
| — | `HLT` trailer word |
| — | symbol count `u32`, then symbols: `name_len u8`, name, `offset u32`, `kind u8` |
| — | debug-info offset `u32` |
| — | checksum `u32` = sum of every preceding byte |

Minimum accepted length is 22 bytes.

## 4. Buffer and data flow

**Device side (`weave-rt`).** A `WeaveDevice` owns one `PcuArray` (256×256),
one `MemoryManager` (HBM + eMRAM), one `NocScheduler` and four `CommandQueue`s.
Work is expressed as a `CommandBuffer` of `Command`s and drained into a queue;
ordering is expressed with `Fence`s and `CommandType::Barrier`. An
`ExecutionContext` (default 1 MiB scratch) is the working store for
`WaveContext::execute_wave`; `QisProgram::load` is the only entry point for
binary code and validates magic, version, trailer, symbol table and checksum.
Nothing there allocates a GPU resource: "buffers" are `MemoryRegion`s in a
model.

**Shading side (`watt-rt`).** `wgfx_pipeline` walks a `RenderCommand` list
(`DrawObject`, `DispatchCompute`, `CopyTexture`, `ClearColor`, `Barrier`),
transforms vertices with builtin or compiled shaders, rasterises into an RGBA8
buffer, samples `Texture` slots, applies WROP blend/depth. `ShaderResources`
carries textures, light direction/colour, ambient and time — the same shape the
Python renderers use.

**Command-translation side (`wave-translator`).** `WaveGraphicsCommandList`
records D3D12 verbs; `CommandTranslator::translate_command_list` walks them,
tracks root-signature/PSO/descriptor bindings, and appends one QSL line per
verb (`wrop clear …`, `wst dispatch …`, `wblt copy_tex …`, `wsync barrier …`),
accumulating an `estimated_cycles` budget and the set of touched PCU domains.
Its `qis_binary` is `0x7F "QIS" + u32(1) + <QSL text>` — a marker plus the
source, not a QIS2 container.

**Python side.** `weave_render.Weave_render` is the base: `render(source, fmt)`
builds a wave field (`_generate_psi`), walks `RENDER_PASSES`
(geometry → lighting → shadow → post_fx → tone_map → composite), applies the
`PostProcessConfig` stack (bloom, tonemap, exposure, gamma, contrast, vignette),
emits a QIS op stream via `to_qis()`, and records `RenderStats`. Everything else
composes it: `weave_rt_render` adds cameras/BVH/tracers, `weave_fusion_render`
adds Bayesian fields and attention-guided path tracing,
`weave_render_pipeline_v2` adds tiled adaptive sampling, foveated resolution and
delta rendering.

## 5. Thread and concurrency model

**Single-threaded everywhere.** There is no `std::thread::spawn`, no `rayon`, no
`crossbeam`, no thread pool in any crate; no `threading` / `multiprocessing` /
`concurrent.futures` in any Python module. Concurrency artefacts are limited to:

- `AtomicU64` / `AtomicU32` / `AtomicUsize` id counters (`weave-wgpu` buffer,
  texture, bind-group, pipeline and shader ids; `wave-translator` command-list
  ids and COM-style `ref_count`),
- `Fence` implemented as `AtomicU64` + a spin loop calling
  `std::thread::yield_now()` (`weave-rt/src/fence.rs`,
  `wave-translator/src/dx12/fence.rs`),
- `watt-rt/src/parallel_algos.rs`, whose name describes the *algorithms*
  (histogram, prefix scan, radix sort) rather than their execution: the sorts
  are sequential loops that use `unsafe` raw-pointer aliasing to work around
  the borrow checker, not threads.

Python side: `numpy` vectorisation only; the heaviest demo
(`weave_rt_render.py`) is one process on one core and takes ~35 s for its
default scene.

## 6. Error handling

Each crate has its own error enum and `Result` alias — `WeaveRtError`
(OutOfMemory, QueueFull, InvalidCommand, DeviceLost, InvalidArgument, Other),
`ShaderError` (Lex, Parse, Preprocess, Gen, Reflect, QslCompile, Io),
`FwError` (10 variants), `WaveTranslateError`, `WattError`. Public constructors
mostly return `Result`; internal invariants are asserted directly (478 tests).

Two asymmetries are load-bearing and should not be "fixed" accidentally:

- `compile_hlsl` returns `Ok` for a shader whose QSL→QIS2 step failed, carrying
  the diagnostics in `qsl_errors`. Callers must check.
- `watt-rt`'s `Result` is used inconsistently — many execution paths panic or
  ignore errors (`watt-rt` has 160 `.unwrap()` calls against 21 k LOC).

## 7. Test strategy

478 unit/integration tests in eight crates (see [REVIEW.md](REVIEW.md) §4).
They are behavioural witnesses over the *models*: PCU power arithmetic, 5-domain
FSM rotation, HBM/eMRAM allocator invariants, QIS2 encode→decode→execute
round-trips, PSO LRU eviction, resource-state barrier generation, HLSL
parse/reflect/generate, descriptor heap reuse, shader-cache hit rates.

Three structural gaps:

- `weave-shader/tests/qsl_dump.rs` and the pinned coverage-gap tests assert on
  generated *text* and on *expected failures*; no test asserts that a
  non-trivial HLSL shader survives to a runnable QIS2 program.
- `weave-demo/tests/` does not exist; the demo crate's assertions live in
  `src/e2e_test.rs` as a lib target.
- No CI step exercises the Python side beyond `verify.py`'s compile check.

## 8. Invariants to preserve

1. QIS2 word layout (op/rd/rs1/rs2/imm in bits 0–7/8–11/12–15/16–19/20–31) is
   shared with RTL and `qslc`; changing it silently invalidates both.
2. Opcode values are hardware ABI (`0xF0` BARRIER, `0xF1` NOP, `0xFF` HLT, …).
3. `CommandBuffer` is closed after submission and rejects further pushes;
   `close()` twice is an error.
4. `Fence` values are monotonically increasing; a wait is a spin, so no lock
   ordering can deadlock.
5. Every public FFI entry takes a raw pointer and is `unsafe` at the boundary;
   the C ABI in `weave-rt/src/ffi.rs` and `watt-rt/src/string_world_ffi.rs` is
   the only place `Box::from_raw` may appear.
6. `verify.py` must stay green: it hashes every provenance file. Any edit to a
   crate source breaks the export contract — report, do not patch.

## 9. Cross-repository edges

| Edge | Where | Detail |
|---|---|---|
| `qslc` crate | `watt-rt/Cargo.toml`, `weave-shader/Cargo.toml` (`path = "../qslc"`) | Missing inside this slice; blocks the whole workspace (REVIEW F1) |
| `qslc` runtime | `weave-shader/src/compiler.rs:9` (`use qslc::QSLCompiler`), `watt-rt/src/qsl_front.rs:62-63` (`qslc::ast`, `qslc::token`) | Compile-time only if the crate resolves |
| `neurocognitive` → weave-neuro | `waveflow.py` (5 submodules) | Python import, not shipped |
| `word2wave` → weave-neuro | `weave_visual_reason.py` | Unconditional import; breaks 4 modules transitively |
| `pcu_wavefield_accel` → weave-rtl | `weave_fusion_render.py` (guarded), `weave_render_benchmark.py` (unguarded) | Only fully optional in one of the two |
| `weave_multidomain_crane` → weave-neuro | `weave_gaming_perf.py` | Python import, not shipped |
| `qis_virt_lab` (`truecore`, `qbase`, `circuits`) | `run_qcviz.py` | Not listed in `DEPENDENCIES.md`; also needs a built `target/debug/qcviz-render.exe` |
| `torch`, `numpy`, `matplotlib` | `waveflow.py`, ray tracer, charts | Third-party, not declared anywhere in the repo |

`DEPENDENCIES.md` lists only the first four Python edges; the `qis_virt_lab`
edge and the third-party requirements are undocumented (REVIEW F8).

## 10. Known deviations from the documentation

- The repository name and the old stub README promise a "WGPU stack"; there is
  no `wgpu` dependency and no backend. `weave-wgpu` is an API *model*.
- `weave-demo`'s banner claims `HLSL -> QSL -> QIS -> Rasterize`; the
  rasterisation it performs uses hand-built `HLT` programs, and its own shader
  compiles to a 0-byte QIS2 payload (REVIEW F5).
- `wave-translator`'s `qis_binary` looks like a container but is a marker plus
  source text (REVIEW F6).
- `weave-rt`'s `qcviz_rs/out/viewer.html`, `circuit_*.spec.txt` are committed
  renderer output, not inputs; only `qcviz-render` reads the `.spec.txt` files.

`docs/REVIEW.md` carries the measurements, the command log and the severity
grading for all of the above.
