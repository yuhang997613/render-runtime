# Architecture — GPU & Render Runtime (Rust)

This document describes how the eight crates fit together: the module map, the memory and
buffer model, the execution/threading model, the shader contract between `weave-shader`,
`qslc` and `weave-rt`/`watt-rt`, and the extension points that are actually load-bearing.

Everything here is derived from source in this checkout and from commands that were run
against it (see [REVIEW.md](REVIEW.md) for the command log). Where a statement is an
inference from source rather than an observed run, it is marked *(inferred)*.

---

## 1. Layer map

The stack has five layers. Only the upper four exist in this repository; `qslc` is a
sibling repository, reached by a path dependency.

```
 layer                crate(s)                         owns
 ───────────────────  ──────────────────────────────   ────────────────────────────────────
 API surface          weave-wgpu                       adapters, devices, buffers, textures,
                      wave-translator                  pipelines, encoders, bundles; DX12/VK
                                                       object models and translation
 Render runtime       watt-rt                          geometry, raster, texture, ROP, RT,
                                                       wave-SIMD shaders, tensors, benchmarks
 Device runtime       weave-rt                         PCUs, memory, NoC, queues, fences,
                                                       DRM/WDDM shims, C ABI, QIS2 interpreter
 Firmware             weave-fw                         boot/BIST, 5-domain FSM, DVFS, thermal,
                                                       interrupts, mailbox, microcode, PMU
 ───────────────────  ──────────────────────────────   ────────────────────────────────────
 Shader compiler      weave-shader  ──►  qslc          HLSL → QSL (here); QSL → QIS2 (qslc,
                                                       NOT in this repository)
```

Dependency edges, exactly as declared (path deps only, plus two registry crates):

```
  weave-demo ──► watt-rt ──► weave-shader ──► qslc ──► (sibling repo)
      │            │              │
      │            └──────────────┴──────────► weave-rt ──► rand 0.8
      └──────────────────────────────────────► weave-rt

  weave-wgpu ──► bitflags 2
  wave-translator ──► (no dependencies)
  weave-fw        ──► (no dependencies)
  qcviz-rs        ──► (no dependencies)
```

`weave-wgpu`, `wave-translator`, `weave-fw` and `qcviz-rs` are leaves with no path
dependencies, which is why they build in isolation; see the build matrix in
[LAYOUT.md](LAYOUT.md).

## 2. Crate and module map

### 2.1 `weave-rt` — device runtime (17 modules, 18 files)

| Module | Responsibility |
|---|---|
| `context` | `DeviceConfig` (256×256 PCUs, 64 GiB HBM, 2200 MHz, 600 mV), `DeviceInfo`, `WeaveDevice` — the composition root that owns PCUs, memory, NoC and the four queues |
| `device` | `DeviceType`, `DeviceCaps`, `create_device`, `vendor_name` (Weave id `0x5756` = "WV") |
| `pcu` | `PcuArray` (256×256 `PcuState`), per-PCU frequency/voltage, `get_total_power_w`, `TaskDomain` |
| `domain` | `PhysicalDomain` = Electronic / Photonic / Magnetic / Quantum / Thermal, `Fsm5dScheduler` (5-domain PCU partitioning) |
| `memory` | `MemoryManager`: 4 GiB eMRAM + HBM3e bump allocator, bandwidth table (eMRAM 8192 GB/s, HBM3e 1638.4 GB/s, LPDDR5x 100 GB/s), L2 dirty tracking |
| `emram` | `EmramManager`: 1 MiB-bank bitmap allocator with contiguous-run search, ownership by `TaskDomain`, `defragment` |
| `noc` | `NocPacket`, `NocRouter`, `NocScheduler` — flit-level network model |
| `queue` | `QueueType` (Graphics/Compute/Copy/Neural), `CommandQueue` with a 65 536-command cap and monotonic fence values |
| `command` | `CommandType` (11 kinds), `Command` with hand-written `estimated_us`, `CommandBuffer` (record/close/reset/execute_on) |
| `fence` | `Fence` over `AtomicU64`, `signal`/`wait`/`get_completed_value` |
| `descriptor` | `DescriptorType`, `TextureFormat`, `DescriptorHeap` (free-list allocator) |
| `qis_exec` | The real interpreter: full QIS2 opcode set (QOP/WOP/MOP/TOP/POP/EMQ/BRH/LSU/…), `QisProgram`, `RegisterFile`, `ExecutionContext`, texture objects, render targets, vertex/`Rasterizer`, wave intrinsics |
| `drm` | Linux-shaped shim: `DrmCard`, `GemObject`, `DrmIoctl`, `DrmDriver`, `KernelInterface` |
| `wddm` | Windows-shaped shim: `WddmMiniport`, `WddmUmd` |
| `ffi` | C ABI for the `cdylib`: `weave_device_create/destroy`, `weave_qis_load/execute/unload`, `weave_llm_scheduler_create`, … |
| `llm_scheduler` | `KVCache`, `LlmConfig`, `LlmInput/Output`, `LlmScheduler` — LLM serving on the same queues (uses `rand` for jitter) |

### 2.2 `weave-shader` — HLSL front-end (11 modules + CLI + tests)

| Module | Responsibility |
|---|---|
| `types` | `ShaderStage`, `ScalarType`, `VectorSize`, `MatrixSize`, `TextureDim`, `ShaderType`, `BindType`, `Semantic`, `InputElement`, `ShaderReflection`, `CompiledShader` |
| `hlsl_preprocess` | `#define`/`#include`/conditional preprocessing; `PreprocessResult` keeps a line map |
| `hlsl_lexer` | `HlslTokenKind` / `HlslToken` / `HlslLexer` |
| `hlsl_parser` | `HlslAST` = structs + cbuffers + wave buffers + resources + functions; `RawType`, `Stmt`, `Expr`, `BinaryOp`, `UnaryOp`, attributes (`[numthreads]`, `[maxvertexcount]`, `[outputcontrolpoints]`) |
| `shader_reflect` | `Reflector` → `ShaderReflection` (bindings, cbuffer layout, inputs/outputs, wave count) |
| `qsl_gen` | `QslGenerator` → QSL text + `QslGenOutput { qsl_source, reflection, wave_op_count, instruction_count }`; owns the dialect's emission rules |
| `qsl_stdlib` | `StdlibFunc` table: HLSL intrinsic → QSL spelling (`wsin`, `wcos`, `wsqrt`, `wlength`, …) |
| `qsl_optimizer` | `QslOptimizer` over a let/SSA IR; **not** applied on the `qslc` path — the comment in `compiler.rs` explains that the textual rewriter used to reorder lines and break declare-before-use |
| `pipeline` | `PipelineDesc`, `BlendState`, `RasterState`, `DepthStencilState`, `RootSigDesc`, `CompiledPipeline`, `ShaderCache`, `PipelineCompiler` |
| `shader_disk_cache` | `OnDiskShaderCache` — content-addressed QSL/QIS2 cache on disk |
| `compiler` | `WeaveShaderCompiler`: preprocess → lex → parse → reflect → gen → `qslc::QSLCompiler::compile`; returns `CompiledShader` with `qis_binary` **or** `qsl_errors` (never a silent empty binary) |
| `bin/wshader` | CLI: `--stage`, `--entry`, `--qsl`, `--qis`, `--qsl-only` |
| `tests/qsl_dump` | Dumps generated QSL for a texture-sample and a lit fragment shader |
| `vertex_VSMain.qis2`, `fragment_PSMain.qis2` | 77 B / 69 B checked-in QIS2 payload fixtures |

### 2.3 `watt-rt` — WATT render runtime (33 modules)

| Group | Modules |
|---|---|
| Graphics pipeline | `wgeo` (IA → VS → clip → cull → 8×8 tile raster), `wtex` (address/filter/mip/format), `wrop` (depth/stencil, blend, sRGB, logic ops), `wrt` (BLAS/TLAS BVH, Möller–Trumbore, ray packets), `wgfx_pipeline` (`GraphicsPipeline`, `RenderMode`, built-in fragment shaders), `wshader` (32-lane wave executor + `parse_qsl_*` for 9 stages), `shader_executor` (`ShaderExecutor` trait, `QslInterpreter`, `ShaderBackend`), `qsl_front` (drives `qslc`'s lexer/parser, lowers AST to wave IR), `pipeline` (`WattPipeline`, `ProcessedFrame`, `EstimatedPerf`) |
| Neural / compute | `tensor` (`Tensor`, `ComplexWaveTensor`, `LinearLayer`, `Conv2dLayer`, `MLP`, RNG), `wave_tensor`, `wave_gemm`, `sgemm` (reference / tiled / wave-SIMD), `wave_nn` (relu…layer_norm, conv2d, pooling), `wave_mlp`, `conv_fft` (direct/im2col/FFT convolution), `parallel_algos` (reduce/scan/sort/histogram), `wave_intrinsics` (`Wave32` ballot/shuffle/reduce), `scheduler` (`NeuralScheduler`), `model` (`ModelRegistry`), `crane_wave` (CRANE wave model + Bayesian confidence) |
| Image / quality | `upscale`, `denoiser`, `framegen` (frame generation), `quality` (`QualityLevel`, `UpscaleRatio`, `QualityProfile`), `bayesian_render` (adaptive sampling regions), `fusion_render` (five-domain fusion benchmark) |
| Infrastructure | `profiler` (`Profiler`, `ProfilerEvent`, `RangeStats`), `compute_queue` (`ComputeQueue`, `CommandList`, `BarrierType`, `Event`), `string_world_ffi` (C ABI for the `cdylib`) |
| Demos-in-library | `gpgpu_demos`, `scene_demo`, `p9c_integration_test` (19 `#[test]`s compiled into the library, not into `tests/`) |

### 2.4 `wave-translator` — DX12/Vulkan translation (18 files)

| Module | Responsibility |
|---|---|
| `dx12::command_list` | `WaveGraphicsCommandList` with 17 `GraphicsCmd` variants (`clear_rtv`, `ia_set_*`, `rs_set_viewports`, `set_pipeline_state`, `draw_indexed`, …), close/reset lifecycle |
| `dx12::pipeline_state` | `PipelineStateDesc` + `hash()`, `PsoCache` (LRU, `with_max_entries`), `BlendDesc`/`RasterDesc`/`DepthStencilDesc` |
| `dx12::root_signature` | `WaveRootSignature`, `RootParameter`, `DescriptorRange`, `translate_to_binding_model()` → `QslBinding` |
| `dx12::descriptor`, `heap`, `resource`, `swapchain`, `queue`, `fence`, `device` | Descriptor tables, heap allocator, `WaveResource`, `WaveSwapchain`, `WaveCommandQueue`, `WaveFence`, `WaveDevice` + `DeviceBackend` trait |
| `vk` | `VkGraphicsPipelineCreateInfo` and friends, `VkCmd`, `translate_vk_pipeline`, `vk_cmd_to_wave` |
| `command_translate` | `CommandTranslator` → `TranslatedCommandBuffer { qsl_source, qis_binary, estimated_cycles, pcu_domains }` |
| `resource_state` | `ResourceState`, `StateTracker` with implicit barrier insertion on transition |
| `fence_tracking` | `FenceTracker`, `QueueSubmission`, `TimelineWait` |
| `pso_cache` | `DiskPsoCache` (hash → `CachedPsoEntry`, hit-rate accounting) |
| `shader_hlsl` | `HlslShader::compile` → QSL + QIS2 + per-stage register counts |

### 2.5 `weave-fw` — firmware (9 modules)

`boot` (PowerOn → ClkInit → Bist → FwLoad → Handshake → Running, BIST over 65 536 PCUs),
`fsm5d` (12-step cycle across E/P/M/Q/Th with per-domain utilisation), `power`
(`PowerState` Off/Sleep/Nominal/Turbo(+), per-PCU DVFS, gating, hotspot), `thermal`
(zones, trips, fan curves, `ThrottleAction`), `interrupt` (9 `IrqSource`s, priorities,
masking, `service_all`), `mailbox` (host↔firmware message rings, 14×`u32` payloads),
`microcode` (`UcodeEngine`: SETCLKF/NOP/WRITEREG/TRACE), `error_recovery`
(ECC single/double bit, PCU hang, watchdog escalation), `perf_counters` (`Pmu`).

### 2.6 `weave-wgpu` — WGPU-shaped API (5 modules + example)

`adapter` (`WeaveAdapter`, `AdapterInfo`, `Features` bitflags, `Backend::WeaveNative`),
`device` (`WeaveGpuDevice`, `Limits`, `DeviceDesc`, `WeaveBuffer`, `WeaveTexture`,
`WeaveBindGroup`, id newtypes), `pipeline` (`RenderPipelineDesc`, `ComputePipelineDesc`,
`VertexState`/`FragmentState`, `PipelineCache`), `command_encoder` (`WeaveCommandEncoder`,
`RenderPass`, `ComputePass`, `WgpuCmd`, `CommandBuffer`), `render_bundle`,
`examples/graphics_pipeline_demo.rs`.

### 2.7 `weave-demo` — demos (1 lib + 3 bins)

`e2e_test` (lib; cross-crate: HLSL→QSL→`wshader` parse→UAV write, QIS2 program format,
branching, wave ops), `triangle_demo`, `shader_info`, `fusion_bench`.

### 2.8 `qcviz-rs` — SVG renderer (1 file)

`spec` parser (`title`/`qubits`/`result`/`op`), lane layout, palette per op kind
(`gate`/`wave`/`sys`/`meas`), writes a 940-px-wide SVG. Zero dependencies.

## 3. Memory and buffer model

Three distinct "buffer" notions exist; they are not the same object and do not share an
allocator.

**1. Device memory (`weave-rt::memory`).** `MemoryManager` composes an `EmramManager`
(4 096 MiB, fixed) with an HBM3e bump allocator sized from `DeviceConfig::hbm_gb`
(default 64 GiB). eMRAM allocations are bank-granular (1 MiB banks) with a contiguous-run
search and `defragment()`; HBM allocations are offsets from an append-only list — freeing
HBM is not modelled. A `MemoryRegion` table exposes `[eMRAM | HBM3e]` base/size pairs, and
`MemoryType::Lpddr5x` exists for bandwidth accounting only.

**2. QIS2 execution storage (`weave-rt::qis_exec`).** The interpreter owns an eMRAM byte
vector sized `pcu_width * pcu_height * 256` (16 MiB at the default 256×256) plus a
`RegisterFile`, `TextureData`, `RenderTarget` and `Symbol` table. This is the storage the
shader actually reads and writes; `WeaveDevice::execute_qis*` builds a fresh
`ExecutionContext` per call, so state does not persist across submissions.

**3. API objects (`weave-wgpu`).** `WeaveBuffer`/`WeaveTexture`/`WeaveBindGroup` carry a
monotonic id (`BufferId(u64)`, `TextureId`, `TextureViewId`) and a `Desc`. There is no
mapping of those ids onto `MemoryManager` regions yet *(inferred: no call site connects
them)* — the API layer models the shape and the validation, not the residency.

Shader-visible resource kinds, as the reflection and the wave executors see them:
`cbuffer` (scalar constants), `srv`/`uav` (wave handles via `wtex(slot, 0)`), `sampler`
(scalar handle), `wave`/wave-tensor buffers, `groupshared` (`gsm_store`/`gsm_load`), and
per-stage inputs (`wgeo` for POSITION/NORMAL, `wtex` for TEXCOORD, `dispatch_thread_id`
and friends for compute).

## 4. Execution and threading model

**Single-threaded by construction.** Across all eight crates there is no
`std::thread::spawn`, no `Mutex`/`RwLock`, no `rayon`, no `async`/`tokio`: a workspace-wide
search returns exactly one concurrency primitive, `Arc<AtomicU64>` inside
`wave-translator::dx12::fence::WaveFence`. `weave-rt::fence::Fence` uses an `AtomicU64`
plus `thread::yield_now()`. Consequently every model in the repo is deterministic and
can run under `cargo test` without flags.

**Queues.** `WeaveDevice` owns four `CommandQueue`s (Graphics, Compute, Copy, Neural),
each holding its own clone of the `PcuArray`. `CommandBuffer::execute_on` closes the
buffer and moves commands into the queue (`QueueFull` above 65 536 commands); `execute()`
then bumps the queue's fence value and returns it. **Recording is real; execution is
modelled** — the per-command loop body is empty and `wait_idle()` is a no-op
(`weave-rt/src/queue.rs`). `Fence::wait` spins without honouring its `timeout_ms`
argument; `WaveFence::wait` bounds itself to 100 yields and then force-stores the target
value, i.e. it fabricates completion.

**PCUs and domains.** The device is 65 536 PCUs (256×256). `PcuArray` models
per-PCU clock/voltage/power; `Fsm5dScheduler` partitions PCUs across five physical
domains (Electronic, Photonic, Magnetic, Quantum, Thermal) and advances one domain per
tick; `weave-fw::fsm5d` mirrors that cycle in the firmware layer with a 12-step
microcode program.

**Wave model.** Shader execution is 32-lane SIMD: `watt-rt::wshader` runs a wavefront of
32 lanes and counts every QSL instruction as one wave-op; `watt-rt::wave_intrinsics`
exposes ballot/shuffle/reduce over the same width; `SgemmConfig`/`WaveGemmConfig` carry
tile and wave-size parameters that drive the GEMM models.

**Tiles.** `wgeo` emits 8×8 pixel tiles with coverage masks and barycentrics, which is
what the tile-based deferred rendering path in `wgfx_pipeline` consumes. That is the only
parallel-structure claim in the repo that is realised in code rather than in a comment.

## 5. Shader contract

The contract has three parts: what `weave-shader` accepts, what it emits, and what the
consumers require.

### 5.1 Accepted input (HLSL subset)

Structs with semantics, `cbuffer … : register(bN)`, `Texture2D`/`TextureCube`/`RWTexture2D`
`… : register(tN|uN)`, `SamplerState … : register(sN)`, `WaveBuffer` tensors, entry
functions annotated `[numthreads(x,y,z)]`, `[maxvertexcount(N)]`,
`[outputcontrolpoints(N)]`, and a large intrinsic surface (texture sampling incl.
`Gather`/`SampleCmp`/`SampleLevel`, derivatives `ddx`/`ddy`/`fwidth`, trig/sqrt/length,
atomics, groupshared, geometry `stream_append`, tessellation `set_edge_tess`/
`domain_location`, `discard`, wave intrinsics). The list is enumerated by `hlsl_parser`
(`RawType`, `UnaryOp`, `BinaryOp`) and by `qsl_stdlib`.

### 5.2 Emitted QSL (the `qslc-core` dialect)

Wrapper-less: statements only (`let`, assignment, calls, `barrier`, `return`). Header:

```
// weave-shader qslc-core | stage=<s> entry=<e> [wave_size=x,y,z] [max_vertex_count=n] [output_control_points=n]
```

Because `qslc` rejects unknown `@attributes`, every binding declaration is carried in a
trailing comment on the placeholder `let` that `qslc`'s declare-before-use rule requires:

```
// decl <kind> <name>[: <type>] [slot=<n>] [sem=<SEMANTIC>] [count=<n>]
```

with `<kind>` ∈ {`cbuffer`, `srv`, `uav`, `sampler`, `wave`, `input`, `groupshared`}.
Those placeholder `let`s are *declarations, not computation*: `watt-rt::qsl_front` folds
them into `QslMeta` (binding tables, stage, wave size, semantic map) and drops them from
the executable statement list; the stage runners then seed registers from those tables.
Kernels end on `barrier;`.

Two hard requirements follow, and both are enforced by tests rather than convention:

- **Declare before use** — `qslc`'s front-end has no forward references, so the emitter
  orders every declaration first.
- **Only the surface grammar** — `qslc::ast::Parser` has no unary-operator production and
  its lexer rejects `! ~ < > % & | ^`, so the dialect must express negation/comparison as
  call forms. `qsl_front` reports rather than mis-parses anything outside that grammar.

### 5.3 Compiled output (QIS2) and its consumers

QIS2 is a container: magic `QIS2`, version `0x0200`, symbol section, instruction stream,
entry symbol (`entry_point`), `_end` marker. `weave-rt::qis_exec::build_binary` and
`QisProgram::load` are the writer/reader pair; tests pin both the magic and the exact byte
length of a synthetic program. Two checked-in fixtures exist in `weave-shader/`
(`vertex_VSMain.qis2`, 77 B; `fragment_PSMain.qis2`, 69 B).

Consumers, selected by `watt-rt::shader_executor::ShaderBackend`:

| Backend | Path | Notes |
|---|---|---|
| `QslInterpreter` | QSL text → `qsl_front` → wave IR → `wshader` | No `qslc` needed at run time; full graphics semantics in software |
| QIS2 | QIS2 binary → `weave-rt::qis_exec::ExecutionContext` | Real opcode interpreter; exits with register/render-target state |

`weave-shader::compiler` never returns a silently empty payload: a `qslc` failure yields
`qis_binary = []` **and** a populated `qsl_errors` vector, which `wshader` prints and turns
into a non-zero exit code. That behaviour is deliberate (see the comments in
`compiler.rs` and `bin/wshader.rs`).

## 6. Extension points

These are the seams that a new backend, stage or benchmark should use.

| Seam | Location | Contract |
|---|---|---|
| New shader backend | `watt-rt::shader_executor::ShaderExecutor` trait + `ShaderBackend::create_executor` | Implement `dispatch_compute`/`execute_fragment`/… over `ExecutionLayout`; do not fork the executor |
| New graphics stage | `weave-shader::qsl_gen` (`ShaderStage`) + `watt-rt::wshader::parse_qsl_<stage>` + `wgfx_pipeline::set_compiled_*_shader_{qsl,hlsl}` | Each stage has a `Compiled*Shader` struct and a QSL entry marker (`stage=<s>`) |
| New QSL intrinsic | `weave-shader::qsl_stdlib` (`StdlibFunc`, `lookup_stdlib`) and the emitter arm in `qsl_gen` | Must have a QSL spelling `qslc` accepts and a `qsl_front::resolved_op` mapping |
| New device backend | `wave-translator::dx12::device::DeviceBackend` trait | The only trait-abstracted device boundary in the repo |
| New API-surface piece | `weave-wgpu` modules | Mirror WGPU naming and keep descriptors struct-shaped |
| New firmware behaviour | `weave-fw` modules + `microcode::UcodeEngine` | Add a `MicrocodeOp`, keep `FwError` exhaustive |
| New benchmark | `watt-rt::profiler` (`ProfilerEvent`, `RangeStats`) | Report ranges through the profiler rather than `eprintln!` |
| New demo | `weave-demo` (add a `[[bin]]`) | Bins must stay independent of network and GPU |

## 7. Invariants a change must preserve

1. **QIS2 wire format** — magic `QIS2`, version `0x0200`, layout pinned by tests; the
   interpreter and the fixtures depend on it.
2. **`// decl …` grammar** — the only channel for binding metadata between `weave-shader`
   and `watt-rt::qsl_front`. Changing it silently unbinds resources.
3. **`barrier;` terminator** and declare-before-use ordering in generated kernels.
4. **No `qslc` re-export** — `weave-shader` must not grow a second QSL grammar; the
   front-end is `qslc`'s lexer/parser by design (`qsl_front` module docs).
5. **PROVENANCE hashes** — crate sources and `.qis2` fixtures are byte-pinned; only docs,
   workspace scaffolding, `Makefile` and CI may change (see [REVIEW.md](REVIEW.md) §4).
6. **Workspace membership** — five members, three excluded; see [LAYOUT.md](LAYOUT.md).

## 8. Status matrix: real vs. modelled

| Layer | Status | Evidence |
|---|---|---|
| QIS2 interpreter (`qis_exec`) | **Executes** | 33 passing `weave-rt` tests, incl. `MAC 3*4+3*4=24` and program-format assertions |
| Firmware FSM/power/thermal/mailbox | **Executes** | 8 passing `weave-fw` tests |
| DX12/VK translation + PSO cache | **Executes** | 11 passing `wave-translator` tests |
| WGPU-shaped object model | **Executes (shape only)** | 6 passing `weave-wgpu` tests; `poll` is a no-op |
| qcviz SVG renderer | **Executes** | observed: 2 196-byte SVG for a 2-qubit spec |
| Software raster + `wshader` (watt-rt) | **Executes** *(inferred: 355 tests exist but cannot run here)* | `wgfx_pipeline` has 22 tests, `wshader` parses 9 stages |
| Queue submission / fences | **Modelled, not executed** | `queue.rs` empty loop; `Fence::wait` ignores timeout; `WaveFence::wait` fabricates completion |
| Memory copies | **Modelled** | `copy_gpu_to_gpu` only sets `l2_cache_dirty` |
| GPU presentation / surfaces | **Absent** | no windowing, no swapchain presentation path in `weave-wgpu` |
| Real GPU execution | **Absent** | no `wgpu`/Vulkan/Metal/D3D12 dependency anywhere |
