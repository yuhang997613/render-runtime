# Review — GPU & Render Runtime (Rust)

Review pass over the exported `render-runtime` repository, 2026-11-25.
Scope: documentation, workspace build/test wiring, and CI. **No crate source was
modified** — the sources are byte-pinned by `PROVENANCE.json` and were treated as frozen.

Toolchain used: `cargo 1.96.0`, `rustc 1.96.0`, `Python 3.13.5`, Windows 10 host, offline
(local crates.io cache only).

---

## 1. Verdict

**Pass with documented exclusions.** Five of the eight crates build and test offline
(58 tests, exit 0). Three cannot resolve inside this repository because their `qslc`
dependency is a sibling repository (F-1); they are excluded from the workspace and from
CI, and that exclusion is now explicit rather than implied.

The most serious defect found was not in the code but in the *repository*: before this
pass there was no workspace root manifest, so `cargo metadata` at the repository root
answered with the **monorepo's** metadata (exit 0 — a silently wrong answer) while every
crate directory failed with "believes it's in a workspace when it's not" (exit 101).
Nothing in the repository could be compiled and CI did not try. Both are fixed.

## 2. Findings

Severity: **H** = blocks the repository's stated purpose, **M** = wrong result or
false signal, **L** = hygiene, **I** = informational.

| ID | Sev | Finding | Evidence | Status |
|---|---|---------|----------|--------|
| **F-1** | H | **`qslc` is missing, so 3 of 8 crates cannot build.** `weave-shader` and `watt-rt` declare `qslc = { path = "../qslc" }`; `weave-demo` depends on both. `render-runtime/qslc` does not exist (the compiler is a sibling repository). 58 of 118 provenance files and **420 of 478 `#[test]`s are unbuildable/unrunnable here**. | `Test-Path .\qslc` → `False`; standalone-clone probe: `cargo check --offline` in `weave-demo` → exit 101, `failed to get \`qslc\` as a dependency … failed to load source for dependency \`qslc\` … unable to update …/qslc` | Documented: excluded from workspace + CI, caveats in README/LAYOUT. Not fixable here (sources frozen; no network). |
| **F-2** | H | **No workspace root manifest.** Cargo walked up into the enclosing WeaveSummer workspace. At the repository root `cargo metadata` returned the monorepo's 12 packages with exit 0; inside any crate it returned exit 101. | Before the fix: root `cargo metadata --offline` → exit 0, `workspace_root = …\WeaveSummer`, members `qslc, wave-translator, weave-rt, watt-rt, weave-shader, weave-wgpu, wop-llvm, weave-fw, wgb, weave-demo, weave-os-core, qcviz-rs`; `weave-rt` `cargo metadata` → exit 101 `current package believes it's in a workspace when it's not … workspace: …\WeaveSummer\Cargo.toml` | **Fixed** — root `Cargo.toml` (virtual workspace, 5 members, 3 excluded). Verified: root `cargo metadata --offline --locked` → exit 0, 5 members. |
| **F-3** | H | **CI never compiled anything.** `.github/workflows/ci.yml` ran only `python verify.py`, which checks provenance hashes, Python compilation and README links. A repository of 8 Rust crates could go red only on a hash mismatch. | Original workflow content (13 lines, one step after checkout/toolchain setup) | **Fixed** — new workflow: `verify` job + `workspace` matrix (metadata/check/test per member) + `qslc-gated` job that asserts the documented exclusion. |
| **F-4** | M | **Fence waits do not wait.** `weave-rt::fence::Fence::wait` ignores `_timeout_ms` and spins on an atomic forever — a never-signalled fence hangs the caller. `wave-translator::dx12::fence::WaveFence::wait` spins 100 times and then **force-stores the requested value** and returns `true`, fabricating completion. | `weave-rt/src/fence.rs` (`loop { … yield_now() }`, timeout unused); `wave-translator/src/dx12/fence.rs:20-29` (`for _ in 0..100 {…} self.value.store(value, …); true`) | Reported only (sources frozen). Documented in ARCHITECTURE §4. |
| **F-5** | M | **Command submission is modelled, not executed.** `CommandQueue::execute` iterates commands with an empty body, then clears them and bumps a fence; `wait_idle()` is empty; `MemoryManager::copy_gpu_to_gpu` only sets `l2_cache_dirty`; `weave-wgpu::WeaveGpuDevice::poll` is a no-op. `execute_command_list` therefore returns `Ok(fence)` having done no work on this path. | `weave-rt/src/queue.rs:45-57`, `queue.rs:56-57`, `memory.rs:91-93`, `weave-wgpu/src/device.rs:210-212` | Reported. ARCHITECTURE §8 marks the layer "modelled, not executed". |
| **F-6** | M | **Leaks at the C ABI boundary.** `weave-rt` emits 9 warnings under `cargo check`, three of them `unused return value of Box::<T>::from_raw` in the destroy/unload functions — the `Box` is dropped on the floor, so `weave_device_destroy`, `weave_qis_unload` and `weave_llm_scheduler_create`'s teardown leak their allocations. | `cargo check --offline --workspace` → exit 0 with `warning: unused return value of Box::<T>::from_raw that must be used` at `weave-rt/src/ffi.rs:14, 84, 116` (+6 other warnings) | Reported only. |
| **F-7** | M | **QIS2 payloads for graphics shaders are placeholders.** Per the emitter's own note, `qslc` lowers `wgeo`/`wtex`/`wpmat`/`wvconstruct` to **NOP placeholders** under its golden-corpus contract. A `--qis` artefact therefore proves the front-end contract, not executable rasterisation; real graphics execution goes through `watt-rt`'s QSL interpreter. | `weave-shader/src/qsl_gen.rs:210-212` (comment), `watt-rt/src/qsl_front.rs:5-11` | Documented in README "Limitations" and ARCHITECTURE §5.3. |
| **F-8** | L | **Test-shaped modules compiled into the library.** `watt-rt/src/p9c_integration_test.rs` (19 `#[test]`s) and `watt-rt/src/scene_demo.rs` are declared as `pub mod` in `lib.rs` and referenced nowhere else. Test code ships in the `cdylib` and widens the public API. | `watt-rt/src/lib.rs:31-32`; grep for the module names returns only those two lines | Reported. Recommend moving to `watt-rt/tests/`. |
| **F-9** | L | **Unused-on-the-pipeline module.** `weave-shader/src/qsl_optimizer.rs` (35 KB: `Ty`, `BinOp`, `Expr`, `Stmt`, `QslOptimizer`) is declared `pub mod` but imported by neither `compiler.rs` nor `pipeline.rs`; the compiler comment says the textual rewriter was dropped because it reordered lines and broke declare-before-use. | grep `QslOptimizer` → only `qsl_optimizer.rs` and `lib.rs:7`; `weave-shader/src/compiler.rs:78-82` comment | Reported. |
| **F-10** | L | **Test writes into the source tree.** `wave-translator`'s `test_disk_pso_cache` creates `.pso_test_cache/` in the crate directory and deletes it on success; a panic leaves it behind. | `wave-translator/src/lib.rs:353-376`; test run exit 0 | Reported (test passes; 11/11). |
| **F-11** | L | **Four incompatible texture-format enums** describe the same concept at four layers: `weave-rt::descriptor::TextureFormat`, `weave-wgpu::device::TextureFormat`, `wave-translator::Format`, `watt-rt::wtex::TextureFormat`. Mapping between them is manual and untested end-to-end. | grep `pub enum TextureFormat` / `pub enum Format` across crates | Reported. Consolidation is blocked by the frozen sources. |
| **F-12** | L | **No MSRV declared.** No manifest carries `rust-version`. Verified working on 1.96.0; no older toolchain was available offline to bisect a floor, so the README deliberately does not claim one. | all 8 `Cargo.toml` files | Documented. Add `rust-version` when sources are unfrozen. |
| **F-13** | I | **`qcviz-rs` has no relationship to the GPU stack.** It is a zero-dependency quantum-circuit SVG renderer: no dependency edge to any other crate and no shared type. It is in this export because it lived in the same monorepo. | `qcviz-rs/Cargo.toml` (no dependencies); no crate depends on it | Documented as a bundled tool in README/LAYOUT. |
| **F-14** | I | **`gpu_hello.cu` is a dead artefact.** A 3-line CUDA probe (`k<<<2,32>>>`, `cudaGetErrorString`) with no build rule, no `nvcc` invocation and no CI step. | `gpu_hello.cu` (230 B); no reference in `Makefile`/CI/manifests | Left in place (provenance-pinned); not a build target. |
| **F-15** | I | **`cdylib` crate types are justified, not boilerplate.** Both `weave-rt` and `watt-rt` export real `#[no_mangle] extern "C"` surfaces (`weave_device_*`, `weave_qis_*`, `weave_llm_scheduler_create`; `string_world_*`). Noted so a future reviewer does not "clean up" the crate-type. | grep `#[no_mangle]` in `weave-rt/src/ffi.rs`, `watt-rt/src/string_world_ffi.rs` | Informational. |

### Findings that are *not* defects

- `rand 0.8` is used (`llm_scheduler.rs:364-365`, jitter), not a stray dependency.
- `bitflags 2` is used (`weave-wgpu/src/adapter.rs:35`, `Features`).
- The nine `weave-rt` warnings are all warnings, not errors; `cargo check` stays green.

## 3. Command log

Every command below was executed in this session; exit codes are the observed ones.
`cwd` is the repository root unless stated.

### 3.1 Repository self-check

| # | Command | Exit | Result |
|---|---|---:|---|
| 1 | `python verify.py` | **0** | `ok provenance`, `ok python-compile`, `ok readme-links`, `PASS` |
| 2 | `python verify.py` (final, after all edits) | **0** | same three checks, `PASS` |

### 3.2 Resolution — before the workspace fix

| # | Command | Exit | Result |
|---|---|---:|---|
| 3 | `cargo metadata --offline --format-version 1 --no-deps` | **0** | **Wrong answer**: `workspace_root` = the monorepo, 12 packages (`qslc`, `wop-llvm`, `wgb`, `weave-os-core`, …), `target_directory` = `…\WeaveSummer\target` |
| 4 | `cargo metadata --offline --no-deps --format-version 1` in `weave-rt/` | **101** | `error: current package believes it's in a workspace when it's not … workspace: …\WeaveSummer\Cargo.toml` |

### 3.3 Resolution and build — after the workspace fix

| # | Command | Exit | Result |
|---|---|---:|---|
| 5 | `cargo metadata --offline --format-version 1 --no-deps` | **0** | 5 members: `weave-rt`, `weave-fw`, `weave-wgpu`, `wave-translator`, `qcviz-rs` |
| 6 | `cargo metadata --offline --locked --format-version 1` | **0** | lockfile consistent |
| 7 | `cargo check --offline --workspace` | **0** | `Finished dev profile in 3.45s`; 9 warnings, all in `weave-rt` |
| 8 | `cargo check --offline --locked --workspace --all-targets` | **0** | includes the `weave-wgpu` example target |
| 9 | `cargo test --offline --workspace` | **0** | `qcviz-rs` 0, `wave-translator` 11, `weave-fw` 8, `weave-rt` 33, `weave-wgpu` 6 → **58 passed, 0 failed** |
| 10 | `cargo test --offline --locked --workspace` | **0** | same 58, plus 0 doc-tests |

### 3.4 The three qslc-dependent crates

| # | Command | Exit | Result |
|---|---|---:|---|
| 11 | `cargo check --offline` in `weave-shader/` | **101** | `current package believes it's in a workspace when it's not` (ancestor-workspace capture) |
| 12 | `cargo check --offline` in `watt-rt/` | **101** | same |
| 13 | `cargo check --offline` in `weave-demo/` | **101** | same |
| 14 | Standalone-clone probe: `cargo check --offline` in `<temp>/weave-demo/` | **101** | true root cause: `failed to get \`qslc\` as a dependency of package \`watt-rt\`` … `unable to update <temp>\qslc` |
| 15 | Standalone-clone probe: `cargo metadata --offline --no-deps` in `<temp>/weave-shader/` | **0** | resolves with no workspace error; the `qslc` path dep is recorded but not loaded |
| 16 | Standalone-clone probe: `cargo metadata --offline --no-deps` at `<temp>` root | **0** | 5 members — the root manifest behaves the same outside the monorepo |

### 3.5 Executable demos

| # | Command | Exit | Result |
|---|---|---:|---|
| 17 | `cargo run --offline -q -p weave-wgpu --example graphics_pipeline_demo` | **0** | `Available adapters: 1`, `Adapter 0: Weave ZEUS PC`, `Vendor: 0x1EAF`, `Backend: WeaveNative`, `=== Graphics Pipeline Demo Complete ===` |
| 18 | `cargo run --offline -q -p qcviz-rs --bin qcviz-render -- <spec.txt> <out.svg>` | **0** | stdout `SVG-OK bytes=2196 ops=4 qubits=2 title=Bell pair`; file starts `<svg xmlns=… width="940" height="380" …>` |

The `weave-demo` binaries (`triangle_demo`, `shader_info`, `fusion_bench`) have no
`--help` flag and **could not be run at all** — they are in the `qslc`-gated crate (F-1).
`wshader` is likewise unbuildable here. `qcviz-render` prints
`usage: qcviz-render <spec.txt> <out.svg>` and exits 1 when called without arguments
(read from `src/main.rs:50`, not executed, because exit 1 would be ambiguous evidence).

## 4. Changes made

Only files this repository owns were touched. `PROVENANCE.json` and every crate source
file are byte-identical to the export.

| File | Change |
|---|---|
| `Cargo.toml` | **New.** Virtual workspace root: 5 members, 3 documented exclusions, `[workspace.package]` metadata, `profile.dev.debug = 0`. Pins cargo to this checkout and stops the silent monorepo resolution (F-2). |
| `Cargo.lock` | **New.** 20 packages (5 members + `rand`/`bitflags` trees incl. `libc`, `wasi`), committed so builds are reproducible and `--locked` works offline. |
| `README.md` | Rewritten: what/why, crate table, three pipeline diagrams, build matrix with per-crate status, quick start with verified commands, shader example with the QSL dialect contract, applications, limitations (all F-items user-visible), provenance, documentation index. |
| `docs/ARCHITECTURE.md` | Replaced the 3-line stub: layer map, per-crate module tables, memory/buffer model (3 distinct notions), execution and threading model, shader contract (HLSL subset → QSL dialect → QIS2), extension points, invariants, real-vs-modelled status matrix. |
| `docs/LAYOUT.md` | **New.** Directory inventory with file counts/sizes, build matrix detail, generated/side-effect paths, "where to look for X" index, scaffolding-vs-artefact split. |
| `docs/REVIEW.md` | **New.** This document. |
| `Makefile` | `verify` kept; added `check`, `test`, `demo`, `ci`, `help`, and `.PHONY`. |
| `.github/workflows/ci.yml` | Rewritten: `verify` job (Python self-check), `workspace` job with a per-crate matrix (`cargo metadata --locked`, `cargo check --locked --all-targets`, `cargo test --locked`), and a `qslc-gated` job that fails if the documented exclusion ever changes silently. |

### Why the excluded crates are excluded (not silently skipped)

A workspace that contains an unresolvable path dependency cannot resolve *at all* — one
missing `../qslc` would take the five healthy crates down with it. So:

- `members` = the five crates that resolve standalone;
- `exclude` = `weave-shader`, `watt-rt`, `weave-demo`, with the reason written in
  `Cargo.toml`, README's build matrix, LAYOUT §3.2 and the CI `qslc-gated` job.

Consequence, stated plainly: **420 of 478 in-repo tests never run in this repository's
CI.** That is a property of the export, not of this review, and it is now visible in
three places instead of zero.

## 5. How to re-verify

```bash
python verify.py                                     # expect PASS, exit 0
cargo metadata --offline --locked                    # expect 5 members, exit 0
cargo check  --offline --locked --workspace --all-targets   # expect exit 0, 9 warnings
cargo test   --offline --locked --workspace          # expect 58 passed, exit 0
cargo run    --offline -p weave-wgpu --example graphics_pipeline_demo   # expect exit 0
```

Cross-checks that should *still fail*, by design:

```bash
cargo check --offline -p weave-shader   # error: package not a member (qslc-gated)
```

and a re-hash of `PROVENANCE.json` (what `verify.py` does) must still match all 118 files.

## 6. Residual risks and what would change this verdict

1. **The unrunnable 420 tests are the real coverage.** `watt-rt` alone carries 355 tests
   over the software rasteriser and shader executor. If a sibling `qslc` checkout is
   added, this review's "pass" should be revisited against those tests — several
   statements in ARCHITECTURE §8 about `watt-rt` are marked *(inferred)* for exactly this
   reason.
2. **`Cargo.lock` was resolved on Windows.** It contains Linux-only (`libc`, `wasi`)
   packages, so Linux resolution is consistent, but the CI matrix itself was authored
   here and only its commands — not the hosted runner — were executed. Local equivalents
   with `--offline` all exit 0.
3. **No MSRV verification** (F-12): only 1.96.0 was available.
4. **`weave-wgpu`'s object model is shape-only** (F-5). If someone later maps API ids onto
   `MemoryManager` regions, the memory section of ARCHITECTURE §3 changes.
5. **F-4 is a latent hang.** Nothing in the current test suite waits on a fence that is
   never signalled, so CI is green — but a new test could hang rather than fail.
