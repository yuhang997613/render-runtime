# Review — weave-gpu standalone readiness

**Repository:** `C:\Users\lenovo\WorkBuddy\Claw\brain\WeaveSummer\dist\github-repos\weave-gpu`
**Commit at review start:** `c80f804 chore: import weave-gpu from WeaveSummer monorepo`
(one untracked file present — see §1; `PROVENANCE.json` source commit
`a68ec4a0ce57ee1e455592095faafa563aa9da41`, 134 files, 1,786,579 bytes)
**Toolchain:** `cargo 1.96.0 (30a34c682 2026-05-25)`, `rustc 1.96.0 (ac68faa20 2026-05-25)`,
`python 3.13.5` (numpy 2.1.3, torch 2.11.0, matplotlib 3.10.0 present). Windows,
no network, `CARGO_NET_OFFLINE=true`, no release build.
**Verdict:** **publishable as a research slice — with one build blocker, two
cross-crate contract breaks and a demo that reports success for a failed
compile.** Every number below comes from a command in §3.

---

## 1. Method

1. Read the repository-level documents (`README.md`, `docs/ARCHITECTURE.md`,
   `DEPENDENCIES.md`, `PROVENANCE.json`, `CONTRIBUTING.md`, `SECURITY.md`,
   `LICENSE`, `Makefile`, `verify.py`, `.github/workflows/ci.yml`, `.gitignore`,
   `.gitattributes`) and the sibling publication `weave-qslc` for house style and
   for the counterpart of the `qslc` dependency.
2. Read all eight crate manifests, all eight `lib.rs`/`main.rs`, and the modules
   that carry the pipeline: `weave-shader` (compiler, pipeline, bin `wshader`,
   `tests/qsl_dump.rs`), `weave-wgpu` (device, pipeline, render_bundle),
   `weave-rt` (context, device, command, memory, qis_exec container + opcodes),
   `watt-rt` (`wgfx_pipeline` header, `parallel_algos`), `wave-translator`
   (`command_translate`), `weave-demo` (`triangle_demo`), `qcviz-rs` (`main.rs`).
3. Read the headers and the `__main__` blocks of all fourteen Python modules and
   the class/function inventory of each.
4. Inventoried the repository mechanically: per-directory file/byte/Rust-LOC
   counts, `unsafe` blocks, `TODO/FIXME/XXX/HACK`/`todo!()`/`unimplemented!()`
   markers, `.unwrap()` density, third-party and sibling imports per module.
5. Created the workspace manifest (`Cargo.toml`) and the lock file; everything
   else touched is documentation (see §8). No provenance-locked file was edited.
6. Ran the commands in §3 and captured exit code plus short output. Because the
   workspace cannot resolve without the `qslc` crate, build/test evidence was
   produced in a **byte-identical scratch copy** under `%TEMP%` with the sibling
   crate materialised at the path the manifests demand; the copy was verified
   against the repository before use and the repository itself was only ever run
   in the unresolved state, whose failure is itself recorded (§3 rows 1 and 2).
7. Re-ran `python verify.py` after the document rewrite and confirmed the
   working tree contains only the intended additions.

**Initial-state note.** The brief said no root workspace existed. What was
actually on disk was an **untracked** `Cargo.toml` (1,936 bytes) left by an
aborted attempt: correct `members` list, monorepo `[workspace.package]` /
`[workspace.dependencies]` copied, but `cargo metadata` failed with exit 101
because of the `qslc` path dependency. It was replaced by a reviewed manifest
with the same member list plus the documented sibling-layout requirement, the
profile tables copied from the monorepo root, and a generated `Cargo.lock`.

## 2. Files read

| Area | Files |
|---|---|
| Repository | `README.md`, `docs/ARCHITECTURE.md`, `PROVENANCE.json`, `DEPENDENCIES.md`, `CONTRIBUTING.md`, `SECURITY.md`, `LICENSE`, `Makefile`, `verify.py`, `.github/workflows/ci.yml`, `.gitignore`, `.gitattributes` |
| `weave-rt` | `Cargo.toml`, `src/lib.rs` (incl. its 7 tests), `context.rs`, `device.rs`, `command.rs`, `memory.rs` inventory, `qis_exec.rs` (`QisOpcode`, container encode/decode at 855–1000), `fence.rs`/`ffi.rs` inventory |
| `weave-shader` | `Cargo.toml`, `src/lib.rs` (incl. the pinned-gap tests at 240–418), `compiler.rs`, `pipeline.rs`, `src/bin/wshader.rs`, `tests/qsl_dump.rs`, `vertex_VSMain.qis2`, `fragment_PSMain.qis2` (byte-level) |
| `weave-wgpu` | `Cargo.toml`, `src/lib.rs`, `device.rs`, `pipeline.rs`, `render_bundle.rs` |
| `watt-rt` | `Cargo.toml`, `src/lib.rs`, `wgfx_pipeline.rs` (header), `parallel_algos.rs` (60–114), module inventory of all 34 files |
| `weave-demo` | `Cargo.toml`, `triangle_demo.rs`, `e2e_test.rs` (imports/constants) |
| `weave-fw`, `wave-translator`, `qcviz-rs` | `Cargo.toml`, `lib.rs`/`main.rs`, `command_translate.rs`, `dx12/` + `vk/` inventory |
| Python | headers + `__main__` + class/function inventory of `weave_render.py`, `weave_rt_render.py`, `weave_fusion_render.py`, `weave_render_pipeline_v2.py`, `weave_visual_reason.py`, `weave_render_benchmark.py`, `weave_gpgpu_benchmark.py`, `weave_gaming_perf.py`, `weave_fusion_charts.py`, `watt_llm.py`, `waveflow.py`, `run_qcviz.py`, `fix_watt.py`, `verify.py` |
| Sibling (read-only) | `weave-qslc/README.md`, `weave-qslc/docs/REVIEW.md`, `weave-qslc/qslc/Cargo.toml`, monorepo root `Cargo.toml`, `qslc/src/lir.rs` (QIS2 version) |

## 3. Commands and results

All commands ran from the repository root unless marked **scratch** (a copy at
`%TEMP%\wg-check` with `qslc/` present, `CARGO_TARGET_DIR=%TEMP%\wg-check-target`).
Every row was actually executed; exit codes are the process exit codes.

| # | Command | Exit | Result (short) |
|---:|---|---:|---|
| 1 | `git status --porcelain` (baseline) | **0** | `?? Cargo.toml` — the tree was otherwise clean |
| 2 | `cargo metadata --no-deps --format-version 1` (repo) | **101** | `failed to load manifest for workspace member …\watt-rt` → `failed to read …\weave-gpu\qslc\Cargo.toml` → `os error 3` |
| 3 | `cargo check --workspace` (repo) | **101** | same manifest-load failure; no compilation is attempted |
| 4 | `cargo metadata --no-deps --format-version 1` (**scratch**) | **0** | 9 packages (`qcviz-rs`, `watt-rt`, `qslc`, `weave-rt`, `weave-shader`, `wave-translator`, `weave-demo`, `weave-fw`, `weave-wgpu`), `resolve: null`, `target_directory` in `%TEMP%` |
| 5 | `cargo check --workspace --all-targets` (**scratch**) | **0** | 10.7 s; 0 errors; 24 warning sites in 4 crates (§6) |
| 6 | `cargo test --workspace --all-targets` (**scratch**) | **101** | `qslc` (external): `155 tests`, `154 passed; 1 failed` — `mir::tests::test_bennett_end_to_end_on_real_programs`, `panicked at qslc\src\mir.rs:2627: papers/ must be readable` |
| 7 | `cargo test --workspace --exclude qslc --all-targets` (**scratch**) | **0** | 5.1 s; **478 passed, 0 failed** (§4) |
| 8 | `cargo run -p weave-shader --bin wshader -- wg_min.hlsl --stage vertex --entry VSMain --qsl … --qis …` (**scratch**) | **0** | `WSHADER-OK … qsl_bytes=172 qis_bytes=77 ms=0.7`; QIS2 magic `QIS2`, version `0x0300` |
| 9 | … same, fragment shader sampling a texture (`albedo.Sample(samp0, uv)`) | **1** | `QSL->QIS compile failed (5 error(s)): [HIR] wrong number of arguments for 'wtex': expected 2, got 3 at line 6, col 0` |
| 10 | … same, resource **named** `tex` (`tex2D(tex, uv)`) | **1** | `QSL->QIS compile failed (1 error(s)): Expected Ident, got KwTex at line 4, col 5` |
| 11 | … same, vertex shader with a struct-typed parameter and a local struct (`VSOut o;`) | **1** | `QSL->QIS compile failed (2 error(s)): undeclared identifier 'input.pos' … 'input.uv'`; generated QSL contains `o.pos = t0;` with no `let o` |
| 12 | `cargo run -p weave-demo --bin triangle_demo` (**scratch**) | **0** | prints `[OK] Vertex shader compiled: 0 bytes QIS binary, 4 instructions` and `Compiled VS binary: 0 bytes`; rasterises 1,536 px with hand-built `HLT` programs; 55.2 ms debug build |
| 13 | `cargo run -p weave-demo --bin shader_info` (**scratch**) | **0** | prints the documented toolchain stages and metric list |
| 14 | `cargo run -p qcviz-rs --bin qcviz-render -- qcviz_rs/out/circuit_bell.spec.txt out.svg` (**scratch**) | **0** | `SVG-OK bytes=2009 ops=2 qubits=2 title=Bell state: H(q0) CNOT(q0,q1) MEAS` |
| 15 | `cargo run -p weave-rt --example qis2_probe -- <fixtures>` (**scratch**, probe added only in the copy) | **0** | `LOAD_OK vertex_VSMain.qis2 version=0x0200 insts=4`; `LOAD_FAIL fragment_PSMain.qis2 version=0x0300 err=Unsupported version: 0x0300`; `LOAD_FAIL wg_min.qis2 version=0x0300` (same error) |
| 16 | `python verify.py` (before and after the rewrite) | **0** | `ok provenance` / `ok python-compile` / `ok readme-links` / `PASS` |
| 17 | `python weave_render.py` | **0** | 1920×1080, 373.2 MPPS, 0.51 GOPS/sec, `[PASS]` |
| 18 | `python weave_rt_render.py` | **0** | 34.7 s, `[PASS]` (Whitted / path trace / AO comparison) |
| 19 | `python watt_llm.py` | **1** | `UnicodeEncodeError: 'gbk' codec can't encode character '\xb2'` at `watt_llm.py:395` |
| 20 | `$env:PYTHONIOENCODING="utf-8"; python watt_llm.py` | **0** | full benchmark table, `[PASS] WATT LLM benchmark complete!` |
| 21 | `python weave_gpgpu_benchmark.py` | **0** | roofline report, `[NOTE]` that it is an analytical model |
| 22 | `python -c "import <module>"` × 11 | mixed | `weave_render` 0, `weave_rt_render` 0, `weave_gpgpu_benchmark` 0, `watt_llm` 0, `weave_fusion_charts` 0; `weave_fusion_render` / `weave_render_pipeline_v2` / `weave_visual_reason` / `weave_render_benchmark` 1 (`No module named 'word2wave'`), `weave_gaming_perf` 1 (`weave_multidomain_crane`), `waveflow` 1 (`neurocognitive`) |
| 23 | `cargo --version` / `rustc --version` / `python --version` | **0** | 1.96.0 / 1.96.0 / 3.13.5 |

Row 15 is a scratch-only probe (six lines of Rust in
`%TEMP%\wg-check\weave-rt\examples\qis2_probe.rs`); it exists to execute the real
`QisProgram::load` against the committed fixtures. Nothing was added to the
repository for it.

## 4. Test results in detail

`cargo test --workspace --exclude qslc --all-targets` → **478 passed, 0 failed,
0 ignored** in 5.1 s (debug):

| Target | Tests | Result |
|---|---:|---|
| `watt-rt` lib | 346 | ok (1.18 s) |
| `watt-rt` `tests/sgemm_test.rs` | 9 | ok |
| `weave-shader` lib | 57 | ok |
| `weave-shader` `tests/qsl_dump.rs` | 2 | ok |
| `weave-rt` lib | 33 | ok |
| `wave-translator` lib | 11 | ok |
| `weave-fw` lib | 8 | ok |
| `weave-demo` lib (`src/e2e_test.rs`) | 6 | ok |
| `weave-wgpu` lib | 6 | ok |
| `qcviz-rs`, `weave-demo` bins, `wshader` bin, `weave-wgpu` example | 0 | ok |

`cargo test --workspace` (row 6) additionally runs the external `qslc` crate and
fails on **one** of its 155 tests, which reads `papers/*/qsl_gate_v3.qs` from the
monorepo. That is `weave-qslc`'s documented F1, not a defect of this slice; the
`--exclude qslc` form is therefore what CI and the README use, and the caveat is
stated there rather than hidden.

Nothing here validates silicon. The tests witness software models: power
arithmetic, FSM rotation, allocator invariants, QIS2 round-trips, PSO LRU,
barrier generation, HLSL parse/reflect/generate, descriptor reuse.

## 5. Workspace, build and the `qslc` edge

The workspace is correct and complete — 8 members, plus the path dependency that
cargo auto-includes when present — but it **cannot resolve from this repository
alone**:

```
watt-rt/Cargo.toml:11        qslc = { path = "../qslc" }
weave-shader/Cargo.toml:6    qslc = { path = "../qslc" }
weave-demo/Cargo.toml        (transitive through watt-rt)
```

`../qslc` is resolved relative to the *crate* manifest, i.e. to
`weave-gpu/qslc`. In the monorepo that directory is the real crate; in the split
the crate lives in the sibling repository `weave-qslc/`, under `qslc/`. With the
crate materialised at `weave-gpu/qslc`, the workspace resolves and builds
cleanly (rows 4, 5, 7); without it, every cargo command dies at manifest load
before compiling a single line (rows 2, 3).

This is a defect of the publication transform, not of the code: the three
manifests that carry the path are provenance-locked, so it is reported here and
in the README instead of being patched. Both remediation shapes are documented
in the README build section (copy `../weave-qslc/qslc` to `./qslc`, or check the
sibling repository out under that name).

`Cargo.lock` is path-independent (packages are keyed by name/version/source, not
by path) and was generated from the resolved workspace: 19 packages — the 9
workspace packages plus `bitflags 2.13.2`, `cfg-if`, `getrandom`, `libc`,
`ppv-lite86`, `proc-macro2`, `quote`, `rand 0.8.8`, `rand_chacha`, `rand_core`,
`syn`, `unicode-ident`, `wasi`, `zerocopy`, `zerocopy-derive`.

## 6. Warning inventory (`cargo check --workspace --all-targets`)

0 errors. 24 distinct warning sites: **20 in library targets**, 4 test-only. No
warnings in `weave-shader`, `weave-wgpu`, `weave-fw`, `wave-translator` or
`qcviz-rs`; the external `qslc` crate contributes 11 of its own (not this repo's
to fix).

| Crate | Warning | Locations |
|---|---|---|
| `weave-rt` (9) | unused return value of `Box::<T>::from_raw` (×3) | `src/ffi.rs:14`, `:84`, `:116` |
| | unused imports `ExecResult`, `LlmOutput` / `VecDeque` / `ExecutionContext` | `src/ffi.rs:1`, `src/llm_scheduler.rs:1`, `:6` |
| | fields `memory_manager`, `noc` never read; unused `batch_size` | `src/llm_scheduler.rs:87`, `:130` |
| | method `sample_texture` never used | `src/qis_exec.rs:1091` |
| `watt-rt` (11) | unnecessary parentheses (×3) | `src/fusion_render.rs:211`, `:212`, `:219` |
| | unused variables `srv_textures`, `samplers` | `src/shader_executor.rs:97`, `:98` |
| | unused `Box::from_raw`; variable does not need `mut` | `src/string_world_ffi.rs:61`, `:83` |
| | comparison useless due to type limits (×4, test module) | `src/p9c_integration_test.rs:355`, `:398`, `:467`, `:489` |
| `weave-demo` (4) | unused imports `ExecutionContext`, `ShaderStage`, `WeaveShaderCompiler` | `src/e2e_test.rs:1`, `:2` |
| | unused constant `FILL_UAV_HLSL`; unused fn `build_simple_qis_program` | `src/e2e_test.rs:4`, `:12` |

`unsafe` blocks: **17**, all at FFI or raw-pointer boundaries —
`weave-rt/src/ffi.rs` (8), `watt-rt/src/string_world_ffi.rs` (6),
`watt-rt/src/parallel_algos.rs` (3, aliasing `&mut [u32]` through raw pointers
to reuse one buffer between passes). `TODO`/`FIXME`/`XXX`/`HACK`/
`todo!()`/`unimplemented!()` markers: **0** — the code writes caveats as prose.
`.unwrap()` count: `watt-rt` 160, `weave-shader` 68, `weave-rt` 37,
`wave-translator` 23, `weave-demo` 15, `weave-wgpu` 8, `weave-fw` 3,
`qcviz-rs` 0.

## 7. Findings

Severity: **S1** blocks a stated goal, **S2** misleading or fragile, **S3**
cosmetic/hygiene. Each finding cites evidence, not opinion.

| ID | Sev | Finding | Evidence |
|---|---|---|---|
| **F1** | **S1** | The workspace cannot resolve inside this repository: three manifests depend on `qslc = { path = "../qslc" }`, which is not present. Every cargo command fails at manifest load. | commands #2, #3 (exit 101, `os error 3` on `weave-gpu\qslc\Cargo.toml`); resolves and builds once the sibling crate is present (#4, #5, #7) |
| **F2** | **S2** | The repository is not green out of the box: `cargo test --workspace` fails, because the external `qslc` crate ships one test that needs the monorepo `papers/` corpus. | command #6 (exit 101, `154 passed; 1 failed`, `qslc\src\mir.rs:2627`) |
| **F3** | **S1** | **QIS2 container version mismatch.** `weave-rt` writes and accepts only version `0x0200` and rejects everything else; the current `qslc` emits `0x0300`. Every QIS2 payload produced by `wshader` today is unloadable by the only QIS2 consumer in this slice. | `weave-rt/src/qis_exec.rs:860` (`QIS2_VERSION = 0x0200`), `:909-913` (`Unsupported version`); `qslc/src/lir.rs:1276` (`0x0300`); command #15 (`LOAD_FAIL … Unsupported version: 0x0300`), `fragment_PSMain.qis2` is already `0x0300` |
| **F4** | **S2** | The HLSL → QIS2 chain only survives a narrow subset. Measured failures: texture sampling (`wtex` arity), keyword-named resources (`tex`), and any struct-typed entry parameter. The crate knows and pins the first two as upstream gaps; the third produces *invalid QSL* (`o.pos = …` with no `let o`). | commands #9, #10, #11; `weave-shader/src/lib.rs:297-376` (`test_qslc_op_coverage_gap_is_pinned`), `:378-418` (`test_keyword_named_registers_are_rejected_by_qslc`) |
| **F5** | **S2** | `weave-demo` reports success for a shader whose QSL→QIS2 step failed: `compile_hlsl` returns `Ok` with an empty `qis_binary` and diagnostics in `qsl_errors`, and `triangle_demo` prints `[OK] … 0 bytes QIS binary` without inspecting them, then rasterises with hand-written `HLT` programs. The banner still advertises `HLSL -> QSL -> QIS -> Rasterize`. | `weave-shader/src/compiler.rs:88-95`; command #12 (`[OK] Vertex shader compiled: 0 bytes QIS binary`, `Compiled VS binary: 0 bytes`, `QIS VS instructions: 1 (pass-through HLT)`) |
| **F6** | **S2** | `wave-translator`'s output is not a QIS2 container: `qis_binary` = `0x7F 'Q' 'I' 'S'` + `u32 1` + the raw QSL text. `WeaveRtError`'s loader requires the `QIS2` magic, so the translator's product cannot be consumed by the runtime it targets. | `wave-translator/src/command_translate.rs:184-190`; `weave-rt/src/qis_exec.rs:859-907` |
| **F7** | **S2** | `weave-wgpu` is an API-shaped model, not a WGPU backend, and the repository name/README imply otherwise. `PipelineCache::get_or_create` mints a new id every call (no dedup); `RenderBundleEncoder::finish` discards its input. | `weave-wgpu/Cargo.toml` (only `bitflags`); `src/pipeline.rs:273-283`; `src/render_bundle.rs:12-20` |
| **F8** | **S2** | The Python graph is half-broken here, and `DEPENDENCIES.md` documents only part of it. 7 of the 12 runnable modules fail to import; `qis_virt_lab` (`truecore`, `qbase`, `circuits`) and the third-party requirements (`numpy`, `torch`, `matplotlib`) appear nowhere in that file. | command #22; `DEPENDENCIES.md` (4 entries); `run_qcviz.py:3-4,16-18`; `waveflow.py:19-24` |
| **F9** | **S2** | Duplicated implementations that are never reconciled: two QSL front ends (`weave-shader`→`qslc` vs `watt-rt::wshader`/`qsl_front`), two graphics pipelines (`weave-wgpu` descriptors vs `watt-rt::wgfx_pipeline`), two ray tracers (`weave_rt_render.py` vs `watt-rt`'s `wrt`/`fusion_render`/`bayesian_render`), and four Python renderer layers with overlapping config/report code. | `watt-rt/src/wshader.rs` (163 KB, `parse_qsl_*`/`exec_*`), `weave-shader/src/compiler.rs:9`; `weave-wgpu/src/pipeline.rs` vs `watt-rt/src/wgfx_pipeline.rs:1-5`; `weave_rt_render.py` (1,226 lines) vs `watt-rt/src/wrt.rs` (23 KB) |
| **F10** | **S3** | "Parallel" is a naming claim only: there is no thread spawn in any crate and no `threading`/`multiprocessing` in any Python module; `parallel_algos.rs` is a sequential radix sort using raw-pointer aliasing. | greps for `thread::spawn`/`rayon`/`crossbeam`/`std::thread` → only `yield_now` in the two fence types; `watt-rt/src/parallel_algos.rs:81-107` |
| **F11** | **S3** | Editing hazard: the eight crate manifests and every source file are provenance-locked, so neither F1 nor F3 can be repaired in this repository. The root `Cargo.toml` is the only legal place for workspace settings. | `PROVENANCE.json` (134 rows, all under crate directories); `verify.py:check_provenance`; `docs/` has **no** provenance rows, which is why this review's documents can be written |
| **F12** | **S3** | Importing `weave_fusion_charts` writes four PNGs into `charts/` (module-level chart generation, no `if __name__` guard) — an import with side effects. | `weave_fusion_charts.py:10-11` (`OUT.mkdir`) + module-level `configs`/plotting; observed `charts/` created by `python -c "import weave_fusion_charts"` |
| **F13** | **S3** | `watt_llm.py` crashes on a GBK console (`UnicodeEncodeError` on `²`, exit 1) and the other demo scripts print mojibake; a UTF-8 console fixes both. | commands #19, #20 |
| **F14** | **S3** | `weave-rt`'s memory-copy API is stubbed out: `copy_gpu_to_gpu`, `copy_gpu_to_cpu`, `copy_cpu_to_gpu` and `flush_l2` take no action and cannot fail. | `weave-rt/src/memory.rs:91-105` (underscore-prefixed unused arguments) |
| **F15** | **S3** | The imported documents were generated stubs with unverified claims: no per-component READMEs exist, the summary line lists a `qcviz` crate that does not exist (it is `qcviz-rs`), `tests` are described as "2 test modules" (there are 10 test targets with 478 tests), and the quickstart never mentioned Cargo or the `qslc` edge. They have been replaced by this review's documents. | original `README.md` lines 17–31, 43–44; original `docs/ARCHITECTURE.md` lines 19–29 |
| **F16** | **S3** | CI could not have passed: `.github/workflows/ci.yml` ran `cargo test --workspace --all-targets` while no workspace manifest existed, and would still fail on F1 without the sibling crate. | original `ci.yml:10`; commands #2, #6 |

Not defects, recorded so they are not re-investigated:

- `qcviz_rs/` looks like a duplicate crate but is the committed **output**
  directory of `qcviz-rs` (`out/*.spec.txt`, `out/viewer.html`).
- `fix_watt.py` patches `cru_watt.v`, which is not part of this slice; it is a
  benign leftover in the root, not a broken tool.
- `weave-shader/tests/qsl_dump.rs` is a *dump* test that prints QSL and asserts
  only `instruction_count > 0`; it is not a regression gate for the chain.
- `docs/ARCHITECTURE.md`, `README.md`, `Makefile`, `ci.yml`,
  `DEPENDENCIES.md`, `CONTRIBUTING.md`, `SECURITY.md`, `LICENSE`, `verify.py`
  and the root manifests are **not** in `PROVENANCE.json`; editing them keeps
  `verify.py` green.
- The `unsafe` blocks in `weave-rt/src/ffi.rs` and
  `watt-rt/src/string_world_ffi.rs` are conventional `Box::from_raw` ownership
  transfers at a C ABI boundary; the three in `parallel_algos.rs` are the only
  ones that create aliasing references, and they are contained in one loop nest.

## 8. Changes made by this review

| File | Change |
|---|---|
| `Cargo.toml` (replaced) | reviewed workspace root: `resolver = "2"`, 8 members, monorepo `[workspace.package]` (`0.3.0`, edition 2021, MIT) and `[workspace.dependencies]` (`anyhow`, `thiserror`, `clap`+derive, `serde`+derive, `serde_json`), monorepo release/dev profiles, and the `qslc` sibling-layout requirement documented inline |
| `Cargo.lock` (new) | 19-package lock generated from the resolved workspace (9 workspace packages + 10 registry packages) |
| `README.md` | rewritten: what the renderer is, status table, crate + Python module tables, pipeline diagram, build with the `qslc` requirement, Python quickstart with measured output, shader toolchain with a real `wshader` transcript, test status, limitations, provenance, license |
| `docs/ARCHITECTURE.md` | rewritten: scope/non-goals, per-crate module map, shader toolchain and QIS2 container layout, buffer/data flow, single-threaded execution model, error-handling contracts, test strategy, invariants, cross-repo edges, known deviations |
| `docs/REVIEW.md` (new) | this document |
| `Makefile` | added `metadata`, `check`, `test` (with the documented `--exclude qslc`), `build`; `verify` unchanged |
| `.github/workflows/ci.yml` | `verify.py` always; cargo metadata/check/test run when `qslc/` is present, with an explicit notice when it is not, so CI neither lies nor fails on F1 |

No provenance-locked file was modified or deleted (`python verify.py` → PASS
before and after). No git commit or push. Scratch builds, the scratch probe, the
`charts/` PNGs and the `__pycache__/` created by the import smoke tests were all
removed or kept outside the repository; `git status --porcelain` at the end of
the review lists only the new/modified files in this table.

## 9. Readiness verdict

**Publishable as a research slice, with the caveats above stated in the
documents themselves.** The repository reads well, its 478 tests pass, its
workspace is correct, and `verify.py` is green with an intact provenance chain.

It is **not** a working end-to-end renderer, and the three claims that most need
qualifying are now qualified in the README:

1. It does not build out of the box — the `qslc` sibling is required (F1), and
   `cargo test --workspace` additionally trips over `qslc`'s own corpus test (F2).
2. The shader toolchain and the runtime disagree about the QIS2 container
   version (F3), and the HLSL subset that reaches QIS2 is narrow (F4).
3. The end-to-end demo reports success for a failed compile and falls back to
   hand-written programs (F5) — the ASCII framebuffer is real, the "HLSL → QIS"
   part of its banner is not, for its own shader.

F3 and F4 must be fixed where the code is maintained (the monorepo / `qslc`),
because the files that would change here are provenance-locked. F5 is fixable in
`weave-demo` (check `qsl_errors`, print the failure) but only in the monorepo.
Everything else is documentation or hygiene, and is done.
