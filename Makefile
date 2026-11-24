# Developer entry points for the standalone GPU & render runtime repository.
#
# The five self-contained crates build anywhere. `weave-shader`, `watt-rt` and
# `weave-demo` need a sibling `qslc` checkout (`../qslc`) and are excluded from the
# workspace; see docs/LAYOUT.md §3.2 and docs/REVIEW.md F-1.
#
# Every target below is exercised by .github/workflows/ci.yml.

CARGO ?= cargo
PYTHON ?= python

.DEFAULT_GOAL := help
.PHONY: help verify check test demo ci metadata clean

help: ## Show this help
	@echo "targets:"
	@echo "  make verify    repository self-check (provenance hashes, README links, Python)"
	@echo "  make metadata  resolve the 5-member workspace offline"
	@echo "  make check     cargo check the workspace, all targets, offline"
	@echo "  make test      cargo test the workspace, offline (58 tests)"
	@echo "  make demo      run the weave-wgpu graphics pipeline example"
	@echo "  make ci        verify + metadata + check + test"
	@echo "  make clean     remove cargo build artefacts"

verify: ## Repository self-check
	$(PYTHON) verify.py

metadata: ## Resolve the workspace from the committed lockfile, offline
	$(CARGO) metadata --offline --locked --format-version 1 > /dev/null
	@echo "workspace: 5 members (weave-rt, weave-fw, weave-wgpu, wave-translator, qcviz-rs)"

check: ## Build every member and target without linking
	$(CARGO) check --offline --locked --workspace --all-targets

test: ## Run the workspace test suite
	$(CARGO) test --offline --locked --workspace

demo: ## Run the WGPU-shaped graphics pipeline demo
	$(CARGO) run --offline -q -p weave-wgpu --example graphics_pipeline_demo

ci: verify metadata check test ## Everything CI runs, locally

clean:
	$(CARGO) clean
