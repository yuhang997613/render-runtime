# Repository tasks for the standalone weave-gpu slice.
#
# `verify` is dependency-free and always works. The cargo targets need the
# sibling `qslc` crate at ./qslc — see docs/REVIEW.md F1 and the README build
# section. Without it, cargo fails at manifest load (exit 101) before compiling.

.PHONY: verify test check metadata build

verify:
	python verify.py

metadata:
	cargo metadata --no-deps --format-version 1

check:
	cargo check --workspace --all-targets

# `--exclude qslc` keeps the external compiler crate's own corpus test
# (papers/ must be readable) out of this repository's gate; see REVIEW F2.
test:
	cargo test --workspace --exclude qslc --all-targets

build:
	cargo build --workspace
