# Changelog

All notable changes to this repository are documented here.

## [Unreleased]

## [0.7.0] - 2026-12-28

### Added
- `openmythos --version` flag and `open_mythos.__version__` (`0.7.0`, matching the v0.7.0 release).
- `glasseye list-agents --json` for a machine-readable, alphabetically sorted agent list.

### Changed
- `glasseye --version` now reports `0.7.0` instead of `0.6.0`.
- `glasseye train` rejects non-positive `--steps`/`--batch-size` and negative `--gpus`; `glasseye serve` and `glasseye monitor` reject ports outside 1-65535 (exit code 2 with a clear message).
- Pipeline execution (`python -m mythos_glasseye.pipeline_runner` / `scripts/run_pipeline.py`) reports a missing file, unreadable file, invalid YAML, or non-mapping root as a one-line `[ERROR]` (JSON object with `--json`) and exits with code 2 instead of raising a traceback.

### Fixed
- Restored the README References (Twitter/X and Papers), Citation, License, and Verification & Tests sections that were accidentally dropped in the previous README edit.
