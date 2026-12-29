# Changelog

All notable changes to this repository are documented here.

## [Unreleased]

## [0.8.0] - 2026-12-28

### Added
- `glasseye build --force` allows `--output` to overwrite an existing file.

### Fixed
- `glasseye serve` (default `--mode fastapi`) and the shipped `mythos_glasseye/pipelines/deployment.yaml` failed with `Unknown mode: fastapi`. The deployer now treats `fastapi` as the local FastAPI deployment, the same as `local`.
- `glasseye monitor --log-dir DIR` and pipeline steps that pass `log_dir` were ignored, so the monitor always looked for `training.log` in the current directory. `log_dir` is now honored: a directory is searched for `training.log`, otherwise its most recently modified `*.log` file is read. The chosen file is reported as `log_file`.
- The monitor reads logs as UTF-8 (invalid bytes are replaced) instead of the platform default encoding, and pointing it at a directory no longer fails with an `Is a directory` error.
- `pipeline_runner --validate-only` / `--dry-run` printed a traceback for a pipeline file that is not valid UTF-8. It now reports `[INVALID]` with a `Pipeline file is not valid UTF-8` error (JSON with `--json`) and exits with code 1.

### Behavior changes
- `glasseye build --output PATH` was previously accepted but ignored. It now copies the built checkpoint to `PATH` (creating parent directories) and refuses to overwrite an existing file unless `--force` is given, and refuses an `--output` that is a directory.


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
