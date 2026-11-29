# Changelog

All notable changes to this project are documented in this file. The format
follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/); versions
follow [Semantics](https://semver.org/) loosely (major.minor).

## [2.1.0] - 2026-11-29

### Added
- Resilience parity with the omp/pi and opencode plugins: starved-turn
  retry (walks the model's effort ladder, invisible when no text was shown),
  truncated tool-call retry + honest 502, transparent 429/5xx retry.
- Structured upstream error log (`mistral-vibe-errors.log`, 256 KiB rollover,
  JSON lines with no key material).
- `/api/state` endpoint (counters, cached budget, key fingerprint, cooldowns),
  the same shape the sibling plugins and `vibe-quota` scripts read.
- 429/401 key cooldowns (10 min), matching the TS plugins.

## [2.0.0] - 2026-11-27

### Added
- `hermes plugins install` support (manifest_version 1), in-process loopback
  server (ephemeral port), measured context/output limits on `/v1/models`,
  named model picker (`model_setup_flow`), `reasoning_effort` via
  `build_api_kwargs_extras`, `hermes usage` reading `vibe_budget`.
