# Changelog

All notable changes to this project are documented in this file. The format
follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/); versions
follow [Semantics](https://semver.org/) loosely (major.minor).

## [2.3.0] - 2026-12-06

### Added
- Key pool parity with the omp/pi plugin: request bearer > `MISTRAL_VIBE_KEY`
  > `~/.mistral-vibe/keys.json` (array, `{keys}`, or `{key}`), deduped,
  round-robined, with per-key cooldowns — one auth-rejected key no longer
  kills the whole provider.
- When the upstream answers JSON to a `stream:true` request, the completion
  is re-emitted as SSE (payload chunk + finish chunk + [DONE]) instead of a
  bogus "stream ended without finish_reason" 502.
- Idle-stream watchdog (`MV_STREAM_IDLE_MS`, default 300 s): a stalled
  upstream read is cancelled and the turn retried or reported instead of
  hanging forever.

### Fixed
- Streams now allow 1 h (configurable via `MV_STREAM_TIMEOUT_S`) instead of
  the shared 120 s timeout that killed long thinking turns at high effort.
- A stream that dies mid-flight before any visible text is retried at the
  same effort, invisibly (matching the TS plugins).

## [2.2.0] - 2026-11-29

### Changed
- Model ids are the friendly ones (`glm-5.3-flash`, `deepseek-v4.1-flash`,
  `mistral-large-4`, `mistral-medium`, `glm-5.3`); requests translate to the
  wire ids in `normalize_request`. Wire ids still work as aliases.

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
