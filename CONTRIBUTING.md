# Contributing

- `python3 test/plugin_check.py` must pass (no network, no key, stubbed Hermes).
- CI runs the same checks on push; releases are tags (`v*`).
- Keep `manifest_version: 1` (Hermes 0.19→0.23 both accept it; 2 is rejected).
- The repo must stay free of shell scripts: Hermes' install-time security scan
  blocks `rm -rf`-style installers, so keep everything in the plugin only.
- Contract to keep: the three sibling plugins (pi, opencode, hermes) serve the
  same measured tables, caps, `/api/state` shape and retry policy — parity
  changes must land in all three or be documented as an intentional divergence.
