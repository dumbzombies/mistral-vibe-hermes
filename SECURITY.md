# Security policy

- Report: GitHub Security Advisory → <https://github.com/dumbzombies/mistral-vibe-hermes/security/advisories/new>
- Scope: `__init__.py` (the in-process loopback server and the provider
  profile) and `plugin.yaml`.
- Model: the server binds `127.0.0.1` on an ephemeral port, never calls home,
  and reads the key only from `MISTRAL_VIBE_KEY` (env, `$HERMES_HOME/.env`, or
  `hermes auth`). `/api/state` returns key fingerprints only; the error log
  never contains the key or message contents. Stdlib only, no third-party deps.
