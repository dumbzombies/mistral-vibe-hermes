# mistral-vibe-hermes

[![CI](https://github.com/dumbzombies/mistral-vibe-hermes/actions/workflows/ci.yml/badge.svg?branch=master)](https://github.com/dumbzombies/mistral-vibe-hermes/actions/workflows/ci.yml) [![Docs](https://img.shields.io/badge/docs-dumbzombies.github.io%2Fhermes-blue)](https://dumbzombies.github.io/mistral-vibe-hermes/) [![License: MIT](https://img.shields.io/badge/license-MIT-green)](LICENSE)

Mistral Vibe for [Hermes](https://hermes-agent.nousresearch.com), as a model-provider plugin.

Mistral bills tool use against an API key's $30/month budget. The Vibe client draws on a
separate $300/month allowance and marks its traffic with a Vibe `User-Agent` plus
`metadata.call_source: "vibe_code"`. This plugin puts the plain OpenAI-compatible surface
on that endpoint with those markers.

It runs its own server inside the Hermes process, so there is nothing to deploy, no proxy,
no Worker, no daemon, and no port to open. Stdlib only.

## Install

One command, native to Hermes:

```bash
hermes plugins install dumbzombies/mistral-vibe-hermes
```

Then set your key, either way works:

```bash
export MISTRAL_VIBE_KEY=mstrl_…
# or add it to $HERMES_HOME/.env
```

Remote host and Docker are the same command on the target:

```bash
ssh host 'hermes plugins install dumbzombies/mistral-vibe-hermes'
docker exec hermes hermes plugins install dumbzombies/mistral-vibe-hermes
```

The repo holds only the plugin, so nothing here can touch your home directory
outside `$HERMES_HOME/plugins/mistral-vibe`. Hermes' install-time security scan
of a third-party source will still warn that it is unreviewed; approve it if you
trust the source.

## Use

```bash
hermes -m zai-glm-5-3-flash "reply OK"
hermes usage                                     # Vibe month gauge
hermes model                                     # picker, names match omp's
```

Check the install:

```bash
hermes plugins list | grep mistral-vibe
hermes plugins doctor mistral-vibe
```

Remove it with `hermes plugins remove mistral-vibe`.

## Models

| id | context | output | notes |
|---|---|---|---|
| `mistral-large-4-0` | 1M | 256k | reasoning, vision |
| `mistral-medium-latest` | 256k | 256k | reasoning, vision |
| `zai-glm-5-3` | 1M | 128k | reasoning |
| `zai-glm-5-3-flash` | 1M | 128k | reasoning, vision |
| `deepseek-v4-1-flash-1017` | 1M | 128k | reasoning, vision |

Context comes from the live catalog (`max_context_length`), and the output caps are
the ones the endpoint enforces — `mistral-large-4-0` rejects anything above 262144.
`hermes model` shows the same names omp uses, with the wire id kept selectable:

```
zai-glm-5-3-flash  · GLM 5.3 Flash (Vibe) · 1M ctx, 128k out, reasoning, vision
```

Short aliases work too: `glm`, `glm-flash`, `deepseek`, `large`, `medium`.

Thinking levels are whatever each model actually accepts, measured live; anything
else in Hermes' ladder is mapped onto the nearest accepted level, downward:

| model | wire levels |
|---|---|
| `zai-glm-5-3`, `zai-glm-5-3-flash` | `low`, `high`, `max` |
| `deepseek-v4-1-flash-1017` | `none`, `low`, `high`, `xhigh`, `max` |
| `mistral-large-4-0` | `low`, `medium`, `high` |
| `mistral-medium-latest` | `none`, `high` |

So `--reasoning max` on `mistral-large-4-0` sends `high`, and `--reasoning medium`
on `mistral-medium-latest` sends `none` — never an invented level that 400s the
whole turn. `hermes model` offers only the levels that reach the wire.

## What it fixes

Mistral's Vibe endpoint differs from the OpenAI spec in ways that break stock clients.
All of it is handled in `normalize_request` / `normalize_response`, in one file:

- `store`, `service_tier`, `safety_identifier` are rejected with 422 → dropped
- `reasoning_effort` outside a model's set fails the whole turn → clamped per model
- a profile that overrides neither `build_api_kwargs_extras` nor `reasoning_payload`
  sends **no** reasoning field at all → `reasoning_effort` is emitted top-level
- `role: "developer"` is not in Mistral's enum → sent as `system`
- replayed `reasoning_content` is a 422 → stripped
- `max_completion_tokens` is unknown → aliased to `max_tokens`
- `temperature: 0` needs `top_p: 1` → added
- `content` arrives as typed parts (`thinking`, `text`) → split into `content` and
  `reasoning_content`, stream and non-stream
- one chunk can hold a delta *and* `finish_reason` → split, so tool calls flush

## Configuration

| env | default | meaning |
|---|---|---|
| `MISTRAL_VIBE_KEY` | unset | your `mstrl_…` key (also read from `$HERMES_HOME/.env`) |
| `MISTRAL_VIBE_VERSION` | `3.1.5` | version in the Vibe `User-Agent` |
| `MISTRAL_BASE` | `https://api.mistral.ai` | upstream override |

The plugin also serves `GET /api/state` on its loopback port (counters, cached budget,
key fingerprint, cooldowns) in the same shape as the pi and opencode plugins.

`hermes usage` reads the `vibe_budget` block of `/v1/billing/budget`. The top-level fields in
that payload describe the API allowance, which is why a naive read reports the wrong month.

## Tests

```bash
python3 test/plugin_check.py
```

38 checks against a local fake upstream: request shaping, SSE, the finish-chunk split,
the picker rows and their notes, per-model context/output caps, the effort clamp per
model, the served `/v1/models` limits, and the usage hook. No key, no network, no
Hermes install.

## License

MIT
