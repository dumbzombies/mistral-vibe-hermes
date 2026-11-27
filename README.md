# mistral-vibe-hermes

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

That is the whole install. If you would rather have the key written for you, and
the machine is remote or in Docker, the repo also ships a wrapper:

```bash
curl -fsSL https://raw.githubusercontent.com/dumbzombies/mistral-vibe-hermes/master/install.sh | bash
# or, from a clone:
./install.sh --key mstrl_…            # this host
./install.sh --remote user@host       # over ssh
./install.sh --container hermes       # docker; reads its HERMES_HOME
```

The wrapper runs the same `hermes plugins install`, then writes
`MISTRAL_VIBE_KEY` into `$HERMES_HOME/.env` (mode 600) and drops a legacy
`plugins/model-providers/mistral-vibe` copy if one exists, since both locations
load and the provider would register twice.

Then set your key, either way works:

```bash
export MISTRAL_VIBE_KEY=mstrl_…
# or add it to $HERMES_HOME/.env
```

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

| id | context | notes |
|---|---|---|
| `mistral-large-4-0` | 1M | reasoning, vision |
| `mistral-medium-latest` | 256k | reasoning, vision |
| `zai-glm-5-3` | 1M | reasoning |
| `zai-glm-5-3-flash` | 1M | reasoning, vision |
| `deepseek-v4-1-flash-1017` | 1M | reasoning, vision |

The picker shows the same names omp uses, with the wire id kept selectable:
`zai-glm-5-3-flash · GLM 5.3 Flash (Vibe) · 1M ctx, reasoning, vision`.
Short aliases work too: `glm`, `glm-flash`, `deepseek`, `large`, `medium`.

Thinking levels are clamped per model, so `--reasoning high` or `max` never gets a 422.
`minimal`, `low`, `xhigh` and `ultra` map onto what each model accepts.

## What it fixes

Mistral's Vibe endpoint differs from the OpenAI spec in ways that break stock clients.
All of it is handled in `normalize_request` / `normalize_response`, in one file:

- `store`, `service_tier`, `safety_identifier` are rejected with 422 → dropped
- `reasoning_effort` outside a model's set fails the whole turn → clamped per model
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

`hermes usage` reads the `vibe_budget` block of `/v1/billing/budget`. The top-level fields in
that payload describe the API allowance, which is why a naive read reports the wrong month.

## Tests

```bash
python3 test/plugin_check.py
```

24 checks against a local fake upstream: request shaping, SSE, the finish-chunk split, the
picker rows, and the usage hook. No key, no network, no Hermes install.

## License

MIT
