"""Mistral Vibe provider for Hermes Agent — self-contained.

Runs its own OpenAI-compatible server *inside the Hermes process* (a loopback
thread, ephemeral port) and forwards to `https://api.mistral.ai` with the Vibe
client user agent and `metadata.call_source`, so usage bills the $300/month Vibe
allowance instead of the $30 API budget.

No daemon, no external proxy, no Worker, no extra services: stdlib only.

Env:
  MISTRAL_VIBE_KEY   Vibe key (`mstrl_…`); also read from $HERMES_HOME/.env
  MISTRAL_BASE       upstream override (tests / a compatible gateway)

The vendor quirks Mistral needs (and OpenAI-compatible clients get wrong) are
normalised here, in one place:
  - `metadata.call_source` on every request (the UA alone no longer routes spend)
  - `reasoning_effort` clamped per model (unlisted levels are a hard 422)
  - `developer` role -> `system` (Mistral's enum has no `developer`)
  - replayed `reasoning_content` stripped (422 extra_forbidden)
  - typed content parts -> text + `reasoning_content`
also implements `fetch_account_usage`, so `hermes usage` shows the Vibe budget.
"""

from __future__ import annotations

import itertools
import json
import os
import queue
import threading
import time
import urllib.error
import urllib.request
from datetime import datetime, timezone
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any

from providers import register_provider
from providers.base import ProviderProfile

DEFAULT_UPSTREAM = "https://api.mistral.ai"
VIBE_VERSION = os.environ.get("MISTRAL_VIBE_VERSION", "3.1.5")
# Friendly ids Hermes shows (its `/model` list renders the id, not the label) and
# the wire ids Mistral accepts. Requests are translated at the upstream boundary;
# wire ids keep working as aliases.
WIRE_MODELS = {
    "glm-5.3-flash": "zai-glm-5-3-flash",
    "glm-5.3": "zai-glm-5-3",
    "deepseek-v4.1-flash": "deepseek-v4-1-flash-1017",
    "mistral-large-4": "mistral-large-4-0",
    "mistral-medium": "mistral-medium-latest",
}
MODELS = (
    "glm-5.3-flash",
    "glm-5.3",
    "deepseek-v4.1-flash",
    "mistral-large-4",
    "mistral-medium",
)


def wire_model(model: Any) -> str:
    """Wire id for any accepted model id (friendly or already wire)."""
    name = str(model or "")
    return WIRE_MODELS.get(name, name)


def friendly_id(wire: str) -> str:
    """Friendly id for a wire id; unaliased models keep their wire id."""
    for friendly, target in WIRE_MODELS.items():
        if target == wire:
            return friendly
    return wire


# Reported by the live catalog (`/v1/models?surface=vibe-code` → `max_context_length`).
CONTEXT_WINDOW = {model: 1048576 for model in MODELS}
CONTEXT_WINDOW["mistral-medium"] = 262144
# Output caps, per model. `mistral-large-4-0` is enforced upstream ("supports at most
# 262144 completion tokens"); the others accept larger requests, so these are the
# published ceilings rather than a probe artefact.
MAX_TOKENS = {
    "glm-5.3": 131072,
    "glm-5.3-flash": 131072,
    "deepseek-v4.1-flash": 128000,
    "mistral-large-4": 262144,
    "mistral-medium": 262144,
}
# Same names omp shows in its /model picker, so one model reads the same in both
# agents. Hermes keeps the wire id selectable and puts this beside it as a note;
# renaming the id would change what reaches the API.
MODEL_LABELS = {
    "glm-5.3": "GLM 5.3 (Vibe)",
    "glm-5.3-flash": "GLM 5.3 Flash (Vibe)",
    "deepseek-v4.1-flash": "DeepSeek V4.1 Flash (Vibe)",
    "mistral-large-4": "Mistral Large 4 (Vibe)",
    "mistral-medium": "Mistral Medium (Vibe)",
}
# Vision comes straight from the live catalog capabilities; `zai-glm-5-3` is the one
# text-only model on the Vibe surface.
VISION = {model: model != "glm-5.3" for model in MODELS}


def _tokens_label(tokens: int) -> str:
    """`131072`, `128000` -> `128k`; `262144` -> `256k`; `1048576` -> `1M`.

    Decimal units are exact for the published figures (128000), binary ones for the
    real windows (1048576), so decimal is tried first and binary after.
    """
    for unit, size in (("M", 1000000), ("k", 1000), ("M", 1048576), ("k", 1024)):
        if tokens >= size and tokens % size == 0:
            return f"{tokens // size}{unit}"
    return str(tokens)


def _ctx_label(tokens: int) -> str:
    return f"{_tokens_label(tokens)} ctx"


def model_specs(model: str) -> str:
    """Capabilities line for a picker note, derived from the tables above."""
    parts = [_ctx_label(CONTEXT_WINDOW.get(model, 1048576))]
    if model in MAX_TOKENS:
        parts.append(f"{_tokens_label(MAX_TOKENS[model])} out")
    if effort_ladder(model):
        parts.append("reasoning")
    if VISION.get(model):
        parts.append("vision")
    return ", ".join(parts)


def model_note(model: str) -> str:
    """The dim text beside a picker row.

    Hermes renders `id · note` and offers no other label slot, so the friendly
    name lives here; the wire id stays untouched.
    """
    return f"{MODEL_LABELS.get(model, MODEL_LABELS.get(wire_model(model), model))} · {model_specs(model)}"

# What each model accepts on the wire. Measured against the live endpoint
# (2026-11-27); any level outside a model's set fails the whole turn with 400/422,
# so every Hermes level is mapped onto the nearest accepted one and never escalates.
#   zai-glm-*            low | high | max
#   deepseek-v4-1-flash  none | low | high | xhigh | max
#   mistral-large-4-0    low | medium | high
#   mistral-medium-latest none | high
GLM_EFFORT = {
    "off": "low", "none": "low", "minimal": "low", "low": "low", "medium": "low",
    "high": "high", "xhigh": "high", "max": "max", "ultra": "max",
}
DEEPSEEK_EFFORT = {
    "off": "none", "none": "none", "minimal": "none", "low": "low", "medium": "low",
    "high": "high", "xhigh": "xhigh", "max": "max", "ultra": "max",
}
LARGE_EFFORT = {
    "off": "low", "none": "low", "minimal": "low", "low": "low", "medium": "medium",
    "high": "high", "xhigh": "high", "max": "high", "ultra": "high",
}
NO_LOW = {
    "off": "none", "none": "none", "minimal": "none", "low": "none", "medium": "none",
    "high": "high", "xhigh": "high", "max": "high", "ultra": "high",
}
EFFORT_RANK = {"none": 0, "minimal": 1, "low": 2, "medium": 3, "high": 4, "xhigh": 5, "max": 6}
REASONING_EFFORTS = {
    "zai-glm-5-3": GLM_EFFORT,
    "zai-glm-5-3-flash": GLM_EFFORT,
    "deepseek-v4-1-flash-1017": DEEPSEEK_EFFORT,
    "mistral-large-4-0": LARGE_EFFORT,
    "mistral-medium-latest": NO_LOW,
    # Friendly ids point at the same tables.
    "glm-5.3": GLM_EFFORT,
    "glm-5.3-flash": GLM_EFFORT,
    "deepseek-v4.1-flash": DEEPSEEK_EFFORT,
    "mistral-large-4": LARGE_EFFORT,
    "mistral-medium": NO_LOW,
}


def effort_ladder(model: str) -> tuple[str, ...]:
    """The wire levels *model* accepts, weakest first.

    Derived from its clamp table so the two can never disagree: every Hermes-internal
    effort maps onto exactly one of these.
    """
    table = REASONING_EFFORTS.get(wire_model(model))
    if not table:
        return ()
    return tuple(sorted(set(table.values()), key=lambda level: EFFORT_RANK.get(level, 0)))
OPENAI_REJECTED = ("store", "service_tier", "safety_identifier")


def _upstream() -> str:
    return (os.environ.get("MISTRAL_BASE") or DEFAULT_UPSTREAM).rstrip("/")


def _vibe_ua() -> str:
    return f"mistral-client-python/Mistral-Vibe/{VIBE_VERSION}"


def _env_file_value(name: str) -> str | None:
    """Read a var from $HERMES_HOME/.env; `hermes usage` runs without env exported."""
    home = os.environ.get("HERMES_HOME") or os.path.expanduser("~/.hermes")
    try:
        with open(os.path.join(home, ".env"), encoding="utf-8") as handle:
            for line in handle:
                if line.startswith(f"{name}="):
                    return line.split("=", 1)[1].strip() or None
    except OSError:
        return None
    return None


def _resolve_key(api_key: str | None) -> str | None:
    key = api_key or os.environ.get("MISTRAL_VIBE_KEY") or _env_file_value("MISTRAL_VIBE_KEY")
    if not key or key == "local":
        return None
    return key


# ── key pool (parity with the omp/pi plugin) ───────────────────────
# The TS plugins rotate over every configured key and cool down only the one a
# 401/403 rejected. Sources, in precedence order: request bearer, env, the
# shared ~/.mistral-vibe/keys.json (same file the omp daemon writes, so one key
# store serves both agents).

_STATE_DIR = os.environ.get("MISTRAL_VIBE_STATE_DIR") or os.path.expanduser("~/.mistral-vibe")
KEYS_FILE = os.environ.get("VIBE_KEYS") or os.path.join(_STATE_DIR, "keys.json")
_RR_COUNTER = itertools.count()


def _keys_file_values() -> list[str]:
    try:
        with open(KEYS_FILE, encoding="utf-8") as handle:
            raw = json.load(handle)
    except OSError:
        return []
    except (json.JSONDecodeError, UnicodeDecodeError):
        return []
    candidates: Any = raw if isinstance(raw, list) else (
        raw.get("keys") if isinstance(raw, dict) else None)
    if isinstance(candidates, list):
        return [str(k) for k in candidates if isinstance(k, str) and k]
    if isinstance(raw, dict) and isinstance(raw.get("key"), str) and raw["key"]:
        return [raw["key"]]
    return []


def _configured_keys(request_token: str | None = None) -> list[str]:
    seen: set[str] = set()
    out: list[str] = []
    for key in (
        request_token,
        os.environ.get("MISTRAL_VIBE_KEY"),
        _env_file_value("MISTRAL_VIBE_KEY"),
        *_keys_file_values(),
    ):
        if isinstance(key, str) and key and key != "local" and key not in seen:
            seen.add(key)
            out.append(key)
    return out


def _pick_key(request_token: str | None = None) -> str | None:
    """Round-robin over keys not in cooldown; None when nothing is usable."""
    now = time.time()
    with _STATE_LOCK:
        pool = [k for k in _configured_keys(request_token) if _STATE["cooldown"].get(k, 0) < now]
    if not pool:
        return None
    return pool[next(_RR_COUNTER) % len(pool)]


# ── request normalisation ────────────────────────────────────────────


def _weakest(table: dict[str, str]) -> str:
    return sorted(set(table.values()), key=lambda v: EFFORT_RANK.get(v, 0))[0]


# ── resilience (parity with the omp/pi and opencode plugins) ─────────

MAX_EFFORT_STEPS = 5

# Upstream rejections worth retrying: rate limits and brief 5xx. Auth failures
# (401/403) park just that key and the pool walk tries the next one, like the
# TS plugins — a rejected key is not retried.
RETRY_STATUS = frozenset({429, 500, 502, 503, 504})
MAX_ATTEMPTS = 3
COOLDOWN_S = 600  # a 401/403 parks the key for ten minutes, like the TS plugins
# Thinking models stream for many minutes; the shared 120 s timeout killed
# long turns. Streams get an hour, matching the TS plugins' 60*60*1000.
NONSTREAM_TIMEOUT_S = 120
STREAM_TIMEOUT_S = int(os.environ.get("MV_STREAM_TIMEOUT_S", "3600"))
# No bytes arriving for this long means the upstream stalled, not that the
# model is thinking (its reasoning deltas stream); the read is cancelled and
# the turn retried or reported. Same default as the TS plugins (MV_STREAM_IDLE_MS).
STREAM_IDLE_S = float(os.environ.get("MV_STREAM_IDLE_MS", "300000")) / 1000

_MODULE_DIR = os.path.dirname(os.path.abspath(__file__))
ERROR_LOG = os.path.join(_MODULE_DIR, "mistral-vibe-errors.log")
ERROR_LOG_MAX = 256 * 1024

# Shared per-process counters and caches, guarded by one lock (the handler runs
# on ThreadingHTTPServer worker threads).
_STATE_LOCK = threading.Lock()
_STATE = {
    "started_at": time.time(),
    "total": 0,
    "errors": 0,
    "tokens_in": 0,
    "tokens_out": 0,
    "tokens_cached": 0,
    "reasoning_out": 0,
    "reasoning_retries": 0,
    "cooldown": {},  # key -> unix seconds until which it is parked
    "budget": None,  # (data, unix-seconds fetched)
}


def _log_upstream_error(status: int, model: str, effort: Any, detail: str) -> None:
    """One JSON line per upstream rejection, rolled over at 256 KiB.

    Mirrors the omp/pi error-log format so the same tooling reads both. Never
    logs the API key or the request messages — diagnostics only.
    """
    try:
        size = os.path.getsize(ERROR_LOG) if os.path.exists(ERROR_LOG) else 0
        if size > ERROR_LOG_MAX:
            os.replace(ERROR_LOG, f"{ERROR_LOG}.1")
        entry = {
            "ts": int(time.time()),
            "status": status,
            "model": model,
            "effort": effort if isinstance(effort, str) else None,
            "detail": str(detail)[:2000],
        }
        with open(ERROR_LOG, "a", encoding="utf-8") as handle:
            handle.write(json.dumps(entry) + "\n")
    except OSError:
        pass  # diagnostics must never break a request


def _fingerprint(key: str) -> str:
    """Same truncation-hash as the TS plugins, so one fingerprint means one key.

    Bit-exact port: accumulate `(h * 31 + code)` in 32-bit wrap, render unsigned
    as eight hex digits behind the six-character key prefix.
    """
    h = 0
    for ch in key:
        h = (h * 31 + ord(ch)) & 0xFFFFFFFF
    return f"{key[:6]}…{h:08x}"


class _StreamIdle(Exception):
    """Raised when the upstream sends no bytes for STREAM_IDLE_S: a stalled
    stream is a dead connection, not a slowly-thinking model (reasoning
    deltas stream; silence does not)."""


def _idle_lines(response: Any) -> Any:
    """Yield the upstream stream's lines, with the TS plugins' idle watchdog.

    A worker thread owns the blocking reads; the generator side enforces
    STREAM_IDLE_S and cancels the read (closes the response) on timeout, so a
    hung upstream can neither pin the turn nor keep billing.
    """
    items: queue.Queue = queue.Queue()
    done = object()

    def _pump() -> None:
        try:
            for raw in response:
                items.put(raw)
        except Exception as exc:  # noqa: BLE001 - re-raised on the reader side
            items.put(exc)
        finally:
            items.put(done)

    threading.Thread(target=_pump, daemon=True).start()
    while True:
        try:
            item = items.get(timeout=STREAM_IDLE_S)
        except queue.Empty:
            try:
                response.close()
            except Exception:  # noqa: BLE001 - already dead
                pass
            raise _StreamIdle(f"upstream stream idle for {int(STREAM_IDLE_S)}s")
        if item is done:
            return
        if isinstance(item, BaseException):
            raise item
        yield item


def _is_complete_json(args: str) -> bool:
    """Cheap bracket/brace depth walk that respects string escapes.

    `JSON.parse` per delta would be O(n²) on streamed fragments; a depth walk
    decides the only failure mode that matters — a value cut off mid-string or
    mid-object (depth positive, or a string still open).
    """
    s = args.strip()
    if not s or s[0] not in "{[":
        return True  # not an object: nothing to balance
    depth = 0
    in_string = False
    escaped = False
    for ch in s:
        if in_string:
            if escaped:
                escaped = False
            elif ch == "\\":
                escaped = True
            elif ch == '"':
                in_string = False
            continue
        if ch == '"':
            in_string = True
        elif ch in "{[":
            depth += 1
        elif ch in "}]":
            depth -= 1
    return depth == 0 and not in_string


def _next_lower_effort(model: str, current: Any) -> str | None:
    """The next weaker wire level after *current*, or None at the bottom.

    `effort_ladder` is weakest-first, so walking down means index-1; an
    unrecognised level starts from the strongest, exactly like the TS plugins.
    """
    ladder = effort_ladder(str(model or ""))
    if not ladder:
        return None
    try:
        idx = ladder.index(str(current))
    except ValueError:
        return ladder[-1] if len(ladder) > 1 else None
    return ladder[idx - 1] if idx > 0 else None


def _load_budget(key: str) -> dict[str, Any] | None:
    """Cached (60 s) `/v1/billing/budget` body for `/api/state`."""
    with _STATE_LOCK:
        cached = _STATE["budget"]
    if cached and time.time() - cached[1] < 60:
        return cached[0]
    request = urllib.request.Request(
        f"{_upstream()}/v1/billing/budget",
        headers={"Authorization": f"Bearer {key}", "User-Agent": _vibe_ua()},
    )
    try:
        with urllib.request.urlopen(request, timeout=10) as response:
            data = json.loads(response.read().decode())
    except Exception:  # noqa: BLE001 - budget is best-effort, never fatal
        return cached[0] if cached else None
    with _STATE_LOCK:
        _STATE["budget"] = (data, time.time())
    return data


def _record_usage(usage: Any) -> None:
    if not isinstance(usage, dict):
        return
    with _STATE_LOCK:
        if isinstance(usage.get("prompt_tokens"), (int, float)):
            _STATE["tokens_in"] += int(usage["prompt_tokens"])
        if isinstance(usage.get("completion_tokens"), (int, float)):
            _STATE["tokens_out"] += int(usage["completion_tokens"])
        details = usage.get("prompt_tokens_details")
        if isinstance(details, dict) and isinstance(details.get("cached_tokens"), (int, float)):
            _STATE["tokens_cached"] += int(details["cached_tokens"])
        rdetails = usage.get("completion_tokens_details")
        if isinstance(rdetails, dict) and isinstance(rdetails.get("reasoning_tokens"), (int, float)):
            _STATE["reasoning_out"] += int(rdetails["reasoning_tokens"])


def _map_effort(effort: Any, model: Any) -> str | None:
    if effort is None or effort == "":
        return None
    table = REASONING_EFFORTS.get(wire_model(model))
    if not table:
        return str(effort)
    return table.get(str(effort), _weakest(table))


def _text_parts(content: Any) -> str:
    if isinstance(content, str):
        return content
    if not isinstance(content, list):
        return ""
    out = []
    for part in content:
        if isinstance(part, dict) and part.get("type") == "text" and isinstance(part.get("text"), str):
            out.append(part["text"])
    return "".join(out)


def _reasoning_text(content: Any) -> str:
    if not isinstance(content, list):
        return ""
    out = []
    for part in content:
        if not isinstance(part, dict) or part.get("type") != "thinking":
            continue
        for inner in part.get("thinking") or ():
            if isinstance(inner, dict) and inner.get("type") == "text" and isinstance(inner.get("text"), str):
                out.append(inner["text"])
    return "".join(out)


def normalize_request(body: dict[str, Any]) -> dict[str, Any]:
    out = dict(body)
    for field in OPENAI_REJECTED:
        out.pop(field, None)

    # Spend attribution: a non-empty call_source is what routes the request to
    # the Vibe allowance now (the value itself is not inspected).
    meta = out.get("metadata") if isinstance(out.get("metadata"), dict) else {}
    out["metadata"] = {**meta, "call_source": "vibe_code"}

    if "max_completion_tokens" in out:
        out.setdefault("max_tokens", out["max_completion_tokens"])
        out.pop("max_completion_tokens", None)

    # Mistral rejects greedy sampling unless top_p is exactly 1.
    if out.get("temperature") == 0 and out.get("top_p") != 1:
        out["top_p"] = 1

    if "reasoning_effort" in out:
        mapped = _map_effort(out["reasoning_effort"], out.get("model"))
        if mapped is None:
            out.pop("reasoning_effort", None)
        else:
            out["reasoning_effort"] = mapped
    # The picker shows friendly ids; Mistral only knows the wire ids.
    if isinstance(out.get("model"), str):
        out["model"] = wire_model(out["model"])

    messages = out.get("messages")
    if isinstance(messages, list):
        cleaned = []
        for message in messages:
            if not isinstance(message, dict):
                cleaned.append(message)
                continue
            msg = dict(message)
            # Reasoning is output-only upstream; echoing it back is a 422.
            msg.pop("reasoning_content", None)
            msg.pop("reasoning", None)
            if msg.get("role") == "developer":
                msg["role"] = "system"
            cleaned.append(msg)
        out["messages"] = cleaned
    return out


def _normalize_message(message: dict[str, Any]) -> None:
    content = message.get("content")
    if isinstance(content, list):
        reasoning = _reasoning_text(content)
        message["content"] = _text_parts(content)
        if reasoning:
            message["reasoning_content"] = reasoning


def normalize_response(payload: Any) -> Any:
    if not isinstance(payload, dict):
        return payload
    for choice in payload.get("choices") or ():
        if not isinstance(choice, dict):
            continue
        if isinstance(choice.get("message"), dict):
            _normalize_message(choice["message"])
        if isinstance(choice.get("delta"), dict):
            _normalize_message(choice["delta"])
    return payload


def split_finish_chunk(payload: dict[str, Any]) -> list[dict[str, Any]]:
    """Mistral coalesces a content/tool delta with finish_reason into one chunk.

    OpenAI clients flush tool-call state only on a dedicated finish chunk, so a
    coalesced one loses the call.
    """
    choices = payload.get("choices")
    if not isinstance(choices, list) or not choices:
        return [payload]
    choice = choices[0]
    if not isinstance(choice, dict) or not choice.get("finish_reason"):
        return [payload]
    delta = choice.get("delta") or {}
    has_payload = bool(delta.get("tool_calls")) or bool(delta.get("content"))
    if not has_payload:
        return [payload]
    rest = {k: v for k, v in payload.items() if k != "usage"}
    return [
        {**rest, "choices": [{**choice, "delta": delta, "finish_reason": None}]},
        {**rest, "choices": [{**choice, "delta": {}, "finish_reason": choice["finish_reason"]}],
         "usage": payload.get("usage")},
    ]


# ── in-process server ────────────────────────────────────────────────


class _Handler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"
    server_version = "mistral-vibe-hermes"

    def log_message(self, *_args: Any, **_kwargs: Any) -> None:  # silence per-request stderr
        return

    # -- helpers --

    def _write_line(self, chunk: Any) -> None:
        # json.dumps defaults to ensure_ascii=True: SSE payloads stay ASCII, so
        # a chunk-splitting transport cannot mangle a multi-byte character
        # across network reads (the TS plugins do the same explicitly).
        self.wfile.write(f"data: {json.dumps(chunk)}\n\n".encode())
        self.wfile.flush()

    def _json(self, status: int, payload: Any) -> None:
        body = json.dumps(payload).encode()
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def _bearer(self) -> str | None:
        """The key the client presented, if any. The pool adds the rest."""
        auth = self.headers.get("Authorization") or ""
        token = auth[7:].strip() if auth.lower().startswith("bearer ") else ""
        if token and token not in {"local", "missing"}:
            return token
        return None

    def _read_body(self) -> dict[str, Any]:
        length = int(self.headers.get("Content-Length") or 0)
        raw = self.rfile.read(length) if length else b"{}"
        try:
            parsed = json.loads(raw or b"{}")
        except json.JSONDecodeError:
            return {}
        return parsed if isinstance(parsed, dict) else {}

    # -- routes --

    def do_GET(self) -> None:  # noqa: N802 - stdlib naming
        if self.path.rstrip("/") in ("/healthz", "/health"):
            self._json(200, {"ok": True, "service": "mistral-vibe-hermes", "mode": "in-process", "port": _Server.port(), "models": len(MODELS)})
            return
        if self.path.rstrip("/").endswith("/api/state"):
            _ServerState.serve(self)
            return
        if self.path.rstrip("/").endswith("/models"):
            self._json(200, {
                "object": "list",
                "data": [
                    {
                        "id": model,
                        "object": "model",
                        "owned_by": "mistralai",
                        # Same figures the picker notes show, so an OpenAI client that
                        # reads `/v1/models` budgets against the real limits.
                        "max_context_length": CONTEXT_WINDOW[model],
                        "context_length": CONTEXT_WINDOW[model],
                        "max_output_tokens": MAX_TOKENS[model],
                        "capabilities": {
                            "completion_chat": True,
                            "function_calling": True,
                            "reasoning": bool(effort_ladder(model)),
                            "vision": VISION[model],
                        },
                    }
                    for model in MODELS
                ],
            })
            return
        self._json(404, {"error": {"message": f"no route {self.path}"}})

    def do_POST(self) -> None:  # noqa: N802 - stdlib naming
        if not self.path.rstrip("/").endswith("/chat/completions"):
            self._json(404, {"error": {"message": f"no route {self.path}"}})
            return
        body = normalize_request(self._read_body())
        token = self._bearer()
        if not _configured_keys(token):
            self._json(401, {"error": {"message": "no Mistral Vibe key: set MISTRAL_VIBE_KEY, run `hermes auth add mistral-vibe`, or write ~/.mistral-vibe/keys.json"}})
            return
        with _STATE_LOCK:
            _STATE["total"] += 1
        if not _pick_key(token):
            self._json(429, {"error": {"message": "every configured Vibe key is cooling down after an auth rejection; retry later"}})
            return
        try:
            # _serve owns the key walk: on a 401/403 it parks that key and
            # retries the next pool entry before any error reaches the client.
            self._serve(body, token)
        except (BrokenPipeError, ConnectionResetError):
            with _STATE_LOCK:
                _STATE["errors"] += 1
            # Client went away; nothing to tell.
        except Exception as exc:  # noqa: BLE001 - never take down the server thread
            with _STATE_LOCK:
                _STATE["errors"] += 1
            try:
                self._json(500, {"error": {"message": f"internal error: {exc}"}})
            except Exception:  # noqa: BLE001 - headers may already be out
                pass

    def _upstream_call(self, body: dict[str, Any], key: str) -> tuple[str, Any]:
        """One upstream request: `("response", handle)`, `("http", HTTPError)`,
        or `("network", exc)` — same classification the TS plugins use."""
        headers = {
            "Authorization": f"Bearer {key}",
            "Content-Type": "application/json",
            "Accept": "text/event-stream" if body.get("stream") else "application/json",
            "User-Agent": _vibe_ua(),
        }
        request = urllib.request.Request(
            f"{_upstream()}/v1/chat/completions",
            data=json.dumps(body).encode(),
            headers=headers,
            method="POST",
        )
        try:
            # Streams get an hour (same as the TS plugins): thinking models
            # stream reasoning for minutes before the first answer character,
            # and a 120 s cap killed exactly those turns.
            timeout = STREAM_TIMEOUT_S if body.get("stream") else NONSTREAM_TIMEOUT_S
            return "response", urllib.request.urlopen(request, timeout=timeout)
        except urllib.error.HTTPError as exc:
            return "http", exc
        except Exception as exc:  # noqa: BLE001 - network failure surfaces as a 502
            return "network", exc

    def _serve(self, body: dict[str, Any], token: str | None) -> None:
        """Key walk (auth rejection rotates the pool), then the retry walk,
        then branch on `stream` — the same behavior as the TS plugins'
        `upstreamChat` + handler."""
        model = str(body.get("model") or "")
        key: str | None = None
        tried: set[str] = set()
        kind: str = ""
        exc: Any = None
        while True:
            key = _pick_key(token)
            if not key or key in tried:
                if kind != "http":
                    self._json(429, {"error": {"message": "every configured Vibe key is cooling down after an auth rejection; retry later"}})
                else:
                    detail = exc.read().decode("utf-8", "replace")
                    with _STATE_LOCK:
                        _STATE["errors"] += 1
                    self._json(exc.code, {"error": {"message": detail or exc.reason, "type": "upstream_error"}})
                return
            tried.add(key)
            kind, exc = self._upstream_call(body, key)
            # Bounded retry on rate limits and brief 5xx: cheap and fast (like
            # the TS plugins' MAX_ATTEMPTS). A transport failure is not an
            # effort problem; the first honest error wins.
            for _ in range(MAX_ATTEMPTS - 1):
                if kind == "response":
                    break
                status = getattr(exc, "code", None)
                if status not in RETRY_STATUS:
                    break
                _log_upstream_error(status, model, body.get("reasoning_effort"), f"retryable upstream {status}")
                kind, exc = self._upstream_call(body, key)
            if kind != "http" or exc.code not in (401, 403):
                break
            # Park just this key for ten minutes (same as the TS plugins) and
            # walk to the next pool entry; one dead key no longer kills the
            # whole provider.
            with _STATE_LOCK:
                _STATE["cooldown"][key] = time.time() + COOLDOWN_S
            detail = exc.read().decode("utf-8", "replace")
            _log_upstream_error(exc.code, model, body.get("reasoning_effort"), detail or exc.reason)
        if kind == "http":
            detail = exc.read().decode("utf-8", "replace")
            with _STATE_LOCK:
                _STATE["errors"] += 1
            _log_upstream_error(exc.code, model, body.get("reasoning_effort"), detail or exc.reason)
            self._json(exc.code, {"error": {"message": detail or exc.reason, "type": "upstream_error"}})
            return
        if kind == "network":
            with _STATE_LOCK:
                _STATE["errors"] += 1
            self._json(502, {"error": {"message": f"upstream unreachable: {exc}"}})
            return
        response = exc

        # An upstream that ignores `stream` answers a complete JSON completion.
        # The SSE reader finds no data: lines and reports a bogus "no
        # finish_reason" — detect the content type and re-emit as SSE, like the
        # TS plugins.
        content_type = ""
        try:
            content_type = str(response.headers.get("Content-Type") or "")
        except AttributeError:
            pass
        if body.get("stream") and "event-stream" not in content_type:
            self._serve_json_as_stream(response)
            return

        if not body.get("stream"):
            self._serve_non_stream(response, body, key)
            return
        self._serve_stream(response, body, key)

    def _serve_json_as_stream(self, response: Any) -> None:
        """Upstream ignored `stream` and answered JSON: re-emit it as SSE
        (one payload chunk + a dedicated finish chunk + [DONE], same shape
        the TS plugins synthesize)."""
        with response:
            raw = response.read()
        try:
            payload = json.loads(raw)
        except json.JSONDecodeError:
            with _STATE_LOCK:
                _STATE["errors"] += 1
            self._json(502, {"error": {"message": "upstream returned a non-JSON body",
                                       "upstream_body": raw[:512].decode("utf-8", "replace")}})
            return
        data = normalize_response(payload)
        if not isinstance(data, dict):
            with _STATE_LOCK:
                _STATE["errors"] += 1
            self._json(502, {"error": {"message": "upstream returned a non-object body"}})
            return
        if isinstance(data.get("usage"), dict):
            _record_usage(data["usage"])
        usage = data.get("usage")
        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream; charset=utf-8")
        self.send_header("Cache-Control", "no-cache, no-transform")
        self.send_header("Connection", "keep-alive")
        self.end_headers()
        base = {k: v for k, v in data.items() if k not in {"choices", "usage"}}
        base["object"] = "chat.completion.chunk"
        for index, choice in enumerate(data.get("choices") or []):
            if not isinstance(choice, dict):
                continue
            message = choice.get("message") if isinstance(choice.get("message"), dict) else {}
            delta: dict[str, Any] = {"role": "assistant", "content": message.get("content") or ""}
            if message.get("reasoning_content"):
                delta["reasoning_content"] = message["reasoning_content"]
            if message.get("tool_calls"):
                delta["tool_calls"] = message["tool_calls"]
            self._write_line({
                **base,
                "choices": [{"index": choice.get("index", index), "delta": delta, "finish_reason": None}],
            })
            self._write_line({
                **base,
                **({"usage": usage} if usage else {}),
                "choices": [{"index": choice.get("index", index), "delta": {},
                             "finish_reason": choice.get("finish_reason") or "stop"}],
            })
        self.wfile.write(b"data: [DONE]\n\n")
        self.wfile.flush()
        self.close_connection = True

    def _serve_non_stream(self, response: Any, body: dict[str, Any], key: str) -> None:
        model = str(body.get("model") or "")
        with response:
            raw = response.read()
        try:
            payload = json.loads(raw)
        except json.JSONDecodeError:
            with _STATE_LOCK:
                _STATE["errors"] += 1
            self._json(502, {"error": {"message": "upstream sent a non-JSON body"}})
            return
        data = normalize_response(payload)
        if isinstance(data, dict):
            _record_usage(data.get("usage"))
        # Visible answer length: reasoning parts are not visible text, so a
        # thinking-only body counts as empty (the starved-turn case).
        def _content_len(d: Any) -> int:
            choice = (d.get("choices") or [None])[0] if isinstance(d, dict) and d.get("choices") else None
            message = choice.get("message") if isinstance(choice, dict) else None
            content = message.get("content") if isinstance(message, dict) else None
            if isinstance(content, str):
                return len(content)
            if isinstance(content, list):
                return sum(len(p.get("text") or "") for p in content if isinstance(p, dict) and p.get("type") == "text")
            return 0

        def _truncated_call(d: Any) -> dict[str, Any] | None:
            choice = (d.get("choices") or [None])[0] if isinstance(d, dict) and d.get("choices") else None
            message = choice.get("message") if isinstance(choice, dict) else None
            calls = message.get("tool_calls") if isinstance(message, dict) else None
            if not isinstance(calls, list):
                return None
            for index, tc in enumerate(calls):
                if not isinstance(tc, dict):
                    continue
                fn = tc.get("function") if isinstance(tc.get("function"), dict) else {}
                args = fn.get("arguments")
                if isinstance(args, str) and args.strip() and not _is_complete_json(args):
                    return {"index": index, "args": args}
            return None

        def _starved(d: Any) -> bool:
            choice = (d.get("choices") or [None])[0] if isinstance(d, dict) and d.get("choices") else None
            return bool(
                isinstance(choice, dict)
                and choice.get("finish_reason") == "length"
                and _content_len(d) == 0
            )

        # Nothing shown yet, so a retry is invisible to the client regardless
        # of which rung it lands on.
        outcome = data
        effort = body.get("reasoning_effort")
        for _ in range(MAX_EFFORT_STEPS):
            if not isinstance(outcome, dict) or not _starved(outcome):
                break
            lowered = _next_lower_effort(model, effort)
            if lowered is None:
                break
            effort = lowered
            with _STATE_LOCK:
                _STATE["reasoning_retries"] += 1
                _STATE["total"] += 1
            kind, exc = self._upstream_call({**body, "reasoning_effort": lowered}, key)
            if kind != "response":
                break
            with exc:
                try:
                    outcome = normalize_response(json.loads(exc.read().decode("utf-8", "replace")))
                except (json.JSONDecodeError, OSError, UnicodeDecodeError):
                    break
            if isinstance(outcome, dict):
                _record_usage(outcome.get("usage"))

        if not isinstance(outcome, dict):
            with _STATE_LOCK:
                _STATE["errors"] += 1
            self._json(502, {"error": {"message": "upstream sent a non-object body"}})
            return
        if _starved(outcome):
            with _STATE_LOCK:
                _STATE["errors"] += 1
            self._json(502, {"error": {"message": "the model exhausted max_tokens on reasoning before writing any answer; lower the thinking level"}})
            return
        broken = _truncated_call(outcome)
        if broken is not None:
            with _STATE_LOCK:
                _STATE["errors"] += 1
            _log_upstream_error(200, model, None, f"truncated tool call after {len(broken['args'])} chars of arguments")
            self._json(502, {"error": {"message": f"tool call {broken['index']} was cut off by max_tokens after {len(broken['args'])} characters of arguments; ask for a smaller edit or raise max_tokens", "code": "truncated_tool_call"}})
            return
        self._json(200, outcome)

    def _serve_stream(self, response: Any, body: dict[str, Any], key: str) -> None:
        """Stream with the omp/pi recovery: hold back only the finish chunk, so
        a starved turn or a truncated tool call can be retried invisibly.

        Reasoning deltas stream through immediately (a thinking model emits them
        for minutes; withholding them looks like a hang). Held back: the
        terminal finish chunk and tool-call deltas — nothing the client acts on.
        A retry is invisible as long as no visible text was written.
        """
        model = str(body.get("model") or "")
        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream")
        self.send_header("Cache-Control", "no-cache")
        self.send_header("Connection", "close")
        self.send_header("X-Accel-Buffering", "no")
        self.end_headers()

        def _pass(h: Any) -> dict[str, Any]:
            """One upstream pass. Returns what the retry loop needs:
            failure?, starved?, broken call?, withheld chunks, written-text len."""
            written = 0          # visible chars already pushed to the client
            held: list[dict[str, Any]] = []
            cut_off = False      # terminal finish_reason was "length"
            saw_finish = False
            tool_args: dict[int, str] = {}
            try:
                with h:
                    for raw in _idle_lines(h):
                        line = raw.decode("utf-8", "replace").strip()
                        if not line.startswith("data:"):
                            continue
                        data = line[5:].strip()
                        if data == "[DONE]":
                            break
                        try:
                            payload = json.loads(data)
                        except json.JSONDecodeError:
                            continue
                        for chunk in split_finish_chunk(normalize_response(payload)):
                            if not isinstance(chunk, dict):
                                continue
                            choice = (chunk.get("choices") or [None])[0]
                            if not isinstance(choice, dict):
                                continue
                            delta = choice.get("delta") if isinstance(choice.get("delta"), dict) else {}
                            finish = choice.get("finish_reason")
                            if finish:
                                saw_finish = True
                                if finish == "length":
                                    cut_off = True
                            text = delta.get("content")
                            if isinstance(text, str):
                                written += len(text)
                            elif isinstance(text, list):
                                # Typed parts: only text parts are visible; a
                                # thinking-only body stays at 0 (the starved case).
                                written += sum(
                                    len(p.get("text") or "")
                                    for p in text
                                    if isinstance(p, dict) and p.get("type") == "text"
                                )
                            if isinstance(delta.get("tool_calls"), list):
                                for tc in delta["tool_calls"]:
                                    if isinstance(tc, dict):
                                        index = tc["index"] if isinstance(tc.get("index"), int) else 0
                                        fn = tc.get("function") if isinstance(tc.get("function"), dict) else {}
                                        frag = fn.get("arguments")
                                        if isinstance(frag, str):
                                            tool_args[index] = tool_args.get(index, "") + frag
                            if finish or delta.get("tool_calls"):
                                held.append(chunk)     # withheld until keepable
                            else:
                                self.wfile.write(f"data: {json.dumps(chunk)}\n\n".encode("utf-8"))
            except Exception as exc:  # noqa: BLE001 - transport fault mid-stream
                # A fault with visible text already out cannot be retried
                # (duplicating it) but also cannot be un-seen; report it.
                return {"failure": str(exc), "written": written, "held": held,
                        "cut_off": False, "saw_finish": saw_finish, "tool_args": tool_args}
            broken = next((a for a in tool_args.values() if a.strip() and not _is_complete_json(a)), None)
            starved = cut_off and written == 0
            retryable = written == 0 and bool(starved or broken is not None or not saw_finish)
            return {"failure": None, "written": written, "held": held,
                    "cut_off": cut_off, "saw_finish": saw_finish,
                    "tool_args": tool_args, "broken": broken,
                    "starved": starved, "retryable": retryable}

        try:
            effort = body.get("reasoning_effort")
            outcome: dict[str, Any] | None = None
            handle: Any = response
            for _ in range(MAX_EFFORT_STEPS + 1):
                result = _pass(handle)
                if result.get("failure"):
                    # A mid-stream transport fault with no visible text shown
                    # is retried at the SAME effort (it is not an effort
                    # problem; the TS plugins do exactly this), invisibly.
                    if result.get("written", 1) == 0:
                        with _STATE_LOCK:
                            _STATE["total"] += 1
                        kind2, exc2 = self._upstream_call(body, key)
                        if kind2 != "response":
                            outcome = result
                            break
                        handle = exc2
                        continue
                    outcome = result
                    break
                if result.get("retryable"):
                    lowered = _next_lower_effort(model, effort)
                    if lowered is None or lowered == effort:
                        outcome = result
                        break
                    effort = lowered
                    with _STATE_LOCK:
                        _STATE["reasoning_retries"] += 1
                        _STATE["total"] += 1
                    kind2, exc2 = self._upstream_call({**body, "reasoning_effort": lowered}, key)
                    if kind2 != "response":
                        outcome = result
                        break
                    handle = exc2
                    continue
                outcome = result
                break
            outcome = outcome or result

            failure = outcome.get("failure")
            if not failure:
                if outcome.get("starved"):
                    failure = ("the model exhausted max_tokens on reasoning before writing any answer; "
                               "lower the thinking level")
                elif outcome.get("broken") is not None:
                    # Every rung truncated the call: held chunks were never
                    # flushed, so report instead of a bare [DONE].
                    failure = (f"tool call was cut off by max_tokens after "
                               f"{len(outcome['broken'])} characters of arguments; "
                               "ask for a smaller edit or raise max_tokens")
                elif not outcome.get("saw_finish"):
                    failure = "upstream ended the stream without a finish_reason; the reply is incomplete"

            if failure:
                with _STATE_LOCK:
                    _STATE["errors"] += 1
                # The chat-completions SDK ignores SSE events without `choices`,
                # so an in-band error envelope is dropped silently. An unknown
                # finish_reason is the one signal it fails loudly on.
                try:
                    self.wfile.write(f"data: {json.dumps({'id': f'mv-incomplete-{int(time.time())}', 'object': 'chat.completion.chunk', 'created': int(time.time()), 'model': model, 'choices': [{'index': 0, 'delta': {}, 'finish_reason': 'incomplete_reasoning'}], 'error': {'message': failure, 'type': 'upstream_stream_error', 'code': 'incomplete_stream'}})}\n\n".encode("utf-8"))
                except (BrokenPipeError, ConnectionResetError):
                    pass
                if not outcome.get("retryable") and not outcome.get("starved") and outcome.get("broken") is None:
                    # Non-recoverable transport fault: keep whatever completed
                    # (finish chunks withheld above are flushed only here).
                    for hchunk in outcome.get("held", []):
                        try:
                            self.wfile.write(f"data: {json.dumps(hchunk)}\n\n".encode("utf-8"))
                        except (BrokenPipeError, ConnectionResetError):
                            pass
            else:
                # Keepable: flush the withheld tool-call and finish chunks.
                for hchunk in outcome.get("held", []):
                    self.wfile.write(f"data: {json.dumps(hchunk)}\n\n".encode("utf-8"))
            if not outcome.get("broken"):
                try:
                    self.wfile.write(b"data: [DONE]\n\n")
                    self.wfile.flush()
                except (BrokenPipeError, ConnectionResetError):
                    pass  # the client may already be gone
        except (BrokenPipeError, ConnectionResetError):
            raise


class _ServerState:
    """`/api/state`: counters, budget, fingerprints — same shape the opencode
    plugin and `bin/vibe-quota.sh` read, including the 60 s budget cache."""

    @classmethod
    def serve(cls, handler: "_Handler") -> None:
        with _STATE_LOCK:
            stats = dict(_STATE)  # copy under the lock, release before I/O
            cooldowns = dict(_STATE["cooldown"])
        total = max(stats["tokens_in"], 1)
        # GET carries no OAuth form field; the caller may present the key as a
        # bearer (the same contract the POST routes use). Fingerprints are all
        # this endpoint exposes, so honouring it leaks nothing.
        auth = handler.headers.get("Authorization") or ""
        token = auth[7:].strip() if auth.lower().startswith("bearer ") else ""
        key = _pick_key(token)
        state = {
            "ok": True,
            "version": "1.0.0",
            "service": "mistral-vibe-hermes",
            "mode": "in-process",
            "port": _Server.port(),
            "user_agent": _vibe_ua(),
            "uptime_s": int(time.time() - stats["started_at"]),
            "keys": {
                # Fingerprints only: raw keys are bearer secrets and this
                # endpoint is reachable from any local process.
                "list": (
                    [{"key": _fingerprint(key), "cooldown_s": max(0, int(cooldowns.get(key, 0) - time.time()))}]
                    if key
                    else []
                ),
                "writable": False,
            },
            "requests": {
                "total": stats["total"],
                "errors": stats["errors"],
                "tokens_in": stats["tokens_in"],
                "tokens_out": stats["tokens_out"],
                "tokens_cached": stats["tokens_cached"],
                "cache_hit_pct": round(1000 * stats["tokens_cached"] / total) / 10,
                "reasoning_out": stats["reasoning_out"],
                "reasoning_retries": stats["reasoning_retries"],
            },
            "budget": _load_budget(key) if key else None,
            "models": list(MODELS),
        }
        try:
            handler._json(200, state)
        except (BrokenPipeError, ConnectionResetError):
            pass


class _Server:
    """Lazily started loopback server, one per Hermes process."""

    _lock = threading.Lock()
    _httpd: ThreadingHTTPServer | None = None

    @classmethod
    def port(cls) -> int:
        cls.url()
        assert cls._httpd is not None
        return cls._httpd.server_address[1]

    @classmethod
    def url(cls) -> str:
        with cls._lock:
            if cls._httpd is None:
                httpd = ThreadingHTTPServer(("127.0.0.1", 0), _Handler)
                httpd.daemon_threads = True
                thread = threading.Thread(target=httpd.serve_forever, name="mistral-vibe", daemon=True)
                thread.start()
                cls._httpd = httpd
            port = cls._httpd.server_address[1]
        return f"http://127.0.0.1:{port}/v1"


# ── profile ──────────────────────────────────────────────────────────


def _model_setup_flow(profile: Any, config: Any, current_model: str, args: Any) -> None:
    """``hermes model`` step for this provider: key, then a picker with real names.

    Core's generic API-key flow prints bare wire ids, and the friendly name only
    exists in a note slot that flow never fills. Everything else (prompt wording,
    config write, credential storage) stays Hermes' own, imported lazily so provider
    discovery never pays for a setup import.
    """
    from hermes_cli.config import save_env_value
    from hermes_cli.model_setup import persist_model_selection

    key = _resolve_key(None)
    if not key:
        from hermes_cli.cli_output import line_input

        try:
            typed = line_input("Mistral Vibe API key (mstrl_…): ").strip()
        except (EOFError, KeyboardInterrupt):
            return
        if not typed:
            print("No key entered. Get one at https://chat.mistral.ai/code → Advanced.")
            return
        save_env_value("MISTRAL_VIBE_KEY", typed)
        key = typed

    rows = profile.discover_models() or []
    notes = {row["id"]: row["note"] for row in rows if row.get("note")}
    ids = [row["id"] for row in rows] or list(MODELS)
    try:
        from hermes_cli.auth import _prompt_model_selection
    except ImportError:  # pragma: no cover - older Hermes without the picker helper
        selected = ids[0] if ids else ""
    else:
        selected = _prompt_model_selection(
            ids, current_model=current_model, notes=notes,
            confirm_provider=profile.name, confirm_base_url=profile.base_url, confirm_api_key=key,
            title="Select default Mistral Vibe model:",
        )
    if not selected:
        print("No change.")
        return
    persist_model_selection(selected, profile.name, base_url=profile.base_url, api_mode=profile.api_mode)
    print(f"Default model set to: {selected} — {MODEL_LABELS.get(selected, '')}")


class MistralVibeProfile(ProviderProfile):
    def discover_models(self, **kwargs: Any) -> list[dict[str, Any]] | None:
        """Annotated picker rows: the wire id stays the id, the note carries the name.

        Hermes renders `id` as the selectable value and `note` dim beside it, which is
        where a human-readable name belongs — rewriting the id would change what goes
        on the wire and break model routing.
        """
        return [
            {"id": model, "label": MODEL_LABELS.get(model, model), "note": model_note(model)}
            for model in MODELS
        ]

    def fetch_models(
        self, *, api_key: str | None = None, base_url: str | None = None, timeout: float = 8.0
    ) -> list[str] | None:
        """The Vibe surface, curated.

        Mistral's own `/models` lists the whole account catalog (codestral, voxtral,
        magistral, embeddings-adjacent entries) with metadata this plugin does not
        describe. Offering those rows would hand the picker models whose context and
        effort tables are unknown, so the catalog stays the five declared here.
        """
        return list(MODELS)

    def get_max_tokens(self, model: str | None) -> int | None:
        # Accept both spellings: the picker's friendly id and the wire id.
        name = str(model or "")
        return MAX_TOKENS.get(name, MAX_TOKENS.get(friendly_id(name), self.default_max_tokens))

    def get_model_context_length(self, model: str) -> int | None:
        name = str(model or "")
        return CONTEXT_WINDOW.get(name, CONTEXT_WINDOW.get(friendly_id(name)))

    def supported_reasoning_efforts(self, model: str | None) -> tuple[str, ...] | None:
        """Wire levels this model accepts (declarative form of the clamp table)."""
        ladder = effort_ladder(str(model or ""))
        return ladder or None

    def build_api_kwargs_extras(
        self, *, reasoning_config: dict | None = None, **context: Any
    ) -> tuple[dict[str, Any], dict[str, Any]]:
        """Put ``reasoning_effort`` on the request as a TOP-LEVEL field.

        Mistral takes it there, not inside ``extra_body.reasoning`` (the OpenRouter
        shape). A profile that overrides neither this nor ``reasoning_payload`` sends
        no reasoning field at all, so the client's level would be dropped silently.
        The value is already wire-legal for this model; ``normalize_request`` clamps
        again on the way out, which is idempotent.
        """
        if not isinstance(reasoning_config, dict):
            return {}, {}
        model = str(context.get("model") or "")
        ladder = effort_ladder(model)
        if not ladder:
            return {}, {}
        effort = str(reasoning_config.get("effort") or "").strip().lower()
        if reasoning_config.get("enabled") is False:
            # Only a model that publishes `none` can be told to stop thinking; the
            # others would 400 on an invented level, so the field is omitted.
            return ({}, {"reasoning_effort": "none"}) if "none" in ladder else ({}, {})
        mapped = _map_effort(effort, model) if effort else None
        if mapped is None:
            return {}, {}
        return {}, {"reasoning_effort": mapped}

    def create_client(self, **client_kwargs: Any) -> Any:
        """Point the shared OpenAI client at this process's own loopback server.

        Returning a client here is the supported way for an out-of-tree provider
        to own its transport; everything else (retries, streaming, tool parsing)
        stays Hermes' stock OpenAI path.
        """
        try:
            import openai
        except ImportError:
            return None
        kwargs = {
            key: value
            for key, value in client_kwargs.items()
            if key in {"api_key", "timeout", "max_retries", "http_client", "default_headers"}
        }
        kwargs["api_key"] = client_kwargs.get("api_key") or _resolve_key(None) or "local"
        kwargs["base_url"] = _Server.url()
        headers = dict(kwargs.pop("default_headers", None) or {})
        headers["User-Agent"] = _vibe_ua()
        kwargs["default_headers"] = headers
        return openai.OpenAI(**kwargs)

    def fetch_account_usage(self, *, api_key: str | None = None, base_url: str | None = None):
        # Imported here: agent.account_usage pulls hermes_cli.runtime_provider, and a
        # module-level import breaks provider discovery with a circular import
        # (which silently disables `hermes usage`).
        from agent.account_usage import AccountUsageSnapshot, AccountUsageWindow

        key = _resolve_key(api_key)
        if not key:
            return None
        request = urllib.request.Request(
            f"{_upstream()}/v1/billing/budget",
            headers={"Authorization": f"Bearer {key}", "User-Agent": _vibe_ua()},
        )
        try:
            with urllib.request.urlopen(request, timeout=10) as response:
                payload = json.loads(response.read().decode())
        except Exception:  # noqa: BLE001 - usage is best-effort, never fatal
            return None

        # `/v1/billing/budget` reports both allowances; top-level fields are the
        # API one, so read the vibe one explicitly.
        vibe = payload.get("vibe_budget") or payload
        used = vibe.get("usage_percentage")
        if not isinstance(used, (int, float)):
            return None
        reset_at = None
        resets_at = vibe.get("reset_at")
        if isinstance(resets_at, str):
            try:
                reset_at = datetime.fromisoformat(resets_at.replace("Z", "+00:00"))
            except ValueError:
                reset_at = None
        total = vibe.get("initial_budget")
        window = AccountUsageWindow(
            label="Vibe month",
            used_percent=round(float(used), 2),
            reset_at=reset_at,
            detail=f"${total:.0f} allowance" if isinstance(total, (int, float)) else None,
        )
        return AccountUsageSnapshot(
            provider=self.name,
            source="mistral_vibe_direct",
            fetched_at=datetime.now(timezone.utc),
            windows=(window,),
        )


def _setup_efforts(model: str) -> tuple[str, ...] | None:
    """Levels the ``hermes model`` effort step offers: exactly what reaches the wire."""
    return effort_ladder(str(model or "")) or None


_PROFILE = MistralVibeProfile(
    name="mistral-vibe",
    aliases=("mistral-vibe-direct", "vibe"),
    display_name="Mistral Vibe",
    description="Mistral Vibe — $300/month Vibe allowance",
    signup_url="https://chat.mistral.ai/code",
    env_vars=("MISTRAL_VIBE_KEY",),
    base_url=f"{DEFAULT_UPSTREAM}/v1",
    auth_type="api_key",
    api_mode="chat_completions",
    default_aux_model="zai-glm-5-3-flash",
    fallback_models=MODELS,
    # Short names, resolved before core guessing; keeps `/model glm-flash` working
    # like omp's fuzzy `--model glm-flash`.
    model_aliases={
        "glm": "zai-glm-5-3",
        "glm-flash": "zai-glm-5-3-flash",
        "deepseek": "deepseek-v4-1-flash-1017",
        "deepseek-flash": "deepseek-v4-1-flash-1017",
        "large": "mistral-large-4-0",
        "medium": "mistral-medium-latest",
    },
    default_headers={"User-Agent": _vibe_ua()},
    model_capabilities={
        model: {
            "supports_reasoning": bool(effort_ladder(model)),
            "supports_vision": VISION[model],
            "supports_tools": True,
            "context_window": CONTEXT_WINDOW[model],
            "model_family": "mistral",
        }
        for model in MODELS
    },
    # `model_setup_flow` and `setup_reasoning_efforts` are dataclass FIELDS on
    # ProviderProfile, not overridable methods: a subclass method of the same name
    # is shadowed by the field's None/() default, so they must be passed here.
    model_setup_flow=lambda config, current_model, args: _model_setup_flow(
        _PROFILE, config, current_model, args),
    setup_reasoning_efforts=_setup_efforts,
)
register_provider(_PROFILE)
