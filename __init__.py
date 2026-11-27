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

import json
import os
import threading
import urllib.error
import urllib.request
from datetime import datetime, timezone
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any

from providers import register_provider
from providers.base import ProviderProfile

DEFAULT_UPSTREAM = "https://api.mistral.ai"
VIBE_VERSION = os.environ.get("MISTRAL_VIBE_VERSION", "3.1.5")
MODELS = (
    "zai-glm-5-3-flash",
    "zai-glm-5-3",
    "deepseek-v4-1-flash-1017",
    "mistral-large-4-0",
    "mistral-medium-latest",
)
# Reported by the live catalog (`/v1/models?surface=vibe-code` → `max_context_length`).
CONTEXT_WINDOW = {model: 1048576 for model in MODELS}
CONTEXT_WINDOW["mistral-medium-latest"] = 262144
# Output caps, per model. `mistral-large-4-0` is enforced upstream ("supports at most
# 262144 completion tokens"); the others accept larger requests, so these are the
# published ceilings rather than a probe artefact.
MAX_TOKENS = {
    "zai-glm-5-3": 131072,
    "zai-glm-5-3-flash": 131072,
    "deepseek-v4-1-flash-1017": 128000,
    "mistral-large-4-0": 262144,
    "mistral-medium-latest": 262144,
}
# Same names omp shows in its /model picker, so one model reads the same in both
# agents. Hermes keeps the wire id selectable and puts this beside it as a note;
# renaming the id would change what reaches the API.
MODEL_LABELS = {
    "zai-glm-5-3": "GLM 5.3 (Vibe)",
    "zai-glm-5-3-flash": "GLM 5.3 Flash (Vibe)",
    "deepseek-v4-1-flash-1017": "DeepSeek V4.1 Flash (Vibe)",
    "mistral-large-4-0": "Mistral Large 4 (Vibe)",
    "mistral-medium-latest": "Mistral Medium (Vibe)",
}
# Vision comes straight from the live catalog capabilities; `zai-glm-5-3` is the one
# text-only model on the Vibe surface.
VISION = {model: model != "zai-glm-5-3" for model in MODELS}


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
    return f"{MODEL_LABELS.get(model, model)} · {model_specs(model)}"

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
}


def effort_ladder(model: str) -> tuple[str, ...]:
    """The wire levels *model* accepts, weakest first.

    Derived from its clamp table so the two can never disagree: every Hermes-internal
    effort maps onto exactly one of these.
    """
    table = REASONING_EFFORTS.get(model)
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


# ── request normalisation ────────────────────────────────────────────


def _weakest(table: dict[str, str]) -> str:
    return sorted(set(table.values()), key=lambda v: EFFORT_RANK.get(v, 0))[0]


def _map_effort(effort: Any, model: Any) -> str | None:
    if effort is None or effort == "":
        return None
    table = REASONING_EFFORTS.get(str(model))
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

    def _json(self, status: int, payload: Any) -> None:
        body = json.dumps(payload).encode()
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def _key(self) -> str | None:
        auth = self.headers.get("Authorization") or ""
        token = auth[7:].strip() if auth.lower().startswith("bearer ") else ""
        if token and token not in {"local", "missing"}:
            return token
        return _resolve_key(None)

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
            self._json(200, {"ok": True, "service": "mistral-vibe-hermes", "models": len(MODELS)})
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
        key = self._key()
        if not key:
            self._json(401, {"error": {"message": "no Mistral Vibe key: set MISTRAL_VIBE_KEY or run `hermes auth add mistral-vibe`"}})
            return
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
            response = urllib.request.urlopen(request, timeout=120)
        except urllib.error.HTTPError as exc:
            detail = exc.read().decode("utf-8", "replace")
            self._json(exc.code, {"error": {"message": detail or exc.reason, "type": "upstream_error"}})
            return
        except Exception as exc:  # noqa: BLE001 - network failure surfaces as a 502
            self._json(502, {"error": {"message": f"upstream unreachable: {exc}"}})
            return

        if not body.get("stream"):
            with response:
                raw = response.read()
            try:
                payload = json.loads(raw)
            except json.JSONDecodeError:
                self._json(502, {"error": {"message": "upstream sent a non-JSON body"}})
                return
            self._json(200, normalize_response(payload))
            return

        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream")
        self.send_header("Cache-Control", "no-cache")
        self.send_header("Connection", "close")
        self.send_header("X-Accel-Buffering", "no")
        self.end_headers()
        try:
            with response:
                for raw in response:
                    line = raw.decode("utf-8", "replace").strip()
                    if not line.startswith("data:"):
                        continue
                    data = line[5:].strip()
                    if data == "[DONE]":
                        self.wfile.write(b"data: [DONE]\n\n")
                        break
                    try:
                        payload = json.loads(data)
                    except json.JSONDecodeError:
                        continue
                    for chunk in split_finish_chunk(normalize_response(payload)):
                        self.wfile.write(f"data: {json.dumps(chunk)}\n\n".encode())
        except Exception as exc:  # noqa: BLE001 - client-facing stream error
            self.wfile.write(f"data: {json.dumps({'error': {'message': str(exc)}})}\n\n".encode())
        finally:
            try:
                self.wfile.write(b"data: [DONE]\n\n")
                self.wfile.flush()
            except Exception:  # noqa: BLE001 - the client may already be gone
                pass


class _Server:
    """Lazily started loopback server, one per Hermes process."""

    _lock = threading.Lock()
    _httpd: ThreadingHTTPServer | None = None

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
        return MAX_TOKENS.get(str(model or ""), self.default_max_tokens)

    def get_model_context_length(self, model: str) -> int | None:
        return CONTEXT_WINDOW.get(str(model or ""))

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
