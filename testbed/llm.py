"""Client for the local Ollama server. Localhost only; no hosted API."""

from __future__ import annotations

import dataclasses
import json
import time
import urllib.error
import urllib.request
from dataclasses import dataclass, field
from typing import Any


# Model packages carry their own sampling defaults (qwen3.5: presence_penalty 1.5), which change
# greedy output and differ between models. All are neutralised, and draft models are switched off.
NEUTRAL = {"presence_penalty": 0.0, "frequency_penalty": 0.0, "repeat_penalty": 1.0, "draft_num_predict": 0}


class LLMError(RuntimeError):
    """The server answered with an error for this request (overflow, unparsable tool call)."""


@dataclass
class Reply:
    content: str
    tool_calls: list[dict[str, Any]]  # [{"name": ..., "arguments": {...}}]
    tokens_in: int
    tokens_out: int
    info: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class ModelSpec:
    tag: str
    num_ctx: int
    num_predict: int
    temperature: float = 0.0
    seed: int = 0
    think: bool | None = None


class Ollama:
    def __init__(self, host: str = "http://127.0.0.1:11434", timeout: float = 600):
        if not host.startswith(("http://127.0.0.1", "http://localhost")):
            raise ValueError("only a local server is allowed")
        self.host = host
        self.timeout = timeout

    def _call(self, path: str, body: dict[str, Any] | None = None) -> dict[str, Any]:
        data = None if body is None else json.dumps(body).encode()
        request = urllib.request.Request(self.host + path, data=data, headers={"Content-Type": "application/json"})
        try:
            with urllib.request.urlopen(request, timeout=self.timeout) as response:
                return json.loads(response.read())
        except urllib.error.HTTPError as exc:
            raise LLMError(f"HTTP {exc.code}: {exc.read().decode(errors='replace')[:500]}") from exc

    def version(self) -> str:
        return self._call("/api/version")["version"]

    def installed(self) -> dict[str, dict[str, Any]]:
        return {m["name"]: m for m in self._call("/api/tags")["models"]}

    def loaded(self) -> list[dict[str, Any]]:
        return self._call("/api/ps")["models"]

    def show(self, tag: str) -> dict[str, Any]:
        return self._call("/api/show", {"model": tag})

    def unload(self, tag: str) -> None:
        self._call("/api/generate", {"model": tag, "keep_alive": 0})

    def flush(self, spec: ModelSpec) -> None:
        """Overwrite the model's live slot so that the next request shares no cached prefix."""
        self.chat(dataclasses.replace(spec, num_predict=1), [{"role": "user", "content": "0"}])

    def chat(
        self,
        spec: ModelSpec,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]] | None = None,
        schema: dict[str, Any] | None = None,
    ) -> Reply:
        body: dict[str, Any] = {
            "model": spec.tag, "messages": messages, "stream": False, "keep_alive": -1,
            "truncate": False, "shift": False,  # an overlong prompt must fail, not lose text silently
            "options": {"temperature": spec.temperature, "seed": spec.seed,
                        "num_ctx": spec.num_ctx, "num_predict": spec.num_predict, **NEUTRAL},
        }
        if spec.think is not None:
            body["think"] = spec.think
        if tools:
            body["tools"] = tools
        if schema:
            body["format"] = schema
        start = time.perf_counter()
        raw = self._call("/api/chat", body)
        message = raw["message"]
        calls = [
            {"name": c["function"]["name"], "arguments": c["function"].get("arguments") or {}}
            for c in message.get("tool_calls") or []
        ]
        return Reply(
            content=message.get("content") or "",
            tool_calls=calls,
            tokens_in=raw.get("prompt_eval_count", 0),
            tokens_out=raw.get("eval_count", 0),
            info={
                "model": spec.tag,
                "client_s": time.perf_counter() - start,
                "load_s": raw.get("load_duration", 0) / 1e9,
                "prefill_s": raw.get("prompt_eval_duration", 0) / 1e9,
                "decode_s": raw.get("eval_duration", 0) / 1e9,
                "cached_tokens": raw.get("prompt_eval_cached_count"),
                "done_reason": raw.get("done_reason"),
            },
        )
