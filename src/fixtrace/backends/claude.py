"""Claude backend (Anthropic Messages API, manual tool loop driven by the graph)."""

from __future__ import annotations

from typing import Any

import anthropic

from ..agent import ToolCall, Turn

# USD per million tokens: input, output, cache write (5 min), cache read.
PRICES = {
    "claude-opus-5-5": (4.00, 20.00, 5.00, 0.20),
    "claude-haiku-5-5": (0.10, 0.50, 0.125, 0.01),
}


def cost_usd(model: str, usage: dict[str, int]) -> float:
    i, o, w, r = PRICES[model]
    return (usage.get("input_tokens", 0) * i + usage.get("output_tokens", 0) * o
            + usage.get("cache_creation_input_tokens", 0) * w
            + usage.get("cache_read_input_tokens", 0) * r) / 1e6


class ClaudeBackend:
    def __init__(self, model: str = "claude-opus-5-5", effort: str = "medium",
                 client: anthropic.Anthropic | None = None) -> None:
        self.model = model
        self.effort = effort
        self.name = f"{model}@{effort}"
        self.client = client or anthropic.Anthropic(max_retries=6)
        self._system = ""
        self._tools: list[dict] = []
        self._messages: list[dict[str, Any]] = []

    def start(self, system: str, tools: list[dict], prompt: str) -> None:
        self._system = system
        self._tools = tools
        self._messages = [{"role": "user", "content": prompt}]

    def step(self, results: list[dict[str, str]], note: str | None) -> Turn:
        if results or note:
            content: list[dict[str, Any]] = [
                {"type": "tool_result", "tool_use_id": r["id"], "content": r["content"],
                 "is_error": r["content"].startswith("Error:")}
                for r in results
            ]
            if note:
                content.append({"type": "text", "text": note})
            self._messages.append({"role": "user", "content": content})
        try:
            resp = self.client.messages.create(
                model=self.model,
                max_tokens=8000,
                system=self._system,
                tools=self._tools,
                messages=self._messages,
                cache_control={"type": "ephemeral"},  # caches the growing conversation prefix
                output_config={"effort": self.effort},
            )
        except anthropic.APIStatusError as e:
            return Turn(error=f"api_error {e.status_code}: {str(e.message)[:200]}")
        except anthropic.APIConnectionError as e:
            return Turn(error=f"connection_error: {str(e)[:200]}")
        usage = {k: int(getattr(resp.usage, k, 0) or 0) for k in
                 ("input_tokens", "output_tokens", "cache_creation_input_tokens", "cache_read_input_tokens")}
        if resp.stop_reason == "refusal":
            return Turn(usage=usage, error="refusal")
        # Thinking blocks must go back unchanged, so the whole content list is replayed.
        self._messages.append({"role": "assistant", "content": resp.content})
        text = "\n".join(b.text for b in resp.content if b.type == "text").strip()
        calls = [ToolCall(b.id, b.name, dict(b.input)) for b in resp.content if b.type == "tool_use"]
        return Turn(text=text, calls=calls, usage=usage,
                    error="max_tokens" if resp.stop_reason == "max_tokens" and not calls else None)
