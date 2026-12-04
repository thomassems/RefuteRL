"""Adapter for any OpenAI-compatible chat completions endpoint.

The same code talks to DeepSeek's OpenAI endpoint, OpenRouter, and later a
vLLM server for small models; only the base URL, key and model change.

Notes:
- Reasoning text must go back to the server on later turns. DeepSeek returns a
  400 error otherwise when tools are in the request. DeepSeek calls the field
  reasoning_content, OpenRouter calls it reasoning (plus reasoning_details), so
  whichever fields the server returned are copied into the history.
- Tool call arguments arrive as a JSON string. Small models sometimes produce
  invalid JSON; those calls are marked malformed instead of failing the episode.
- tool_choice is never set; DeepSeek rejects "required" in thinking mode.
"""

import json
import os
from typing import Any

import openai

from refuterl.providers.base import ModelTurn, ToolCall, ToolResult, Usage
from refuterl.tools import ToolSpec

DEEPSEEK_OPENAI_BASE_URL = "https://api.deepseek.com"
OPENROUTER_BASE_URL = "https://openrouter.ai/api/v1"
DEFAULT_MAX_TOKENS = 16_000
REASONING_FIELDS = ("reasoning_content", "reasoning", "reasoning_details")

# OpenAI finish reasons mapped to the Anthropic-style names the eval uses.
STOP_REASONS = {"length": "max_tokens", "tool_calls": "tool_use", "stop": "end_turn"}


def _field(obj: Any, name: str) -> Any:
    """Read a field that may be a declared attribute or an extra one the server added."""
    value = getattr(obj, name, None)
    if value is None:
        value = (getattr(obj, "model_extra", None) or {}).get(name)
    return value


class OpenAICompatConversation:
    def __init__(
        self,
        client: Any,
        model: str,
        system: str,
        prompt: str,
        tools: list[ToolSpec],
        max_tokens: int,
        extra_body: dict[str, Any] | None,
    ):
        self.client = client
        self.model = model
        self.tools = [
            {
                "type": "function",
                "function": {
                    "name": t.name,
                    "description": t.description,
                    "parameters": t.input_schema,
                },
            }
            for t in tools
        ]
        self.max_tokens = max_tokens
        self.extra_body = extra_body
        self.messages: list[dict[str, Any]] = [
            {"role": "system", "content": system},
            {"role": "user", "content": prompt},
        ]

    def send(self) -> ModelTurn:
        kwargs: dict[str, Any] = {
            "model": self.model,
            "messages": self.messages,
            "tools": self.tools,
            "max_tokens": self.max_tokens,
        }
        if self.extra_body:
            kwargs["extra_body"] = self.extra_body
        response = self.client.chat.completions.create(**kwargs)
        choice = response.choices[0]
        message = choice.message

        raw_calls = message.tool_calls or []
        history_entry: dict[str, Any] = {"role": "assistant", "content": message.content or ""}
        if raw_calls:
            history_entry["tool_calls"] = [
                {
                    "id": c.id,
                    "type": "function",
                    "function": {"name": c.function.name, "arguments": c.function.arguments},
                }
                for c in raw_calls
            ]
        thinking_chars = 0
        for name in REASONING_FIELDS:
            value = _field(message, name)
            if value is not None:
                history_entry[name] = value
                if isinstance(value, str):
                    thinking_chars += len(value)
        self.messages.append(history_entry)

        usage = getattr(response, "usage", None)
        return ModelTurn(
            text=message.content or "",
            tool_calls=[_parse_call(c) for c in raw_calls],
            stop_reason=STOP_REASONS.get(choice.finish_reason, choice.finish_reason),
            thinking_chars=thinking_chars,
            usage=Usage(
                input_tokens=getattr(usage, "prompt_tokens", 0) or 0,
                output_tokens=getattr(usage, "completion_tokens", 0) or 0,
            ),
        )

    def add_tool_results(self, results: list[ToolResult]) -> None:
        for r in results:
            self.messages.append({"role": "tool", "tool_call_id": r.call_id, "content": r.content})


def _parse_call(call: Any) -> ToolCall:
    name = call.function.name
    raw = call.function.arguments or ""
    try:
        parsed = json.loads(raw) if raw.strip() else {}
    except json.JSONDecodeError as e:
        return ToolCall(call.id, name, {}, malformed=f"arguments are not valid JSON ({e.msg})")
    if not isinstance(parsed, dict):
        return ToolCall(call.id, name, {}, malformed="arguments must be a JSON object")
    return ToolCall(call.id, name, parsed)


class OpenAICompatProvider:
    def __init__(
        self,
        model: str,
        name: str,
        api_key: str | None = None,
        base_url: str | None = None,
        max_tokens: int = DEFAULT_MAX_TOKENS,
        extra_body: dict[str, Any] | None = None,
        client: Any = None,
    ):
        self.name = name
        self.model = model
        self.max_tokens = max_tokens
        self.extra_body = extra_body
        self.client = client or openai.OpenAI(api_key=api_key, base_url=base_url)

    def start(self, system: str, prompt: str, tools: list[ToolSpec]) -> OpenAICompatConversation:
        return OpenAICompatConversation(
            self.client, self.model, system, prompt, tools, self.max_tokens, self.extra_body
        )


def _key(var: str) -> str:
    value = os.environ.get(var)
    if not value:
        raise RuntimeError(f"{var} is not set. Add it to .env or your environment.")
    return value


def deepseek_openai(
    model: str = "deepseek-flash", thinking: bool = True, **kwargs: Any
) -> OpenAICompatProvider:
    """DeepSeek through its OpenAI-compatible endpoint. Reads DEEPSEEK_API_KEY."""
    return OpenAICompatProvider(
        model,
        name="deepseek-openai",
        api_key=_key("DEEPSEEK_API_KEY"),
        base_url=DEEPSEEK_OPENAI_BASE_URL,
        extra_body={"thinking": {"type": "enabled" if thinking else "disabled"}},
        **kwargs,
    )


def openrouter(model: str, **kwargs: Any) -> OpenAICompatProvider:
    """Any model on OpenRouter, including small open models. Reads OPENROUTER_API_KEY."""
    return OpenAICompatProvider(
        model,
        name="openrouter",
        api_key=_key("OPENROUTER_API_KEY"),
        base_url=OPENROUTER_BASE_URL,
        **kwargs,
    )
