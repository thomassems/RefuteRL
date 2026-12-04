"""The OpenAI-compatible adapter, tested against a fake client (no network, no API key)."""

from types import SimpleNamespace

import pytest

from refuterl.providers import openai_compat as adapter
from refuterl.providers.base import ToolResult
from refuterl.providers.openai_compat import OpenAICompatProvider
from refuterl.tools import tool_specs


class FakeCompletions:
    def __init__(self, responses):
        self.responses = list(responses)
        self.requests = []

    def create(self, **kwargs):
        self.requests.append({**kwargs, "messages": [dict(m) for m in kwargs["messages"]]})
        return self.responses.pop(0)


def call(id_, name, arguments):
    return SimpleNamespace(id=id_, function=SimpleNamespace(name=name, arguments=arguments))


def response(content="", tool_calls=None, finish_reason="tool_calls", **message_fields):
    message = SimpleNamespace(content=content, tool_calls=tool_calls, **message_fields)
    return SimpleNamespace(
        choices=[SimpleNamespace(message=message, finish_reason=finish_reason)],
        usage=SimpleNamespace(prompt_tokens=100, completion_tokens=20),
    )


def make_provider(responses, extra_body=None):
    completions = FakeCompletions(responses)
    client = SimpleNamespace(chat=SimpleNamespace(completions=completions))
    provider = OpenAICompatProvider("m", name="test", client=client, extra_body=extra_body)
    return provider, completions


def test_tool_loop_passes_reasoning_back():
    provider, completions = make_provider(
        [
            response(
                "Searching.",
                [call("c1", "run_python", '{"code": "print(1)"}')],
                reasoning_content="think hard",
            ),
            response("Done.", None, finish_reason="stop"),
        ],
        extra_body={"thinking": {"type": "enabled"}},
    )
    conversation = provider.start("sys", "claim", tool_specs(True))
    first = conversation.send()
    assert first.text == "Searching."
    assert [(c.id, c.name, c.input) for c in first.tool_calls] == [
        ("c1", "run_python", {"code": "print(1)"})
    ]
    assert first.stop_reason == "tool_use"
    assert first.thinking_chars == len("think hard")
    assert first.usage.input_tokens == 100

    conversation.add_tool_results([ToolResult("c1", "1\n")])
    second = conversation.send()
    assert second.stop_reason == "end_turn"

    request = completions.requests[1]
    system, user, assistant, tool = request["messages"]
    assert system == {"role": "system", "content": "sys"}
    # DeepSeek returns a 400 error if reasoning_content is not sent back.
    assert assistant["reasoning_content"] == "think hard"
    assert assistant["tool_calls"][0]["function"]["arguments"] == '{"code": "print(1)"}'
    assert tool == {"role": "tool", "tool_call_id": "c1", "content": "1\n"}


def test_request_shape():
    provider, completions = make_provider(
        [response("hi", None, finish_reason="stop")], extra_body={"thinking": {"type": "disabled"}}
    )
    provider.start("sys", "claim", tool_specs(False)).send()
    request = completions.requests[0]
    assert [t["function"]["name"] for t in request["tools"]] == ["submit"]
    assert request["tools"][0]["type"] == "function"
    assert request["extra_body"] == {"thinking": {"type": "disabled"}}
    assert "tool_choice" not in request


def test_openrouter_style_reasoning_in_extra_fields_is_passed_back():
    reply = response("x", None, finish_reason="stop", model_extra={"reasoning": "abc"})
    provider, completions = make_provider([reply, response("y", None, finish_reason="stop")])
    conversation = provider.start("sys", "claim", tool_specs(False))
    assert conversation.send().thinking_chars == 3
    conversation.send()
    assert completions.requests[1]["messages"][2]["reasoning"] == "abc"


def test_length_limit_maps_to_max_tokens():
    provider, _ = make_provider([response("", None, finish_reason="length")])
    assert provider.start("s", "c", tool_specs(True)).send().stop_reason == "max_tokens"


@pytest.mark.parametrize(
    ("arguments", "problem"),
    [('{"code": "print(1)"', "not valid JSON"), ('["a"]', "JSON object")],
)
def test_malformed_arguments_are_marked_not_raised(arguments, problem):
    provider, _ = make_provider([response("", [call("c1", "run_python", arguments)])])
    (parsed,) = provider.start("s", "c", tool_specs(True)).send().tool_calls
    assert parsed.input == {}
    assert problem in parsed.malformed


def test_empty_arguments_are_an_empty_object():
    provider, _ = make_provider([response("", [call("c1", "submit", "")])])
    (parsed,) = provider.start("s", "c", tool_specs(True)).send().tool_calls
    assert (parsed.input, parsed.malformed) == ({}, None)


def test_presets(monkeypatch):
    monkeypatch.setenv("DEEPSEEK_API_KEY", "test-key")
    monkeypatch.setenv("OPENROUTER_API_KEY", "test-key")
    ds = adapter.deepseek_openai()
    assert (ds.name, ds.model) == ("deepseek-openai", "deepseek-flash")
    assert str(ds.client.base_url).rstrip("/") == adapter.DEEPSEEK_OPENAI_BASE_URL
    assert ds.extra_body == {"thinking": {"type": "enabled"}}
    orr = adapter.openrouter("qwen/some-model")
    assert orr.name == "openrouter"
    assert str(orr.client.base_url).rstrip("/") == adapter.OPENROUTER_BASE_URL
    assert orr.extra_body is None


def test_presets_need_keys(monkeypatch):
    monkeypatch.delenv("OPENROUTER_API_KEY", raising=False)
    with pytest.raises(RuntimeError, match="OPENROUTER_API_KEY"):
        adapter.openrouter("qwen/some-model")
