"""Unit tests for sentinel_gcp/llm.py — no network, no API cost.

Guards the two Sonnet 5.5 behaviour changes that broke the pipeline's
old `response.content[0].text` / `if response.content:` pattern."""
from types import SimpleNamespace

from sentinel_gcp import llm
from sentinel_gcp.config import settings


def _block(type_, **kw):
    return SimpleNamespace(type=type_, **kw)


def _resp(*blocks):
    return SimpleNamespace(content=list(blocks), stop_reason="end_turn")


def test_text_after_thinking_block_is_returned():
    r = _resp(_block("thinking", thinking="", signature="sig"), _block("text", text='{"ok": true}'))
    assert llm.response_text(r) == '{"ok": true}'
    assert llm.has_text(r)


def test_thinking_only_response_counts_as_no_answer():
    # e.g. hit max_tokens while thinking, or a refusal — must trigger the
    # refusal/retry path, not be parsed as an empty answer.
    r = _resp(_block("thinking", thinking="", signature="sig"))
    assert llm.response_text(r) == ""
    assert not llm.has_text(r)


def test_empty_and_none_responses():
    assert not llm.has_text(None)
    assert not llm.has_text(_resp())


def test_multiple_text_blocks_are_joined():
    r = _resp(_block("text", text="part1 "), _block("text", text="part2"))
    assert llm.response_text(r) == "part1 part2"


class _FakeMessages:
    def __init__(self):
        self.kwargs = None

    def create(self, **kwargs):
        self.kwargs = kwargs
        return _resp(_block("text", text="ok"))


def test_create_message_uses_configured_model_and_thinking(monkeypatch):
    monkeypatch.setattr(settings, "ANTHROPIC_MODEL", "claude-sonnet-5-5")
    monkeypatch.setattr(settings, "ANTHROPIC_THINKING", "between_tools")
    monkeypatch.setattr(settings, "ANTHROPIC_EFFORT", "")
    fake = SimpleNamespace(messages=_FakeMessages())

    llm.create_message(client=fake, max_tokens=10, messages=[{"role": "user", "content": "hi"}])

    sent = fake.messages.kwargs
    assert sent["model"] == "claude-sonnet-5-5"
    assert sent["extra_body"] == {"thinking": {"type": "between_tools"}}
    assert "temperature" not in sent  # sampling params now 400 on Sonnet 5.5


def test_create_message_can_omit_thinking_and_set_effort(monkeypatch):
    monkeypatch.setattr(settings, "ANTHROPIC_THINKING", "")
    monkeypatch.setattr(settings, "ANTHROPIC_EFFORT", "medium")
    fake = SimpleNamespace(messages=_FakeMessages())

    llm.create_message(client=fake, max_tokens=10, messages=[])

    assert fake.messages.kwargs["extra_body"] == {"output_config": {"effort": "medium"}}


def test_per_call_thinking_override(monkeypatch):
    monkeypatch.setattr(settings, "ANTHROPIC_THINKING", "between_tools")
    monkeypatch.setattr(settings, "ANTHROPIC_EFFORT", "")
    fake = SimpleNamespace(messages=_FakeMessages())

    llm.create_message(client=fake, thinking="adaptive", max_tokens=10, messages=[])

    assert fake.messages.kwargs["extra_body"] == {"thinking": {"type": "adaptive"}}
