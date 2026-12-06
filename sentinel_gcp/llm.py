"""
llm.py — the single place every pipeline node talks to Claude through.

WHY THIS EXISTS: claude-sonnet-4-5 was retired on 2026-11-30 and every
node had the model name hard-coded, so the whole pipeline failed at
once. The replacement, claude-sonnet-5-5, also changed two behaviours
that a plain model-name swap would have broken silently:

  1. Thinking runs by default. A response can now START with `thinking`
     blocks, so the old `response.content[0].text` reads a thinking
     block (empty text / AttributeError), not the answer.
  2. `max_tokens` covers thinking + text, so a response can hit
     max_tokens before writing any text at all.

The old refusal check — `if response.content:` — is also no longer a
reliable "did we get an answer" test once thinking blocks can be
present, so callers use response_text() / has_text() instead.

Model, thinking mode and effort all come from config (env vars), so a
future model change is a .env edit, not a 7-file code change.

Both `thinking` and `output_config` are sent via `extra_body` so this
works regardless of whether the installed anthropic SDK version knows
those parameter names yet.
"""
from sentinel_gcp.config import settings


def create_message(client, thinking: str | None = None, effort: str | None = None, **kwargs):
    """Drop-in replacement for client.messages.create(...). Callers pass
    everything except `model`, which comes from settings. `thinking`
    overrides ANTHROPIC_THINKING for this one call (e.g. compliance_check,
    the pipeline's one genuine judgment step, can run with "adaptive")."""
    extra_body = dict(kwargs.pop("extra_body", None) or {})

    thinking_mode = thinking or settings.ANTHROPIC_THINKING
    if thinking_mode:
        extra_body.setdefault("thinking", {"type": thinking_mode})
    effort_level = effort or settings.ANTHROPIC_EFFORT
    if effort_level:
        extra_body.setdefault("output_config", {"effort": effort_level})

    return client.messages.create(
        model=settings.ANTHROPIC_MODEL,
        extra_body=extra_body or None,
        **kwargs,
    )


def response_text(response) -> str:
    """Concatenates every `text` block, skipping thinking (and any other
    non-text) blocks. Returns "" when there is no text — which is exactly
    the case the refusal-retry logic needs to detect."""
    if response is None or not getattr(response, "content", None):
        return ""
    return "".join(
        getattr(block, "text", "") or ""
        for block in response.content
        if getattr(block, "type", None) == "text"
    )


def has_text(response) -> bool:
    return bool(response_text(response).strip())
