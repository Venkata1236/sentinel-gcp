"""
Shared JSON-parsing helper for Claude API responses. Models sometimes
wrap JSON output in markdown code fences (```json ... ```) despite
explicit prompt instructions not to — confirmed via real testing
(OEV-125 extract_fill run). Centralized here so every node that parses
a JSON response from Claude gets this fix once, not five separate
copy-pasted implementations.
"""
import json
import logging

logger = logging.getLogger(__name__)


def parse_claude_json(raw_text: str, node_name: str) -> dict | list | None:
    """Strips markdown code fences if present, then parses JSON.
    Returns None on failure (never raises) — callers already handle
    None as 'extraction/response failed, route accordingly' per the
    honesty-over-guessing principle used throughout this pipeline."""
    text = raw_text.strip()
    if text.startswith("```"):
        text = text.split("```")[1]
        if text.startswith("json"):
            text = text[4:]
        text = text.strip()

    try:
        return json.loads(text)
    except json.JSONDecodeError:
        pass

    # Fallback: the model added a sentence before/after the JSON (seen with
    # newer models even when told "return ONLY JSON"). Take the outermost
    # {...} or [...] span and try that. Still returns None — never guesses —
    # if that span isn't valid JSON either.
    for open_ch, close_ch in (("{", "}"), ("[", "]")):
        start, end = text.find(open_ch), text.rfind(close_ch)
        if start != -1 and end > start:
            try:
                parsed = json.loads(text[start : end + 1])
                logger.info(f"{node_name}: recovered JSON from surrounding prose")
                return parsed
            except json.JSONDecodeError:
                continue

    logger.warning(f"{node_name}: model did not return valid JSON, got: {text[:300]}")
    return None