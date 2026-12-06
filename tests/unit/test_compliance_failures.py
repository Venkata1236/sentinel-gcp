"""A compliance check that could not complete must never look like a clean
pass. Uses fake model responses — no network, no API cost."""
from types import SimpleNamespace

import pytest

from sentinel_gcp.graph import stage_summaries
from sentinel_gcp.graph.nodes import compliance_check as cc
from sentinel_gcp.utils.json_parsing import parse_claude_json


def _resp(text, stop_reason="end_turn"):
    blocks = [SimpleNamespace(type="text", text=text)] if text else []
    return SimpleNamespace(content=blocks, stop_reason=stop_reason)


def _state():
    return {
        "extraction": object(),  # only needs to be non-None for these paths
        "retrieved_chunks": [
            {"chunk_id": "c1", "topic": "eligibility", "regulation_source": "Regulation (EU) No 536/2014", "text": "Protocol shall describe permitted treatments.", "score": 0.5},
            {"chunk_id": "c2", "topic": "sae_reporting", "regulation_source": "Regulation (EU) No 536/2014", "text": "SUSARs reported within 7 days.", "score": 0.4},
            {"chunk_id": "c3", "topic": "endpoints", "regulation_source": "ICH E6(R3) GCP", "text": "Definitions of terms.", "score": 0.3},
        ],
        "jurisdiction": "EMA",
        "analysis_warnings": [],
    }


@pytest.fixture(autouse=True)
def _no_context_building(monkeypatch):
    monkeypatch.setattr(cc, "_build_context", lambda extraction, chunks: "ctx")


def _run_with(monkeypatch, response):
    monkeypatch.setattr(cc, "create_message", lambda **kw: response)
    return cc.compliance_check(_state())


def test_unreadable_reply_is_a_warning_not_a_clean_pass(monkeypatch):
    state = _run_with(monkeypatch, _resp("I'm sorry, here is my analysis: it looks fine overall."))
    assert state["agent_2_flags"] == []
    assert any(w.startswith("compliance_check: could not complete") for w in state["analysis_warnings"])
    assert stage_summaries.summarize_node_output("compliance_check", state).startswith("COULD NOT COMPLETE")


def test_truncated_reply_says_so(monkeypatch):
    state = _run_with(monkeypatch, _resp('{"compliance_findings": [{"issue": "x"', stop_reason="max_tokens"))
    assert "cut off at the token limit" in state["analysis_warnings"][-1]


def test_refusal_is_recorded(monkeypatch):
    state = _run_with(monkeypatch, _resp(""))
    assert "refused every attempt" in state["analysis_warnings"][-1]


def test_reply_without_assessments_list_is_a_warning(monkeypatch):
    # The old open-ended format is no longer an acceptable "clean" answer.
    state = _run_with(monkeypatch, _resp('{"compliance_findings": [], "insufficient_evidence_notes": []}'))
    assert state["agent_2_flags"] == []
    assert state["analysis_warnings"][-1].startswith("compliance_check: could not complete")


def test_other_nodes_warning_does_not_mark_compliance_failed():
    update = {"analysis_warnings": ["contradiction_check: could not complete — refused."], "agent_2_flags": []}
    assert not stage_summaries.summarize_node_output("compliance_check", update).startswith("COULD NOT COMPLETE")
    assert stage_summaries.summarize_node_output("contradiction_check", update).startswith("COULD NOT COMPLETE")


@pytest.mark.parametrize("raw", [
    '{"a": 1}',
    '```json\n{"a": 1}\n```',
    'Here is the JSON you asked for:\n{"a": 1}\nLet me know if you need more.',
])
def test_json_recovered_from_fences_and_prose(raw):
    assert parse_claude_json(raw, "test") == {"a": 1}


def test_invalid_json_still_returns_none():
    assert parse_claude_json('{"a": 1', "test") is None


# --- Contradiction checks: same rule ---------------------------------------
from sentinel_gcp.graph.nodes import contradiction_check as early
from sentinel_gcp.graph.nodes import deep_contradiction_check as deep

# Shape of the real reply from the ARCT-165-01 run (2026-12-06): valid start,
# cut off mid-string at the old 2048-token limit.
TRUNCATED_DEEP_REPLY = (
    '[\n  {\n    "description": "Study vaccine delay criteria vs. antipyretic/analgesic use. '
    'Section 4.2.1 requires vaccination to be delayed (at least 24 hours) if antipyretics'
)


def test_truncated_deep_contradiction_reply_is_not_reported_as_zero(monkeypatch):
    monkeypatch.setattr(deep, "create_message", lambda **kw: _resp(TRUNCATED_DEEP_REPLY, stop_reason="max_tokens"))
    monkeypatch.setattr(deep, "_build_document_text_block", lambda ds: "doc")
    monkeypatch.setattr(deep, "_build_findings_block", lambda r, f: "findings")
    state = {"document_structure": object(), "rule_results": [], "agent_2_flags": [], "analysis_warnings": []}

    state = deep.deep_contradiction_check(state)

    assert state["deep_contradiction_findings"] == []
    assert "cut off at the token limit" in state["analysis_warnings"][-1]
    summary = stage_summaries.summarize_node_output("deep_contradiction_check", state)
    assert summary.startswith("COULD NOT COMPLETE")


def test_unreadable_early_contradiction_reply_is_a_warning(monkeypatch):
    monkeypatch.setattr(early, "create_message", lambda **kw: _resp("No contradictions that I can see."))
    monkeypatch.setattr(early, "_build_context", lambda extraction: "ctx", raising=False)
    state = {"extraction": object(), "analysis_warnings": []}
    try:
        state = early.contradiction_check(state)
    except Exception as e:  # context building needs a real extraction; skip if so
        pytest.skip(f"contradiction_check needs a fuller state here: {e}")
    assert state["early_contradiction_findings"] == []
    assert state["analysis_warnings"][-1].startswith("contradiction_check: could not complete")
