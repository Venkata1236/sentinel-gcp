"""Requirement-by-requirement compliance assessment: every retrieved passage
gets a verdict, gaps/unclear become flags only with an exact quote, and a
passage without a verdict is reported as NOT ASSESSED — never as satisfied.
Fake model replies — no network, no API cost."""
import json
from types import SimpleNamespace

import pytest

from sentinel_gcp.graph import stage_summaries
from sentinel_gcp.graph.nodes import compliance_check as cc
from sentinel_gcp.graph.nodes import evidence_filter as ef

CHUNKS = [
    {"chunk_id": "c1", "topic": "eligibility", "regulation_source": "Regulation (EU) No 536/2014",
     "section_ref": "Annex I", "text": "a description of the treatments which are permitted or not permitted", "score": 0.5},
    {"chunk_id": "c2", "topic": "sponsor_safety_reporting", "regulation_source": "Regulation (EU) No 536/2014",
     "section_ref": "Art. 42", "text": "SUSARs: fatal within 7 days", "score": 0.39},
    {"chunk_id": "c3", "topic": "endpoints", "regulation_source": "ICH E6(R3) GCP",
     "section_ref": "Glossary", "text": "Serious adverse event means", "score": 0.2},
]


def _a(chunk_id, verdict, **kw):
    base = {"chunk_id": chunk_id, "verdict": verdict, "requirement": "Protocol must X.", "reasoning": "Because Y.",
            "supporting_quote": "exact text", "llm_certainty": 0.8}
    base.update(kw)
    return base


def _run(monkeypatch, assessments):
    reply = json.dumps({"assessments": assessments})
    monkeypatch.setattr(cc, "create_message",
                        lambda **kw: SimpleNamespace(content=[SimpleNamespace(type="text", text=reply)], stop_reason="end_turn"))
    monkeypatch.setattr(cc, "_build_context", lambda e, c: "ctx")
    state = {"extraction": object(), "retrieved_chunks": [dict(c) for c in CHUNKS], "jurisdiction": "EMA", "analysis_warnings": []}
    return cc.compliance_check(state)


def test_full_coverage_counts_and_flags(monkeypatch):
    state = _run(monkeypatch, [
        _a("c1", "gap", finding="Anti-histamine exclusion criterion is internally contradictory.", severity="medium"),
        _a("c2", "unclear", finding="Sponsor-to-authority SUSAR timeline not stated."),
        _a("c3", "not_applicable", supporting_quote=""),
    ])
    cov = state["compliance_coverage"]
    assert (cov["requirements_checked"], cov["gap"], cov["unclear"], cov["not_applicable"], cov["not_assessed"]) == (3, 1, 1, 1, 0)
    gaps = [f for f in state["agent_2_flags"] if not f.insufficient_evidence]
    notes = [f for f in state["agent_2_flags"] if f.insufficient_evidence]
    assert len(gaps) == 1 and gaps[0].issue.startswith("Anti-histamine") and gaps[0].severity == "medium"
    assert len(notes) == 1 and notes[0].severity == "low" and notes[0].issue.startswith("Verify:")
    assert state["analysis_warnings"] == []
    assert stage_summaries.summarize_node_output("compliance_check", state).startswith("3 requirement(s) checked: 0 satisfied, 1 gap, 1 to verify")


def test_missing_verdict_is_not_assessed_and_warned(monkeypatch):
    state = _run(monkeypatch, [_a("c1", "satisfied"), _a("c2", "satisfied")])  # c3 skipped by the model
    cov = state["compliance_coverage"]
    assert cov["satisfied"] == 2 and cov["not_assessed"] == 1 and cov["not_assessed_chunk_ids"] == ["c3"]
    assert "1 of 3 requirement passage(s) were not assessed" in state["analysis_warnings"][-1]


def test_gap_without_quote_counts_as_not_assessed(monkeypatch):
    state = _run(monkeypatch, [_a("c1", "gap", supporting_quote="", finding="x"), _a("c2", "satisfied"), _a("c3", "satisfied")])
    assert state["agent_2_flags"] == []
    assert state["compliance_coverage"]["not_assessed"] == 1


def test_hedged_gap_is_demoted_to_verify(monkeypatch):
    state = _run(monkeypatch, [_a("c1", "gap", finding="The criterion may be unclear.", severity="high"),
                               _a("c2", "satisfied"), _a("c3", "satisfied")])
    (flag,) = state["agent_2_flags"]
    assert flag.insufficient_evidence and flag.severity == "low"
    assert state["compliance_coverage"]["unclear"] == 1 and state["compliance_coverage"]["gap"] == 0


def test_out_of_schema_gap_becomes_not_applicable(monkeypatch):
    state = _run(monkeypatch, [_a("c1", "gap", finding="Informed consent process mechanics are missing."),
                               _a("c2", "satisfied"), _a("c3", "satisfied")])
    assert state["agent_2_flags"] == []
    assert state["compliance_coverage"]["not_applicable"] == 1


def test_unknown_chunk_and_invalid_verdict_ignored(monkeypatch):
    state = _run(monkeypatch, [_a("zzz", "gap", finding="x"), _a("c1", "maybe"), _a("c2", "satisfied"), _a("c3", "satisfied")])
    assert state["agent_2_flags"] == []
    assert state["compliance_coverage"]["not_assessed_chunk_ids"] == ["c1"]


def test_evidence_filter_rejection_updates_coverage(monkeypatch):
    state = _run(monkeypatch, [_a("c1", "gap", finding="Contradictory criterion.", severity="medium"),
                               _a("c2", "satisfied"), _a("c3", "satisfied")])
    monkeypatch.setattr(ef, "evaluate_groundedness",
                        lambda flag, text: SimpleNamespace(grounded=False, reasoning="quote not in chunk"))
    state["extraction"] = object()
    state = ef.evidence_filter(state)
    cov = state["compliance_coverage"]
    assert state["agent_2_flags"] == []
    assert cov["gap"] == 0 and cov["rejected_by_verification"] == 1
    assert any(a["verdict"] == "rejected_by_verification" for a in cov["assessments"])


def test_evidence_judges_use_the_configured_model(monkeypatch):
    """Regression: both judges hard-coded the retired claude-sonnet-4-5, which
    would have crashed the first run that produced a real gap."""
    from eval.evaluators import applicability, groundedness
    from sentinel_gcp.config import settings
    from sentinel_gcp.schema.compliance import ComplianceFlag

    sent = []

    class FakeMessages:
        def create(self, **kw):
            sent.append(kw["model"])
            text = '{"grounded": true, "applicable": true, "confidence": 0.9, "reasoning": "ok"}'
            return SimpleNamespace(content=[SimpleNamespace(type="thinking", thinking=""),
                                            SimpleNamespace(type="text", text=text)], stop_reason="end_turn")

    fake = SimpleNamespace(messages=FakeMessages())
    monkeypatch.setattr(groundedness, "client", fake)
    monkeypatch.setattr(applicability, "client", fake)
    flag = ComplianceFlag(flag_id="A1", source="agent_2", issue="x", supporting_quote="q",
                          retrieved_chunk_id="c1", llm_certainty=0.8)
    extraction = SimpleNamespace(model_dump_json=lambda **kw: "{}")

    assert groundedness.evaluate_groundedness(flag, "chunk text").grounded is True
    assert applicability.evaluate_applicability(flag, extraction).applicable is True
    assert sent == [settings.ANTHROPIC_MODEL, settings.ANTHROPIC_MODEL]
