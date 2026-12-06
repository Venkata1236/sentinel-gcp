"""
Unit tests for the checkpointer's explicit serializer allowlist
(persistence/checkpointer.py) — no database, no API calls.

A saved run is only useful if it loads back as the same objects. With an
explicit allowlist LangGraph BLOCKS any type that isn't listed, and a
blocked object comes back as something else instead of raising — so a
missing entry would silently break review/report on reopened runs. These
tests round-trip a state containing every schema type and fail if any
comes back as the wrong type, and confirm the allowlist is really active
(an unlisted model is blocked).
"""
import logging

from pydantic import BaseModel

from sentinel_gcp.persistence.checkpointer import _STATE_TYPES, make_serializer
from sentinel_gcp.schema.compliance import ComplianceFlag, ContradictionFinding, RuleResult
from sentinel_gcp.schema.document_structure import (
    DocumentStructure,
    FigureRegion,
    ParsingCoverage,
    Section,
    TableRegion,
)
from sentinel_gcp.schema.extraction import (
    FieldWithProvenance,
    ProtocolExtraction,
    StudyArm,
    TrialMetadata,
)


def _sample_state() -> dict:
    flag = ComplianceFlag(
        flag_id="RULE-007", source="rule_engine", issue="SUSAR timelines missing", severity="high"
    )
    return {
        "document_structure": DocumentStructure(
            sections=[Section(heading="Safety", section_id="9.6", page_start=40, text="...")],
            tables=[TableRegion(name="Schedule of Events", page_start=24, parsed_rows=[{"a": "b"}])],
            figures=[FigureRegion(page=12, nearby_caption_text="Figure 1")],
            raw_text_by_page={1: "Title page"},
            parsing_coverage=ParsingCoverage(total_pages=74),
        ),
        "extraction": ProtocolExtraction(
            metadata=TrialMetadata(
                trial_identifier=FieldWithProvenance(value="ARCT-165-01", page=1),
                sponsor=FieldWithProvenance(value=None),
            ),
            study_arms=[StudyArm.model_construct(**{k: None for k in StudyArm.model_fields})],
        ),
        "rule_results": [RuleResult(rule_id="RULE-007", passed=False, flag=flag)],
        "agent_2_flags": [
            ComplianceFlag(
                flag_id="AG2-001", source="agent_2", issue="gap", retrieved_chunk_id="c1", llm_certainty=0.8
            )
        ],
        "contradictions": [ContradictionFinding(description="x", check_stage="deep", contradiction_type="hard")],
    }


def test_every_schema_type_round_trips_as_itself(caplog):
    serde = make_serializer()
    original = _sample_state()
    with caplog.at_level(logging.WARNING):
        loaded = serde.loads_typed(serde.dumps_typed(original))

    blocked = [r.getMessage() for r in caplog.records if "Blocked deserialization" in r.getMessage()]
    assert blocked == []
    assert isinstance(loaded["document_structure"], DocumentStructure)
    assert isinstance(loaded["document_structure"].sections[0], Section)
    assert isinstance(loaded["document_structure"].tables[0], TableRegion)
    assert isinstance(loaded["document_structure"].figures[0], FigureRegion)
    assert isinstance(loaded["document_structure"].parsing_coverage, ParsingCoverage)
    assert isinstance(loaded["extraction"], ProtocolExtraction)
    assert isinstance(loaded["extraction"].metadata, TrialMetadata)
    assert isinstance(loaded["extraction"].metadata.trial_identifier, FieldWithProvenance)
    assert loaded["extraction"].metadata.trial_identifier.value == "ARCT-165-01"
    assert isinstance(loaded["rule_results"][0], RuleResult)
    assert isinstance(loaded["rule_results"][0].flag, ComplianceFlag)
    assert isinstance(loaded["agent_2_flags"][0], ComplianceFlag)
    assert isinstance(loaded["contradictions"][0], ContradictionFinding)
    assert loaded == original


def test_allowlist_is_active_unlisted_type_is_blocked(caplog):
    serde = make_serializer()
    with caplog.at_level(logging.WARNING):
        loaded = serde.loads_typed(serde.dumps_typed({"x": _Unlisted(a=1)}))
    assert not isinstance(loaded["x"], _Unlisted)
    assert any("Blocked deserialization" in r.getMessage() for r in caplog.records)


def test_allowlist_covers_every_class_in_the_schema_modules():
    import inspect
    import importlib

    listed = set(_STATE_TYPES)
    for module_name in {m for m, _ in _STATE_TYPES}:
        module = importlib.import_module(module_name)
        for name, obj in inspect.getmembers(module, inspect.isclass):
            if obj.__module__ == module_name and issubclass(obj, BaseModel):
                assert (module_name, name) in listed, f"{module_name}.{name} missing from _STATE_TYPES"


class _Unlisted(BaseModel):
    a: int
