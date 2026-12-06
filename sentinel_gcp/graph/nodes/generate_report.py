"""
generate_report — Node 14 of the Sentinel-GCP pipeline (final node).

Deterministic (no LLM call). Assembles everything accumulated across the
whole run into the final report, writing it into state['final_report'] —
the SINGLE place this report gets computed. api/routes/report.py reads
this field directly rather than reconstructing its own copy, eliminating
the report-duplication gap found during review.
"""
import logging
from datetime import datetime, timezone

from sentinel_gcp.confidence.scoring import compute_confidence
from sentinel_gcp.graph.state import GraphState

logger = logging.getLogger(__name__)


def generate_report(state: GraphState) -> GraphState:
    extraction = state["extraction"]
    rule_results = state["rule_results"]
    agent_2_flags = state["agent_2_flags"]
    evidence_filter_dropped = state["evidence_filter_dropped"]
    early_findings = state["early_contradiction_findings"]
    deep_findings = state["deep_contradiction_findings"]
    human_decisions = state["human_decisions"]

    rule_flags_only = [r.flag for r in rule_results if not r.passed]
    all_flags = rule_flags_only + agent_2_flags

    for flag in all_flags:
        flag.final_confidence = compute_confidence(flag)

    # Sorted for the report so a reviewer sees the highest-severity items
    # first — real findings (high/medium/low) ahead of insufficient-evidence
    # notes, which aren't violations and shouldn't compete for top billing
    # regardless of the forced "low" severity they carry.
    _SEVERITY_RANK = {"high": 0, "medium": 1, "low": 2}
    sorted_flags = sorted(
        all_flags,
        key=lambda f: (f.insufficient_evidence, _SEVERITY_RANK.get(f.severity, 99)),
    )

    decisions_by_flag = {d["flag_id"]: d for d in human_decisions}

    report = {
        "run_id": state["run_id"],
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "trial_identifier": extraction.metadata.trial_identifier.value if extraction else None,
        "phase": extraction.metadata.phase_raw if extraction else None,
        "jurisdiction": state["jurisdiction"],
        "sponsor": extraction.metadata.sponsor.value if extraction else None,
        "retry_count": state["retry_count"],
        # Placed near the top, not buried at the end — a reviewer who
        # only reads the first few fields should not be able to miss
        # that a check was skipped due to refusal rather than passed.
        "analysis_warnings": state.get("analysis_warnings", []),
        "rule_engine_summary": {
            "checks_run": len(rule_results),
            "checks_passed": len([r for r in rule_results if r.passed]),
            "flags_raised": len(rule_flags_only),
            "passed_rule_ids": [r.rule_id for r in rule_results if r.passed],
        },
        "compliance_coverage": state.get("compliance_coverage"),
        "agent_2_summary": {
            "flags_raised": len(agent_2_flags),
            "dropped_by_evidence_filter": len(evidence_filter_dropped),
        },
        "contradiction_summary": {
            "early_check_findings": len(early_findings),
            "deep_check_findings": len(deep_findings),
        },
        "flags": [
            {
                **flag.model_dump(),
                "human_decision": decisions_by_flag.get(flag.flag_id, {}).get("decision", "not_reviewed"),
            }
            for flag in sorted_flags
        ],
        "evidence_filter_dropped": evidence_filter_dropped,
        "contradictions": [f.model_dump() for f in early_findings + deep_findings],
    }

    state["final_report"] = report
    state["status"] = "complete"
    logger.info(
        f"generate_report: COMPLETE — {report['trial_identifier']}, "
        f"{len(all_flags)} total flag(s) written to state['final_report']"
    )
    return state