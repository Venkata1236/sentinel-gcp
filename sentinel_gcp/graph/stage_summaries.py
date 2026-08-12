"""
graph/stage_summaries.py — maps each node's raw state delta (as yielded
by graph.astream(..., stream_mode="updates")) to a short, safe,
human-readable summary for streaming to the frontend.

DELIBERATE SCOPE BOUNDARY: this streams STAGE-LEVEL completion events
only (14 events per full run, one per node) — not sub-stage micro-events
like individual retrieval queries or per-topic reasoning steps. Getting
that level of granularity would require dispatching custom events from
INSIDE each node function (e.g. via LangGraph's adispatch_custom_event),
touching ~10 node files rather than this one. Stage-level streaming is
still a genuine improvement over polling (exact stage transitions in
real time, not an estimated/guessed current stage) — finer granularity
is a reasonable follow-up, not built here.

SAFE BY CONSTRUCTION: only returns short structured summaries (counts,
pass/fail, extracted identifiers) — never raw LLM output, chain-of-
thought, or full finding text. That level of detail is available via
GET /review/{run_id} once paused, or GET /report/{run_id} once complete.
"""

STAGE_META = {
    "parse_pdf":                 (1,  "Parse PDF"),
    "extract_discovery":         (2,  "Discovery"),
    "extract_fill":              (3,  "Structured Extraction"),
    "validate_schema":           (4,  "Schema Validation"),
    "contradiction_check":       (5,  "Contradiction Check (early)"),
    "determine_jurisdiction":    (6,  "Jurisdiction"),
    "rule_engine":                (7,  "Rule Engine"),
    "retrieve":                  (8,  "Regulatory Retrieval"),
    "compliance_check":          (9,  "Compliance Analysis"),
    "evidence_filter":           (10, "Evidence Verification"),
    "deep_contradiction_check":  (11, "Deep Contradiction Check"),
    "human_review_gate":         (12, "Human Review"),
    "record_feedback":           (13, "Record Feedback"),
    "generate_report":           (14, "Report Generation"),
}


def summarize_node_output(node_name: str, update: dict) -> str:
    if node_name == "parse_pdf":
        ds = update.get("document_structure")
        if ds:
            return f"{ds.parsing_coverage.total_pages} pages, {len(ds.sections)} sections, {len(ds.tables)} tables"
        return "parsed"

    if node_name == "extract_discovery":
        return "label discovery complete"

    if node_name == "extract_fill":
        ext = update.get("extraction")
        # extraction is a RAW DICT here — extract_fill parses JSON directly
        # into a dict; validate_schema (the NEXT node) is what converts it
        # into a validated ProtocolExtraction object with attribute access.
        # Confirmed via real testing: assuming ext.metadata.trial_identifier
        # worked here crashed the whole run with AttributeError the first
        # time this code path actually ran end-to-end.
        if isinstance(ext, dict):
            trial_id = (ext.get("metadata") or {}).get("trial_identifier", {})
            if isinstance(trial_id, dict):
                trial_id = trial_id.get("value")
            return f"extracted — trial {trial_id}" if trial_id else "extraction attempted"
        return "extraction attempted"

    if node_name == "validate_schema":
        errs = update.get("extraction_errors")
        return "PASSED" if not errs else f"FAILED — {len(errs)} error(s)"

    if node_name == "contradiction_check":
        warnings = update.get("analysis_warnings")
        if warnings:
            return "COULD NOT COMPLETE — Claude refused every attempt"
        findings = update.get("early_contradiction_findings", [])
        return f"{len(findings)} inconsistenc{'y' if len(findings) == 1 else 'ies'} found"

    if node_name == "determine_jurisdiction":
        return f"jurisdiction: {update.get('jurisdiction', 'unknown')}"

    if node_name == "rule_engine":
        results = update.get("rule_results", [])
        passed = len([r for r in results if r.passed])
        return f"{passed}/{len(results)} rule(s) passed"

    if node_name == "retrieve":
        chunks = update.get("retrieved_chunks", [])
        return f"{len(chunks)} chunk(s) retrieved"

    if node_name == "compliance_check":
        warnings = update.get("analysis_warnings")
        if warnings:
            return "COULD NOT COMPLETE — Claude refused every attempt"
        flags = update.get("agent_2_flags", [])
        findings = [f for f in flags if not f.insufficient_evidence]
        notes = [f for f in flags if f.insufficient_evidence]
        return f"{len(findings)} finding(s), {len(notes)} note(s)"

    if node_name == "evidence_filter":
        flags = update.get("agent_2_flags", [])
        dropped = update.get("evidence_filter_dropped", [])
        return f"{len(flags)} passed, {len(dropped)} dropped"

    if node_name == "deep_contradiction_check":
        findings = update.get("deep_contradiction_findings", [])
        return f"{len(findings)} unresolved contradiction(s)"

    if node_name == "human_review_gate":
        return "paused — awaiting human review"

    if node_name == "record_feedback":
        decisions = update.get("human_decisions", [])
        return f"{len(decisions)} decision(s) recorded"

    if node_name == "generate_report":
        return "report generated"

    return "completed"