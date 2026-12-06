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


def _own_warnings(node_name: str, update: dict) -> list[str]:
    """Warnings written BY this node. Nodes return the full state, so
    update["analysis_warnings"] also carries earlier nodes' warnings —
    checking it wholesale made one node's failure mark every later node
    as "could not complete". Nodes prefix their warnings with their name."""
    return [w for w in update.get("analysis_warnings", []) or [] if w.startswith(f"{node_name}:")]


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
        # extraction is a RAW DICT during live streaming (extract_fill's
        # own delta, before validate_schema runs) but a VALIDATED
        # ProtocolExtraction OBJECT when reconstructing history from a
        # full merged/checkpointed state (validate_schema has already
        # overwritten it by then) — both cases need handling here, or
        # history reconstruction silently loses the trial identifier.
        if isinstance(ext, dict):
            trial_id = (ext.get("metadata") or {}).get("trial_identifier", {})
            if isinstance(trial_id, dict):
                trial_id = trial_id.get("value")
            return f"extracted — trial {trial_id}" if trial_id else "extraction attempted"
        if ext is not None:
            try:
                return f"extracted — trial {ext.metadata.trial_identifier.value}"
            except AttributeError:
                pass
        return "extraction attempted"

    if node_name == "validate_schema":
        errs = update.get("extraction_errors")
        return "PASSED" if not errs else f"FAILED — {len(errs)} error(s)"

    if node_name == "contradiction_check":
        own = _own_warnings(node_name, update)
        if own:
            return "COULD NOT COMPLETE — " + own[-1].split("could not complete — ", 1)[-1].split(".")[0]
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
        own = _own_warnings(node_name, update)
        if own:
            return "COULD NOT COMPLETE — " + own[-1].split("could not complete — ", 1)[-1].split(".")[0]
        cov = update.get("compliance_coverage")
        if cov and cov.get("requirements_checked"):
            return (f"{cov['requirements_checked']} requirement(s) checked: {cov.get('satisfied', 0)} satisfied, "
                    f"{cov.get('gap', 0)} gap, {cov.get('unclear', 0)} to verify, {cov.get('not_applicable', 0)} n/a")
        flags = update.get("agent_2_flags", [])
        findings = [f for f in flags if not f.insufficient_evidence]
        notes = [f for f in flags if f.insufficient_evidence]
        return f"{len(findings)} finding(s), {len(notes)} note(s)"

    if node_name == "evidence_filter":
        flags = update.get("agent_2_flags", [])
        dropped = update.get("evidence_filter_dropped", [])
        return f"{len(flags)} passed, {len(dropped)} dropped"

    if node_name == "deep_contradiction_check":
        own = _own_warnings(node_name, update)
        if own:
            return "COULD NOT COMPLETE — " + own[-1].split("could not complete — ", 1)[-1].split(".")[0]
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


def build_stage_history(state: dict, up_to_stage: int = 14) -> dict:
    """Reconstructs the same {stage_num: {label, summary}} shape the live
    SSE stream produces per node — but from a full checkpointed state
    snapshot instead of a per-node delta. Used by GET /review/{run_id}
    and GET /report/{run_id} so a client that LOADS an existing run
    (rather than watching it live from upload) can still populate a
    complete pipeline ledger, instead of showing every stage as blank
    just because no live stream_completed events were ever received for
    it. summarize_node_output works unchanged against the full state,
    since it's a superset of any single node's own delta — every key a
    node's summary reads is still present (see extract_fill's branch
    above for the one case that needed handling for both forms).
    up_to_stage bounds how far to reconstruct: 12 for a PAUSED run
    (record_feedback/generate_report haven't run yet), 14 for COMPLETED.
    """
    history = {}
    for node_name, (stage_num, label) in STAGE_META.items():
        if stage_num > up_to_stage:
            continue
        history[stage_num] = {"label": label, "summary": summarize_node_output(node_name, state)}
    return history