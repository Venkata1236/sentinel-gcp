"""
compliance_check — Node 10 of the Sentinel-GCP pipeline (Agent 2).

REQUIREMENT-BY-REQUIREMENT ASSESSMENT (round 3, 2026-12-06)
Previously the model was asked an open question — "find genuine issues"
— and told that "silence on a topic already means nothing to report".
Measured on claude-sonnet-5-5 against identical input (OEV-125, 17
retrieved passages, adaptive thinking): a grounded finding appeared in
1 of 4 runs; the other 3 skimmed (~350 output tokens) and returned empty
lists. An unchecked requirement was indistinguishable from a satisfied
one — the exact failure this pipeline exists to prevent.

Now the model must return ONE VERDICT FOR EVERY RETRIEVED PASSAGE:
  satisfied       — the extracted data clearly addresses the requirement
  gap             — positive evidence the protocol conflicts with / falls
                    short of the requirement  -> ComplianceFlag (medium/high)
  unclear         — the requirement concerns an in-schema field that is
                    silent or ambiguous in the extraction -> "Verify" note
  not_applicable  — imposes nothing on in-schema protocol content
Code checks coverage: a passage with no verdict (or a malformed one) is
counted as NOT ASSESSED and reported as a warning — never as satisfied.
The full verdict list is kept in state["compliance_coverage"] so the
report can say "17 requirements checked: 14 satisfied, 1 gap, 2 to verify".

Kept from earlier rounds: jurisdiction scoping, the explicit schema-field
list, out-of-schema topic backstop, speculative-language demotion,
citation binding (chunk_id must be one we retrieved; an exact supporting
quote is required), and recording a warning whenever the check cannot
complete.
"""
import logging
import re
import uuid

from anthropic import Anthropic

from sentinel_gcp.llm import create_message, response_text, has_text
from sentinel_gcp.schema.compliance import ComplianceFlag
from sentinel_gcp.graph.state import GraphState
from sentinel_gcp.utils.json_parsing import parse_claude_json
from sentinel_gcp.config import settings

logger = logging.getLogger(__name__)

client = Anthropic(api_key=settings.ANTHROPIC_API_KEY)

MAX_REFUSAL_RETRIES = 2

VERDICTS = ("satisfied", "gap", "unclear", "not_applicable")

# Hedged wording in a GAP's own requirement/reasoning means the model is
# not confident it is a real violation — demote it to a "Verify" note.
_SPECULATIVE_LANGUAGE_PATTERN = re.compile(
    r"\b(may|might|appears?|could|likely|seems?|possibly)\b", re.IGNORECASE
)

# Deterministic backstop for topics the extraction schema never captures
# (prompt-only enforcement failed in earlier real testing). A gap/unclear
# verdict on one of these is converted to not_applicable.
_OUT_OF_SCHEMA_TOPICS = [
    "withdrawal procedure",
    "data monitoring committee",
    "dmc composition",
    "statistical analysis plan",
    "sap detail",
    "gender/age allocation",
    "demographic allocation",
    "blinding/unblinding",
    "informed consent process",
]

EXTRACTED_SCHEMA_FIELDS = """
- trial_identifier, sponsor, phase, ind_number, eudract_number
- study_arms (cohort name, participant count, randomization ratio, population description)
- inclusion_criteria, exclusion_criteria (as lists)
- primary_endpoint, secondary_endpoints
- sae_reporting_timeline
"""


def _build_compliance_system_prompt(jurisdiction: str | None) -> str:
    jurisdiction_label = jurisdiction or "UNDETERMINED"
    return f"""You are performing a ROUTINE REGULATORY COMPLIANCE REVIEW of a \
publicly registered clinical trial protocol, comparing its extracted content against \
publicly available regulatory text (FDA, EMA, ICH-GCP) — standard due-diligence work done \
by regulatory affairs teams before submission.

You are given EXTRACTED PROTOCOL DATA and a numbered set of RETRIEVED CHUNKS of regulation \
text. YOUR TASK IS TO ASSESS EVERY RETRIEVED CHUNK. Return exactly one assessment per chunk_id \
listed — do not skip any, do not invent chunk_ids. Silence is not an option: a chunk you do not \
assess is recorded as "not assessed", which is treated as an incomplete review.

JURISDICTION SCOPE: this protocol's determined jurisdiction is {jurisdiction_label}. The chunks \
were already filtered to {jurisdiction_label}-relevant and ICH-GCP sources. Do not reason about \
another jurisdiction's mechanisms from general knowledge.

THE EXTRACTION SCHEMA ONLY CAPTURES THESE FIELDS:
{EXTRACTED_SCHEMA_FIELDS}
Topics outside these fields (withdrawal procedures, DMC composition, statistical analysis plan \
details, demographic allocation justification, blinding/unblinding procedures, informed consent \
process mechanics, sponsor-internal processes, etc.) cannot be judged from the extracted data — \
use "not_applicable" for those.

VERDICTS — choose exactly one per chunk:
- "satisfied": the chunk states something a protocol must contain or do, it concerns an \
in-schema field, and the extracted data clearly and adequately addresses it.
- "gap": POSITIVE EVIDENCE — the extracted data contains content that conflicts with, is \
internally inconsistent with respect to, or substantively falls short of what the chunk \
requires. Give severity "medium" or "high".
- "unclear": the chunk's requirement concerns an in-schema field, but the extracted data is \
silent, incomplete or ambiguous on the specific point the chunk requires — a human should check \
the full protocol. Not a violation.
- "not_applicable": the chunk imposes nothing on in-schema protocol content (definitions, \
procedural/administrative text, obligations on regulators, out-of-schema topics).

REPORTING-RELATIONSHIP CHECK: Investigator-to-Sponsor and Sponsor-to-Regulatory-Authority \
reporting are DIFFERENT obligations. Compare a timeline only with a chunk governing the same \
parties and step. If a chunk sets a Sponsor-to-Authority obligation and the extracted \
sae_reporting_timeline only covers Investigator-to-Sponsor, the extracted data is silent on the \
chunk's specific point — judge whether that makes it "unclear" (a protocol would be expected to \
address it) or "not_applicable" (a sponsor-internal obligation not expected in the protocol), and \
say which in your reasoning.

EVIDENCE RULES: supporting_quote must be EXACT text copied from that chunk. protocol_evidence must \
quote or closely paraphrase the extracted data (null if the extraction is silent). If you cannot \
quote the chunk text that supports a gap or unclear verdict, use "not_applicable" instead.

Return ONLY a JSON object, no other text:
{{
  "assessments": [
    {{"chunk_id": "...",
      "requirement": "<one sentence: what this chunk requires of a protocol, or 'none'>",
      "finding": "<gap/unclear only: one sentence stating the specific problem in THIS protocol, else null>",
      "verdict": "satisfied" | "gap" | "unclear" | "not_applicable",
      "reasoning": "<one or two sentences>",
      "protocol_evidence": "<quote/paraphrase from extracted data, or null>",
      "supporting_quote": "<exact text from the chunk>",
      "regulation_reference": "<e.g. Regulation (EU) No 536/2014, Article 42(2)>",
      "severity": "medium" | "high" (gap only, else null),
      "impact": "<gap/unclear only, else null>",
      "recommendation": "<gap/unclear only, else null>",
      "llm_certainty": <0.0-1.0>}}
  ]
}}"""


def compliance_check(state: GraphState) -> GraphState:
    extraction = state["extraction"]
    retrieved_chunks = state["retrieved_chunks"]
    jurisdiction = state["jurisdiction"]

    if extraction is None:
        raise ValueError("compliance_check requires a validated ProtocolExtraction")

    if not retrieved_chunks:
        logger.info("compliance_check: no retrieved chunks — skipping")
        state["agent_2_flags"] = []
        state["compliance_coverage"] = _coverage([], [], [])
        return state

    deduped_chunks = _deduplicate_chunks(retrieved_chunks)
    logger.info(f"compliance_check: assessing {len(deduped_chunks)} requirement passage(s), jurisdiction={jurisdiction}")

    context = _build_context(extraction, deduped_chunks)
    system_prompt = _build_compliance_system_prompt(jurisdiction)

    response = None
    for attempt in range(1, MAX_REFUSAL_RETRIES + 2):
        response = create_message(
            client=client,
            thinking=settings.ANTHROPIC_THINKING_COMPLIANCE or None,
            effort=settings.ANTHROPIC_EFFORT_COMPLIANCE or None,
            # One verdict per passage (~150-250 tokens each) plus adaptive
            # thinking. Billed only for tokens actually used.
            max_tokens=16000,
            system=system_prompt,
            messages=[{"role": "user", "content": context}],
        )
        if has_text(response):
            if attempt > 1:
                logger.info(f"compliance_check: succeeded on attempt {attempt}")
            break
        logger.warning(f"compliance_check: attempt {attempt} refused, stop_reason={response.stop_reason}")

    if not has_text(response):
        logger.warning(f"compliance_check: refusal persisted after {MAX_REFUSAL_RETRIES + 1} attempts")
        state["agent_2_flags"] = []
        state["compliance_coverage"] = _coverage(deduped_chunks, [], [c["chunk_id"] for c in deduped_chunks])
        _add_warning(state, "could not complete — Claude refused every attempt. "
                            "Compliance analysis was skipped, not passed.")
        return state

    raw_text = response_text(response)
    stop_reason = getattr(response, "stop_reason", None)
    if stop_reason == "max_tokens":
        logger.warning("compliance_check: response hit max_tokens — output is truncated")
    parsed = parse_claude_json(raw_text, "compliance_check")
    if not isinstance(parsed, dict) or not isinstance(parsed.get("assessments"), list):
        reason = ("the response was cut off at the token limit" if stop_reason == "max_tokens"
                  else "the response was not readable JSON")
        state["agent_2_flags"] = []
        state["compliance_coverage"] = _coverage(deduped_chunks, [], [c["chunk_id"] for c in deduped_chunks])
        _add_warning(state, f"could not complete — {reason}. Compliance analysis was skipped, not passed.")
        logger.info(f"compliance_check: unusable reply: {raw_text[:600]!r}")
        return state

    flags, assessments, not_assessed = _process_assessments(
        parsed["assessments"], deduped_chunks, extraction
    )
    state["agent_2_flags"] = flags
    state["compliance_coverage"] = _coverage(deduped_chunks, assessments, not_assessed)

    if not_assessed:
        _add_warning(state, f"{len(not_assessed)} of {len(deduped_chunks)} requirement passage(s) were not "
                            f"assessed by the model — those requirements were skipped, not passed.")

    cov = state["compliance_coverage"]
    logger.info(
        f"compliance_check: {cov['requirements_checked']} requirement(s) checked — "
        f"{cov['satisfied']} satisfied, {cov['gap']} gap, {cov['unclear']} unclear, "
        f"{cov['not_applicable']} n/a, {cov['not_assessed']} not assessed"
    )
    return state


def _process_assessments(raw_assessments, deduped_chunks, extraction):
    chunk_by_id = {c["chunk_id"]: c for c in deduped_chunks}
    seen: set[str] = set()
    flags: list[ComplianceFlag] = []
    assessments: list[dict] = []

    for raw in raw_assessments:
        if not isinstance(raw, dict):
            continue
        chunk_id = raw.get("chunk_id")
        verdict = raw.get("verdict")
        if chunk_id not in chunk_by_id:
            logger.warning(f"compliance_check: assessment cites unknown chunk_id {chunk_id!r} — ignored")
            continue
        if chunk_id in seen:
            continue  # first verdict per chunk wins
        if verdict not in VERDICTS:
            logger.warning(f"compliance_check: invalid verdict {verdict!r} for {chunk_id} — counted as not assessed")
            continue

        text_for_topic = f"{raw.get('requirement', '')} {raw.get('finding', '')} {raw.get('reasoning', '')}".lower()
        if verdict in ("gap", "unclear") and any(t in text_for_topic for t in _OUT_OF_SCHEMA_TOPICS):
            logger.warning(f"compliance_check: out-of-schema {verdict} on {chunk_id} converted to not_applicable")
            verdict = "not_applicable"

        insufficient = verdict == "unclear"
        if verdict == "gap" and _SPECULATIVE_LANGUAGE_PATTERN.search(raw.get("finding") or ""):
            logger.info(f"compliance_check: hedged gap on {chunk_id} demoted to unclear")
            verdict, insufficient = "unclear", True

        if verdict in ("gap", "unclear"):
            flag = _build_flag(raw, chunk_id, chunk_by_id, extraction, insufficient)
            if flag is None:
                logger.warning(f"compliance_check: {verdict} on {chunk_id} lacked a usable quote — counted as not assessed")
                continue
            flags.append(flag)

        seen.add(chunk_id)
        chunk = chunk_by_id[chunk_id]
        assessments.append({
            "chunk_id": chunk_id,
            "topic": chunk.get("topic"),
            "regulation_source": chunk.get("regulation_source"),
            "section_ref": chunk.get("section_ref"),
            "verdict": verdict,
            "requirement": raw.get("requirement"),
            "finding": raw.get("finding") if verdict in ("gap", "unclear") else None,
            "reasoning": raw.get("reasoning"),
        })

    not_assessed = [cid for cid in chunk_by_id if cid not in seen]
    return flags, assessments, not_assessed


def _build_flag(raw, chunk_id, chunk_by_id, extraction, insufficient: bool) -> ComplianceFlag | None:
    quote = (raw.get("supporting_quote") or "").strip()
    if not quote:
        return None
    # The flag's issue is the PROBLEM FOUND, not the requirement text —
    # evidence_filter's applicability judge evaluates this sentence.
    issue = raw.get("finding") or raw.get("reasoning") or raw.get("requirement") or "Requirement needs review"
    if insufficient:
        issue = f"Verify: {issue}" if not issue.lower().startswith("verify") else issue
    try:
        certainty = float(raw.get("llm_certainty", 0.5))
    except (TypeError, ValueError):
        certainty = 0.5
    try:
        return ComplianceFlag(
            flag_id=f"AGENT2-{uuid.uuid4().hex[:8]}",
            source="agent_2",
            issue=issue,
            evidence=" ".join(x for x in [raw.get("protocol_evidence"), raw.get("reasoning")] if x) or None,
            supporting_quote=quote,
            regulation_reference=raw.get("regulation_reference") or chunk_by_id[chunk_id].get("regulation_source"),
            retrieved_chunk_id=chunk_id,
            impact=raw.get("impact"),
            recommendation=raw.get("recommendation"),
            severity="low" if insufficient else (raw.get("severity") if raw.get("severity") in ("medium", "high") else "medium"),
            llm_certainty=max(0.0, min(1.0, certainty)),
            extraction_confidence=_get_extraction_confidence(extraction),
            retrieval_score=chunk_by_id[chunk_id].get("score"),
            insufficient_evidence=insufficient,
        )
    except Exception as e:
        logger.warning(f"compliance_check: dropped malformed assessment ({e}): {raw}")
        return None


def _coverage(deduped_chunks, assessments, not_assessed) -> dict:
    counts = {v: sum(1 for a in assessments if a["verdict"] == v) for v in VERDICTS}
    return {
        "requirements_checked": len(deduped_chunks),
        **counts,
        "not_assessed": len(not_assessed),
        "not_assessed_chunk_ids": list(not_assessed),
        "assessments": assessments,
    }


def _add_warning(state: GraphState, message: str) -> None:
    """Prefixed with the node name so stage_summaries.py can tell THIS
    node's warnings apart from other nodes' (see its _own_warnings)."""
    state["analysis_warnings"] = state.get("analysis_warnings", []) + [f"compliance_check: {message}"]


def _deduplicate_chunks(chunks: list[dict]) -> list[dict]:
    seen_ids = set()
    deduped = []
    for chunk in chunks:
        if chunk["chunk_id"] not in seen_ids:
            seen_ids.add(chunk["chunk_id"])
            deduped.append(chunk)
    if len(deduped) < len(chunks):
        logger.info(f"compliance_check: deduplicated {len(chunks) - len(deduped)} duplicate chunk(s)")
    return deduped


def _build_context(extraction, retrieved_chunks: list[dict]) -> str:
    chunks_text = "\n\n".join(
        f"[chunk_id: {c['chunk_id']}] (topic: {c['topic']}, source: {c['regulation_source']}, "
        f"section: {c.get('section_ref') or 'unspecified'})\n{c['text']}"
        for c in retrieved_chunks
    )
    return (
        f"EXTRACTED PROTOCOL DATA:\n{extraction.model_dump_json(indent=2)}\n\n"
        f"RETRIEVED CHUNKS ({len(retrieved_chunks)} — assess every one):\n{chunks_text}"
    )


def _get_extraction_confidence(extraction) -> float | None:
    try:
        confidences = [
            f.confidence for f in [extraction.metadata.trial_identifier, extraction.metadata.sponsor]
            if f and f.confidence is not None
        ]
    except AttributeError:
        return None
    return sum(confidences) / len(confidences) if confidences else None
