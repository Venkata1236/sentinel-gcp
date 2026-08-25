# Sentinel-GCP — Architecture

This document explains how Sentinel-GCP is built and why. For the rationale behind individual decisions in more depth, see the ADRs in `docs/adr/`.

---

## 1. What the system does

Sentinel-GCP takes a clinical trial protocol (PDF) and produces a compliance report: a set of findings, each traceable to a specific regulation and a specific piece of the source document, reviewed and confirmed by a human before it's considered final. It does not auto-approve or auto-reject a protocol — its role is to do the mechanical first pass of a review that a regulatory affairs specialist would otherwise do entirely by hand, and to surface exactly what needs human judgment.

## 2. Why a pipeline, not one large LLM call

Compliance review isn't one task — it's a sequence of distinct judgments: what does the document actually say, is it internally consistent, which regulatory framework applies, what do the rules require, and does the content hold up against that. Collapsing this into a single prompt produces shallow, unauditable results, and makes it impossible to tell *why* a given finding was raised. Sentinel-GCP instead runs 14 discrete stages as a LangGraph state graph, each with one narrow responsibility, so every stage's output is independently inspectable and the whole run is auditable end to end.

## 3. The pipeline, stage by stage

```
1.  Parse PDF                Docling (layout + table + figure aware), PyMuPDF fallback,
                              OCR fallback for scanned pages
2.  Discovery                Identifies how THIS protocol labels its own trial identifier
                              (sponsors use inconsistent field names — see ADR 001)
3.  Structured Extraction    Fills a validated schema (ProtocolExtraction) using the
                              labels discovered in stage 2
4.  Schema Validation        Confirms the extraction is complete and well-formed;
                              retries once on failure, then escalates to human review
5.  Contradiction Check      Early, cheap self-consistency pass over the extracted data
6.  Jurisdiction Detection   FDA / EMA / ICH-only / unknown, from IND and EudraCT
                              identifiers present in the extraction
7.  Rule Engine              Deterministic checks — plain Python, no LLM (see ADR 004)
8.  Regulatory Retrieval     Jurisdiction-scoped vector search over the ICH/FDA/EMA
                              corpus in Pinecone, per-topic (SAE reporting, eligibility,
                              amendments, endpoints)
9.  Compliance Analysis      LLM reasons over the protocol's content against retrieved
                              regulatory text; every finding must cite a specific
                              retrieved chunk and a specific quote from the source
10. Evidence Verification    Drops any finding not clearly grounded in both the source
                              document and the retrieved regulation (groundedness +
                              applicability checks)
11. Deep Contradiction Check A second, more thorough pass with full document context,
                              catching a different error class than stage 5 (see ADR 003)
12. Human Review             The pipeline ALWAYS pauses here, even with zero findings —
                              see Section 6
13. Record Feedback          Captures the reviewer's decisions on each flag
14. Report Generation        Produces the final report
```

## 4. State and persistence

The entire pipeline is a single `GraphState` object (a `TypedDict`) that flows through all 14 nodes, each node reading what it needs and writing its own output back into the same object. State is checkpointed to Postgres after every node via LangGraph's `AsyncPostgresSaver` — this is what makes stage 12's pause a real pause rather than a blocking wait: the process can restart entirely (a deploy, a crash, a server reboot) and a paused run resumes exactly where it left off, because the state was never held only in memory.

`analysis_warnings` is a general-purpose field on `GraphState` that any node can append to when it can't complete its check (most commonly: the LLM refused every retry attempt). This exists specifically so an incomplete check is never indistinguishable from a completed one that found nothing — see Section 7.

## 5. Data schemas

- **`ProtocolExtraction`** — the structured representation of the protocol itself (trial identifier, sponsor, phase, endpoints, eligibility criteria, SAE reporting timeline, etc.), produced by stage 3 and validated by stage 4.
- **`ComplianceFlag`** — every finding, whether from the deterministic rule engine or the LLM, is one of these. Fields include `regulation_reference`, `retrieved_chunk_id`, and `supporting_quote` — a flag is structurally incomplete without a citation, which is what makes "the AI can't show its work, the flag gets dropped" an enforced property of the schema, not a prompt instruction that could be ignored.
- **`ContradictionFinding`** — output of stages 5 and 11, classified as `hard` / `possible` / `editorial`, with severity derived from that classification rather than defaulting to a fixed value.
- **`RuleResult`** — output of the deterministic rule engine (stage 7): a rule ID, pass/fail, and the flag it raises if it fails.

## 6. Why human review is never skipped

Stage 12 pauses unconditionally, regardless of how many findings the prior 11 stages produced — including zero. This was a deliberate decision, confirmed explicitly during development: for a tool supporting regulatory compliance decisions, nothing should ever be marked "reviewed" without an actual person confirming it, no matter how clean the automated pass looked. A system that auto-completes on a clean result creates exactly the kind of unreviewed automation this tool exists to avoid.

## 7. Why an incomplete check is never allowed to look like a passed one

Claude occasionally refuses a request outright (a real, observed behavior during development, not a hypothetical). Early versions of `compliance_check` and `contradiction_check` treated a persistent refusal after retries identically to "checked thoroughly, found nothing" — both produced an empty findings list, with no way for a report reader to tell the difference. This is fixed by having both nodes append a specific, human-readable entry to `analysis_warnings` on persistent refusal, and by `generate_report` surfacing those warnings prominently near the top of the report — before a reader would ever reach the findings section — rather than letting them arrive at "0 findings" and simply assume the check succeeded.

## 8. Retrieval architecture

Regulatory source material (ICH-GCP, FDA eCFR, EU CTR) is chunked section-aware and embedded into Pinecone ahead of time (`ingestion/`), tagged by jurisdiction. At query time, stage 8 issues separate topic-specific queries (SAE reporting, eligibility, protocol amendments, endpoints) rather than one broad query, and filters results to the jurisdiction determined in stage 6 — an `unknown`-jurisdiction protocol is scoped to jurisdiction-agnostic ICH content only, never silently defaulting to FDA or EMA-specific material it hasn't been confirmed to fall under.

## 9. Deployment architecture

Single AWS EC2 instance, Ubuntu, Python 3.11 in a dedicated virtual environment (not the system Python — see the compatibility note below), running as a `systemd` service for automatic restart and persistence beyond any SSH session. Postgres (via Supabase) and Pinecone are both external managed services, not self-hosted.

**Two real, non-obvious dependencies below the Python layer, required on any fresh Linux server:**
- `libgl1` — OpenGL, required by Docling's table-detection model (`opencv`'s import chain needs it even for headless/CPU-only use)
- `tesseract-ocr` — the actual OCR binary `pytesseract` wraps; without it, scanned-page handling silently falls back to a much lower-quality parser rather than failing loudly

**A specific `systemd` gotcha worth documenting:** setting `Environment="PATH=..."` in a service file *replaces* the process's PATH entirely rather than extending it. A service file that sets this to only the venv's `bin` directory will make system binaries like `tesseract` invisible to the running service even though they're correctly installed and visible in an interactive SSH session — the fix is including the standard system directories (`/usr/bin`, `/usr/local/bin`, etc.) alongside the venv path, not just the venv path alone.

## 10. Deterministic vs. LLM reasoning — where the line is drawn

Anything that's a mechanical presence/absence question — is an IND number present, is a SAE reporting timeline extracted at all — runs as plain Python in the rule engine (stage 7), with zero LLM involvement and zero hallucination risk. The LLM (stage 9) is reserved for judgment calls that genuinely require reading comprehension against regulatory text — for example, recognizing that a protocol's stated SAE timeline covers only the Investigator-to-Sponsor obligation and doesn't address the separate Sponsor-to-Regulatory-Authority timeline a cited regulation also requires. See ADR 004 for the full rationale.

---

## Related documents

- [README.md](README.md) — project overview, setup, status
- `docs/adr/` — individual architecture decision records with deeper rationale for specific choices
