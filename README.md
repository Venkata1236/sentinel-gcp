# Sentinel-GCP

**AI-powered clinical trial protocol compliance analyzer.**

Copyright © 2026 Venkat. All rights reserved.

Sentinel-GCP automates first-pass regulatory compliance review of clinical trial protocols — surfacing gaps for human clinical scientist review before submission. It never auto-approves or auto-rejects; the system's role is to surface what a human should look at, not to replace regulatory judgment.

> Full architecture, design rationale, and every major decision explained in [ARCHITECTURE.md](ARCHITECTURE.md). Individual decisions documented in [docs/adr/](docs/adr/).

---

## Why this exists

Pharmaceutical sponsors spend weeks manually cross-checking a 100+ page protocol against FDA, EMA, and ICH-GCP requirements before submission. Sentinel-GCP automates the mechanical part of that review — freeing human reviewers to focus on the judgment calls that actually need them.

**What makes this different from a generic "AI reads your document" tool:**

- **Deterministic checks never touch an LLM.** A rule engine handles every mechanical presence/absence question (is an IND number present, is a SAE timeline extracted) in plain Python — zero cost, zero hallucination risk. The LLM is reserved for genuinely nuanced judgment.
- **Every AI-generated compliance flag must cite real, retrieved regulatory text.** This isn't a prompt instruction you have to trust — it's enforced at the data-schema level. A flag citing text that wasn't actually retrieved literally cannot be constructed.
- **Jurisdiction-aware, honestly.** If a trial's jurisdiction can't be confidently determined from the extracted data, the system doesn't guess — it narrows retrieval to jurisdiction-agnostic content only and raises a dedicated flag saying so.
- **A check that couldn't complete is never confused with a check that passed.** If the LLM refuses a request, the report says so explicitly rather than silently presenting an incomplete analysis as a clean result.

---

## Status

**Proven end-to-end, on real infrastructure, against real documents — not synthetic fixtures.**

| Layer | Status |
|---|---|
| PDF parsing (Docling + OCR fallback) | Verified — live, multiple real protocols, both locally and on deployed infrastructure |
| Two-pass extraction (discovery + fill) | Verified against multiple structurally distinct real protocols |
| Schema validation + retry | Verified |
| Rule engine (7 deterministic checks) | Verified |
| Jurisdiction-aware retrieval (Pinecone) | Verified — live regulatory corpus |
| Agent 2 compliance reasoning | Verified — grounded, cited findings on real data |
| Deep contradiction check | Verified — live |
| Human review, report generation | Verified — full pipeline run, human decision, final report generated |
| Full compiled graph + Postgres checkpointing | Verified — pause/resume confirmed, including recovery after a genuine server restart mid-run |
| **Live deployment (AWS)** | **Verified — running as a persistent service, tested with a full real-document run** |

## Real bugs, found and fixed through live testing

Development surfaced multiple genuine infrastructure and logic bugs — the kind that only appear when a system runs against real infrastructure, not when reviewing code in isolation. A few examples:

- A Pinecone SDK version change silently returned a different response shape than the code expected, causing `retrieve()` to return zero results despite successful API calls and a healthy index — found through systematic diagnostic isolation, not guesswork.
- A check that received a refusal from the LLM was silently reporting "0 findings," indistinguishable from a genuine clean result — fixed to explicitly surface incomplete checks instead.
- On first deployment to a fresh Linux server, Docling's table-parsing model failed silently and fell back to a much lower-quality parser — traced to a missing system-level graphics library (`libGL.so.1`) that has nothing to do with Python dependencies at all, then a second, separate missing system binary (`tesseract`) for OCR, then a `systemd` service configuration that hid the system `PATH` from the running process entirely.

## Live Deployment

Runs on a single AWS EC2 instance (Ubuntu, Python 3.11 via a dedicated virtual environment), managed as a `systemd` service for automatic restart and persistence beyond any SSH session. The API is interactively explorable via its built-in Swagger UI at `/docs`.

---

## Architecture at a glance

```
PDF -> Parse (Docling, OCR fallback)
    -> Two-pass extraction (discover labels -> fill schema)
    -> Schema validation (retry once, then escalate to human)
    -> Early self-consistency check
    -> Jurisdiction detection -> Deterministic rule engine
    -> Jurisdiction-scoped Pinecone retrieval
    -> Agent 2 compliance reasoning (grounded, cited)
    -> Deep cross-section contradiction check
    -> Human review (pipeline pauses, persists, resumes)
    -> Report generation
```

Full diagrams in `docs/diagrams/`.

---

## Tech stack

`LangGraph` · `Claude API (Sonnet)` · `Docling` / `PyMuPDF` / `Tesseract` · `Pydantic` · `Pinecone` (FAISS local fallback) · `FastAPI` · `Postgres` (Supabase) · `LangSmith`

---

## Project structure

```
sentinel_gcp/        runtime package -- schemas, graph nodes, rules, retrieval, API
ingestion/            one-time/periodic regulatory corpus builder (fetch -> chunk -> upsert)
eval/                  evaluators (extraction, retrieval, groundedness, applicability,
                        confidence calibration), failure taxonomy, ground truth
tests/                  unit + integration tests
docs/adr/                architecture decision records
```

---

## Setup

```powershell
python -m venv venv
.\venv\Scripts\Activate.ps1
pip install -r requirements.txt
Copy-Item .env.example .env   # fill in real API keys
```

**Windows note:** enable Developer Mode (Settings -> Privacy & security -> For developers) before installing. Docling's model download uses symlinks that a standard Windows account can't create otherwise.

**Linux/cloud deployment note:** Docling's dependencies need two system-level packages beyond what `pip` installs — `libgl1` (OpenGL, required by its table-detection model) and `tesseract-ocr` (the actual OCR engine `pytesseract` wraps). Neither is present on a minimal server image by default:
```bash
sudo apt install -y libgl1 tesseract-ocr
```

## Build the regulatory corpus

```powershell
python ingestion/fetch_regulations.py       # FDA (eCFR), ICH-GCP, EU CTR
python -m ingestion.chunk_and_embed          # section-aware chunking
python -m ingestion.upsert_to_pinecone       # live index
```

## Run pipeline nodes manually

`run_nodes_manual.py` runs individual nodes against a real protocol PDF, with dev-checkpointing (`dev_checkpoint.py`) so iterating on one downstream node doesn't re-pay for `extract_fill`'s expensive full-document call every time.

## Tests

```powershell
pytest tests/ -v
```

---

## Key design decisions

| Decision | Why | Details |
|---|---|---|
| Two-pass extraction | Sponsors label the same field differently -- "Protocol Number" vs "Study Code" vs "PROTOCOL NO." | [ADR 001](docs/adr/001-two-pass-extraction.md) |
| Pinecone over FAISS | Native metadata filtering makes jurisdiction-scoped retrieval a first-class query, not app-level post-filtering | [ADR 002](docs/adr/002-pinecone-over-faiss.md) |
| Two contradiction checks, not one | An early cheap check and a late context-rich check catch genuinely different error classes | [ADR 003](docs/adr/003-dual-contradiction-checks.md) |
| Rule engine before any LLM call | Mechanical checks don't need -- and shouldn't risk -- an LLM's judgment | [ADR 004](docs/adr/004-rule-engine-before-llm.md) |
| Human review always required | Even a zero-finding run pauses for explicit sign-off — nothing is marked "reviewed" without a person confirming it | — |

---

## What this project demonstrates

- Designing multi-agent AI systems for regulated domains, where traceability and graceful failure matter as much as raw model capability
- Building data schemas that survive real-world variance -- discovered by sourcing and testing against structurally different real documents, not assumed upfront
- Separating deterministic and probabilistic reasoning explicitly, using each only where it's actually the right tool
- Debugging real infrastructure (SDK version drift, OS-level permission issues, LLM safety-classifier variability, missing system libraries on a fresh cloud server) through systematic isolation rather than guesswork
- Taking a system from local development through to a live, persistent cloud deployment

---

*This document and the Sentinel-GCP project are the original work of the author. All rights reserved.*