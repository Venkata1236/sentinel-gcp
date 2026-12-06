"""
check_retrieval.py — see exactly which regulation passages compliance
analysis would receive, WITHOUT running the pipeline or calling Claude.

Run from the repo root (venv active):
    python scripts/check_retrieval.py

Cost: Pinecone searches only (read units + tiny query embeddings, within
the free Starter allowance). No Anthropic API calls.

Uses the facts already extracted and verified for two real protocols:
  * OEV-125     — EMA jurisdiction (eval/ground_truth/oev125.json). The
                  known finding cites EU CTR 536/2014 Art. 42(2), retrieved
                  in earlier runs as chunk-ff736bc846b910fb.
  * ARCT-165-01 — jurisdiction "unknown", so retrieval is ICH-only.
"""
import sys
from pathlib import Path
from types import SimpleNamespace

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from sentinel_gcp.graph.nodes.retrieve import retrieve  # noqa: E402

KNOWN_OEV125_CHUNK = "chunk-ff736bc846b910fb"

CASES = {
    "OEV-125 (EMA)": (
        "EMA",
        SimpleNamespace(
            sae_reporting_timeline=SimpleNamespace(value="within 24 hours"),
            inclusion_criteria=["present"] * 7,
            exclusion_criteria=["present"] * 23,
            primary_endpoint="Seroconversion rates of IgA and/or IgG anti-LTB antibodies",
        ),
    ),
    "ARCT-165-01 (unknown -> ICH only)": (
        "unknown",
        SimpleNamespace(
            sae_reporting_timeline=SimpleNamespace(value="within 24 hours"),
            inclusion_criteria=["present"],
            exclusion_criteria=["present"],
            primary_endpoint="Solicited and unsolicited adverse events after each study vaccination; immunogenicity (GMC, GMFR, seroresponse)",
        ),
    ),
}


def main():
    from sentinel_gcp.config import settings
    print(f"Pinecone index '{settings.PINECONE_INDEX_NAME}', namespace '{settings.PINECONE_NAMESPACE}'")
    for label, (jurisdiction, extraction) in CASES.items():
        state = retrieve({"extraction": extraction, "jurisdiction": jurisdiction})
        chunks = state["retrieved_chunks"]
        unique = {c["chunk_id"] for c in chunks}
        print(f"\n=== {label}: {len(chunks)} retrieved, {len(unique)} unique ===")
        for c in chunks:
            text = " ".join(c["text"].split())[:90]
            print(f"  [{c['topic']:<25}] {c['score']:.2f}  {c['regulation_source'][:38]:<38}  {c['chunk_id']}")
            print(f"  {'':<27}{text}…")
        if jurisdiction == "EMA":
            hit = KNOWN_OEV125_CHUNK in unique
            print(f"\n  Known OEV-125 finding's passage ({KNOWN_OEV125_CHUNK}) retrieved: {'YES' if hit else 'NO'}")


if __name__ == "__main__":
    main()
