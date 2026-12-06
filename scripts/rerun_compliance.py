"""
rerun_compliance.py — re-run ONLY the compliance-analysis step on a run
that already exists, to inspect or tune it without paying for a full
pipeline run (parsing, extraction, contradiction checks).

    python scripts/rerun_compliance.py run-xxxxxxxxxxxx
    python scripts/rerun_compliance.py run-xxxxxxxxxxxx --thinking adaptive

READ-ONLY: loads the run's checkpointed state from Postgres, calls the
compliance step on an in-memory copy, prints the model's raw reply, the
resulting findings and the token usage. Nothing is written back — the
saved run, its findings and its review status are untouched.

Cost: ONE Claude call (the compliance prompt: extracted fields + the
retrieved regulation passages), typically a few cents. Printed after the
call from the API's own usage numbers.
"""
import argparse
import asyncio
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from sentinel_gcp.config import settings  # noqa: E402
from sentinel_gcp.graph.builder import compile_graph  # noqa: E402
from sentinel_gcp.graph.nodes import compliance_check as cc  # noqa: E402
from sentinel_gcp.llm import response_text  # noqa: E402
from sentinel_gcp.persistence.checkpointer import get_checkpointer  # noqa: E402

# Planning estimate only (USD per million tokens) — the API's usage numbers
# are exact; check current Sonnet pricing for the exact rate.
PRICE_IN, PRICE_OUT = 3.0, 15.0


async def main(run_id: str, thinking: str | None, effort: str | None):
    async with get_checkpointer() as checkpointer:
        graph = compile_graph(checkpointer)
        snapshot = await graph.aget_state({"configurable": {"thread_id": run_id}})
    if not snapshot or not snapshot.values:
        raise SystemExit(f"No saved state found for {run_id}")

    state = dict(snapshot.values)  # in-memory copy — never written back
    state["agent_2_flags"] = []
    state["analysis_warnings"] = [w for w in state.get("analysis_warnings", []) if not w.startswith("compliance_check:")]

    chunks = state.get("retrieved_chunks") or []
    print(f"\nRun {run_id} | trial {getattr(getattr(state.get('extraction'), 'metadata', None), 'trial_identifier', None) and state['extraction'].metadata.trial_identifier.value}"
          f" | jurisdiction {state.get('jurisdiction')} | {len(chunks)} retrieved passage(s), "
          f"{len({c['chunk_id'] for c in chunks})} unique")
    print(f"Model {settings.ANTHROPIC_MODEL} | compliance thinking: "
          f"{thinking or settings.ANTHROPIC_THINKING_COMPLIANCE or settings.ANTHROPIC_THINKING} | "
          f"effort: {effort or settings.ANTHROPIC_EFFORT_COMPLIANCE or 'API default'}")

    captured = {}
    original = cc.create_message

    def capturing_create_message(**kwargs):
        if thinking:
            kwargs["thinking"] = thinking
        if effort:
            kwargs["effort"] = effort
        resp = original(**kwargs)
        captured["resp"] = resp
        return resp

    cc.create_message = capturing_create_message
    try:
        result = cc.compliance_check(state)
    finally:
        cc.create_message = original

    resp = captured.get("resp")
    if resp is not None:
        print("\n--- raw reply (text blocks only) ---")
        print(response_text(resp)[:4000] or "(no text)")
        u = getattr(resp, "usage", None)
        if u:
            cache_read = getattr(u, "cache_read_input_tokens", 0) or 0
            cost = (u.input_tokens + cache_read * 0.1) / 1e6 * PRICE_IN + u.output_tokens / 1e6 * PRICE_OUT
            print(f"\nUsage: {u.input_tokens:,} input, {u.output_tokens:,} output tokens "
                  f"(stop_reason={resp.stop_reason}) — approx ${cost:.3f}")

    cov = result.get("compliance_coverage") or {}
    if cov:
        print(f"\n--- requirement checklist: {cov.get('requirements_checked', 0)} checked — "
              f"{cov.get('satisfied', 0)} satisfied, {cov.get('gap', 0)} gap, {cov.get('unclear', 0)} to verify, "
              f"{cov.get('not_applicable', 0)} n/a, {cov.get('not_assessed', 0)} NOT ASSESSED ---")
        for a in cov.get("assessments", []):
            print(f"  {a['verdict']:<15} {a['chunk_id']}  {(a.get('regulation_source') or '')[:28]:<28} "
                  f"{(a.get('requirement') or '')[:70]}")
        for cid in cov.get("not_assessed_chunk_ids", []):
            print(f"  {'NOT ASSESSED':<15} {cid}")

    flags = result.get("agent_2_flags", [])
    print(f"\n--- result: {len(flags)} item(s) ---")
    for f in flags:
        kind = "NOTE" if f.insufficient_evidence else f.severity.upper()
        print(f"[{kind}] {f.issue}\n    cites {f.regulation_reference} ({f.retrieved_chunk_id})\n    quote: {(f.supporting_quote or '')[:160]}")
    for w in result.get("analysis_warnings", []):
        if w.startswith("compliance_check:"):
            print(f"WARNING: {w}")
    print("\nNothing was saved. The run's stored findings are unchanged.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Re-run only the compliance step on a saved run (read-only).")
    parser.add_argument("run_id")
    parser.add_argument("--thinking", choices=["between_tools", "adaptive"], default=None,
                        help="Override the thinking mode for this test (default: current settings)")
    parser.add_argument("--effort", choices=["low", "medium", "high", "xhigh"], default=None,
                        help="Override reasoning effort for this test (xhigh needs adaptive thinking)")
    args = parser.parse_args()

    if sys.platform == "win32":  # psycopg's async driver needs the selector loop on Windows
        asyncio.set_event_loop_policy(asyncio.WindowsSelectorEventLoopPolicy())
    loop = asyncio.new_event_loop()
    asyncio.set_event_loop(loop)
    loop.run_until_complete(main(args.run_id, args.thinking, args.effort))
