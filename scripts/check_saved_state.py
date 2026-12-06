"""
check_saved_state.py — confirm that saved runs still load back correctly
with the checkpointer's explicit type allowlist
(persistence/checkpointer.py, _STATE_TYPES).

    python scripts/check_saved_state.py run-a88ee1f10750 run-32e18921e209

Why: with an explicit allowlist, LangGraph BLOCKS any stored type that
isn't listed — and a blocked object loads back as the wrong type instead
of raising, so a gap would only show up later as a broken review or
report on a reopened run. Run this after changing the allowlist or any
state type, against one or more real finished runs.

READ-ONLY and FREE: loads each run's saved state from Postgres (no Claude
call, nothing written back) and checks
  1. no "Blocked deserialization" or "unregistered type" warnings, and
  2. every field that should hold one of our schema objects actually does.
Exit code 0 = all runs OK, 1 = something needs adding to _STATE_TYPES.
"""
import argparse
import asyncio
import logging
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from sentinel_gcp.graph.builder import compile_graph  # noqa: E402
from sentinel_gcp.persistence.checkpointer import get_checkpointer  # noqa: E402
from sentinel_gcp.schema.compliance import ComplianceFlag, ContradictionFinding, RuleResult  # noqa: E402
from sentinel_gcp.schema.document_structure import DocumentStructure  # noqa: E402
from sentinel_gcp.schema.extraction import ProtocolExtraction  # noqa: E402

# state field -> expected type (single value, or every item of a list)
EXPECTED = {
    "document_structure": DocumentStructure,
    "extraction": ProtocolExtraction,
    "early_contradiction_findings": ContradictionFinding,
    "rule_results": RuleResult,
    "agent_2_flags": ComplianceFlag,
    "deep_contradiction_findings": ContradictionFinding,
}


class _SerdeWarnings(logging.Handler):
    def __init__(self):
        super().__init__(level=logging.WARNING)
        self.messages: list[str] = []

    def emit(self, record):
        msg = record.getMessage()
        if "Blocked deserialization" in msg or "unregistered type" in msg:
            self.messages.append(msg)


def _type_problems(values: dict) -> list[str]:
    problems = []
    for field, cls in EXPECTED.items():
        value = values.get(field)
        if value is None:
            continue
        items = value if isinstance(value, list) else [value]
        for i, item in enumerate(items):
            if not isinstance(item, cls):
                where = f"{field}[{i}]" if isinstance(value, list) else field
                problems.append(f"{where} loaded as {type(item).__name__}, expected {cls.__name__}")
    for i, rr in enumerate(values.get("rule_results") or []):
        if isinstance(rr, RuleResult) and rr.flag is not None and not isinstance(rr.flag, ComplianceFlag):
            problems.append(f"rule_results[{i}].flag loaded as {type(rr.flag).__name__}")
    return problems


async def main(run_ids: list[str]) -> int:
    handler = _SerdeWarnings()
    logging.getLogger().addHandler(handler)
    failed = missing = 0
    async with get_checkpointer() as checkpointer:
        graph = compile_graph(checkpointer)
        for run_id in run_ids:
            handler.messages.clear()
            snapshot = await graph.aget_state({"configurable": {"thread_id": run_id}})
            if not snapshot or not snapshot.values:
                print(f"{run_id}: NOT FOUND — no saved state for this run id (check the id)")
                missing += 1
                continue
            problems = _type_problems(snapshot.values) + handler.messages
            counts = ", ".join(
                f"{f}={len(v) if isinstance(v, list) else 1}"
                for f in EXPECTED
                if (v := snapshot.values.get(f)) not in (None, [])
            )
            if problems:
                failed += 1
                print(f"{run_id}: FAIL ({snapshot.values.get('status')})")
                for p in problems:
                    print(f"    - {p}")
            else:
                print(f"{run_id}: OK ({snapshot.values.get('status')}) — {counts}")
    if failed:
        print(f"\n{failed} run(s) FAILED — add the named types to _STATE_TYPES in persistence/checkpointer.py.")
    elif missing:
        print(f"\n{missing} run id(s) not found; every run that was found loads correctly.")
    else:
        print("\nAll runs load correctly with the allowlist.")
    return 1 if (failed or missing) else 0


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("run_ids", nargs="+", help="one or more run ids, e.g. run-a88ee1f10750")
    args = parser.parse_args()
    if sys.platform == "win32":
        # psycopg's async mode needs the selector loop on Windows
        asyncio.set_event_loop_policy(asyncio.WindowsSelectorEventLoopPolicy())
    sys.exit(asyncio.run(main(args.run_ids)))
