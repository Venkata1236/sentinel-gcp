"""
preflight.py — "is everything alive?" check before a demo or deploy.

Run from the repo root (with the venv active):
    python scripts/preflight.py

Every check is FREE — no paid model call is made:
  * Anthropic  -> models.retrieve(): confirms the key works AND the
                  configured model still exists (the retired
                  claude-sonnet-4-5 is exactly what this would have caught)
  * Pinecone   -> describe_index_stats(): index exists, not archived, has vectors
  * Postgres   -> SELECT 1: catches a paused Supabase free project
  * System     -> tesseract binary + libGL, the two non-pip dependencies
                  Docling silently degrades without (see ARCHITECTURE.md §9)

Exit code 0 = all critical checks passed, 1 = something critical failed.
"""
import ctypes.util
import shutil
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from sentinel_gcp.config import settings  # noqa: E402

RESULTS: list[tuple[str, bool, str, bool]] = []  # (name, ok, detail, critical)


def record(name, ok, detail, critical=True):
    RESULTS.append((name, ok, detail, critical))


def check_env():
    required = {"ANTHROPIC_API_KEY": settings.ANTHROPIC_API_KEY, "DATABASE_URL": settings.DATABASE_URL}
    if settings.VECTOR_STORE_BACKEND == "pinecone":
        required["PINECONE_API_KEY"] = settings.PINECONE_API_KEY
    missing = [k for k, v in required.items() if not v or "xxxx" in v]
    record("Environment variables", not missing,
           "all set" if not missing else f"missing or still placeholder: {', '.join(missing)}")
    record("Model setting", settings.ANTHROPIC_MODEL != "claude-sonnet-4-5",
           f"ANTHROPIC_MODEL={settings.ANTHROPIC_MODEL}, thinking={settings.ANTHROPIC_THINKING or '(omitted)'}")


def check_anthropic():
    try:
        from anthropic import Anthropic
        m = Anthropic(api_key=settings.ANTHROPIC_API_KEY).models.retrieve(settings.ANTHROPIC_MODEL)
        record("Anthropic key + model", True, f"{m.id} is available")
    except Exception as e:  # auth error, not-found (retired model), network
        record("Anthropic key + model", False, f"{type(e).__name__}: {str(e)[:160]}")


def check_pinecone():
    if settings.VECTOR_STORE_BACKEND != "pinecone":
        record("Pinecone index", True, f"skipped (VECTOR_STORE_BACKEND={settings.VECTOR_STORE_BACKEND})", critical=False)
        return
    try:
        from pinecone import Pinecone
        stats = Pinecone(api_key=settings.PINECONE_API_KEY).Index(settings.PINECONE_INDEX_NAME).describe_index_stats()
        namespaces = getattr(stats, "namespaces", None) or {}
        ns = namespaces.get(settings.PINECONE_NAMESPACE)
        total = (getattr(ns, "vector_count", None) or (ns.get("vector_count") if isinstance(ns, dict) else 0)) if ns else 0
        others = ", ".join(f"{k}={getattr(v, 'vector_count', '?')}" for k, v in namespaces.items() if k != settings.PINECONE_NAMESPACE)
        ok = bool(total)
        record("Pinecone index", ok,
               f"{settings.PINECONE_INDEX_NAME} / namespace '{settings.PINECONE_NAMESPACE}': {total} vectors"
               + (f" (other namespaces: {others})" if others else "") if ok else
               f"namespace '{settings.PINECONE_NAMESPACE}' is EMPTY — check PINECONE_NAMESPACE or re-run ingestion")
    except Exception as e:  # deleted/archived index, bad key
        record("Pinecone index", False,
               f"{type(e).__name__}: {str(e)[:160]} — check the Pinecone console (free indexes can be archived when idle)")


def check_postgres():
    try:
        import psycopg
        with psycopg.connect(settings.DATABASE_URL, connect_timeout=10) as conn:
            conn.execute("SELECT 1")
        record("Postgres (Supabase)", True, "connected")
    except Exception as e:
        record("Postgres (Supabase)", False,
               f"{type(e).__name__}: {str(e)[:160]} — if on Supabase free plan, open the dashboard and click 'Resume project'")


def check_system():
    tess = shutil.which("tesseract")
    record("tesseract binary", bool(tess), tess or "not on PATH — sudo apt install -y tesseract-ocr", critical=False)
    gl = ctypes.util.find_library("GL")
    record("libGL", bool(gl), gl or "not found — sudo apt install -y libgl1", critical=False)


def main():
    check_env()
    check_anthropic()
    check_pinecone()
    check_postgres()
    check_system()

    width = max(len(r[0]) for r in RESULTS)
    failed_critical = False
    print()
    for name, ok, detail, critical in RESULTS:
        mark = "PASS" if ok else ("FAIL" if critical else "WARN")
        failed_critical |= (not ok and critical)
        print(f"  [{mark}] {name.ljust(width)}  {detail}")
    print()
    print("  Ready for demo." if not failed_critical else "  NOT ready — fix the FAIL lines above.")
    print()
    sys.exit(1 if failed_critical else 0)


if __name__ == "__main__":
    main()
