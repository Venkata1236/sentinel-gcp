"""
persistence/checkpointer.py — real Postgres checkpointing for LangGraph.

This is what makes human_review_gate's pause (node 12) genuinely durable —
not an in-memory wait, but state actually persisted to Postgres, so the
pipeline can sit paused for hours or days and resume correctly even if
the API server restarts in between. Required by graph/builder.py's
compile_graph(), which was written assuming this file would exist.

Uses LangGraph's built-in AsyncPostgresSaver rather than a hand-rolled
table — it already handles the checkpoint serialization/versioning
LangGraph needs internally; we're not reinventing that.

ASYNC, NOT SYNC — confirmed via real testing: api/routes/analyze.py and
review.py exclusively call `await graph.ainvoke(...)`, which requires the
checkpointer to implement LangGraph's ASYNC interface (aget_tuple, aput,
etc.). The synchronous PostgresSaver class does NOT implement these — its
base class's default async methods just raise NotImplementedError. This
surfaced as a real failure the first time the compiled graph was actually
invoked via ainvoke() through the FastAPI layer: `NotImplementedError` at
AsyncPregelLoop.__aenter__ -> checkpointer.aget_tuple. Neither
test_db_connection.py (calls sync setup() directly) nor
run_nodes_manual.py (calls node functions directly, never touches the
compiled graph at all) ever exercised this path, which is exactly why it
went unnoticed until the API was tested end-to-end for the first time.
"""
import logging
from contextlib import asynccontextmanager

from langgraph.checkpoint.postgres.aio import AsyncPostgresSaver
from langgraph.checkpoint.serde.jsonplus import JsonPlusSerializer
from psycopg.rows import dict_row
from psycopg_pool import AsyncConnectionPool

from sentinel_gcp.config import settings

logger = logging.getLogger(__name__)

# CONNECTION POOL, NOT ONE LONG-LIVED CONNECTION — confirmed via real
# testing: AsyncPostgresSaver.from_conn_string() opens a SINGLE connection
# at server start and reuses it forever. Supabase's pooler closes idle
# connections, so after a long parse (or while a reviewer reads findings)
# that one connection was dead and POST /review failed with
# "OperationalError: server closed the connection unexpectedly" — every
# DB call then failed until the server was restarted.
#
# The pool fixes this by (1) health-checking each connection before
# handing it out (`check=`) and transparently replacing dead ones,
# (2) retiring idle connections before the server side drops them
# (`max_idle`), and (3) TCP keepalives so half-open connections are
# detected. The connection kwargs (autocommit, prepare_threshold=0,
# dict_row) are exactly what from_conn_string() used — prepare_threshold=0
# also matters for Supabase's transaction-mode pooler, which can't hold
# server-side prepared statements.
# EXPLICIT ALLOWLIST of our own types that live in checkpointed state.
# LangGraph currently loads any type with a warning ("Deserializing
# unregistered type ... will be blocked in a future version"); listing them
# here makes saved runs keep loading after that change, and blocks anything
# else. Deliberately a superset: every class in the three schema modules,
# nested ones included. Add new state types here — and run
# scripts/check_saved_state.py against a real run after any change.
_STATE_TYPES = [
    ("sentinel_gcp.schema.compliance", "ComplianceFlag"),
    ("sentinel_gcp.schema.compliance", "RuleResult"),
    ("sentinel_gcp.schema.compliance", "ContradictionFinding"),
    ("sentinel_gcp.schema.extraction", "FieldWithProvenance"),
    ("sentinel_gcp.schema.extraction", "StudyArm"),
    ("sentinel_gcp.schema.extraction", "TrialMetadata"),
    ("sentinel_gcp.schema.extraction", "ProtocolExtraction"),
    ("sentinel_gcp.schema.document_structure", "Section"),
    ("sentinel_gcp.schema.document_structure", "TableRegion"),
    ("sentinel_gcp.schema.document_structure", "FigureRegion"),
    ("sentinel_gcp.schema.document_structure", "ParsingCoverage"),
    ("sentinel_gcp.schema.document_structure", "DocumentStructure"),
]


def make_serializer() -> JsonPlusSerializer:
    return JsonPlusSerializer(allowed_msgpack_modules=_STATE_TYPES)


_CONNECTION_KWARGS = {
    "autocommit": True,
    "prepare_threshold": 0,
    "row_factory": dict_row,
    "keepalives": 1,
    "keepalives_idle": 30,
    "keepalives_interval": 10,
    "keepalives_count": 3,
}


@asynccontextmanager
async def get_checkpointer():
    """Async context manager wrapping AsyncPostgresSaver's own connection
    lifecycle. Usage:
        async with get_checkpointer() as checkpointer:
            graph = compile_graph(checkpointer)
            result = await graph.ainvoke(...)

    On first-ever run against a fresh database, .setup() creates the
    checkpoint tables LangGraph needs — safe to call every time, it's a
    no-op if the tables already exist."""
    if not settings.DATABASE_URL:
        raise RuntimeError(
            "DATABASE_URL is not set — persistence/checkpointer.py requires "
            "a real Postgres connection string in .env. See .env.example."
        )

    pool = AsyncConnectionPool(
        conninfo=settings.DATABASE_URL,
        min_size=1,
        max_size=5,
        max_idle=120,          # seconds — retire idle connections before Supabase drops them
        kwargs=_CONNECTION_KWARGS,
        check=AsyncConnectionPool.check_connection,  # test before every checkout; replace if dead
        open=False,
    )
    await pool.open(wait=True, timeout=30)
    try:
        checkpointer = AsyncPostgresSaver(conn=pool, serde=make_serializer())
        await checkpointer.setup()
        logger.info("Postgres checkpointer initialized (async, pooled with health checks)")
        yield checkpointer
    finally:
        await pool.close()