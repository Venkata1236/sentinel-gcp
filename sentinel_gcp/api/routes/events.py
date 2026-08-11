"""
api/routes/events.py — GET /runs/{run_id}/events, streams pipeline
progress via Server-Sent Events (SSE).

Chosen over WebSockets deliberately: this is one-directional
(server -> client) progress reporting, not bidirectional communication —
SSE is the simpler primitive for that, works over plain HTTP, and
browsers handle reconnection natively via EventSource.

Consumes events published by persistence/event_stream.py, which
analyze.py's background task (and review.py's resume path) publish to
as each graph node completes. See that module's docstring for the
in-memory, single-process scope limitation.
"""
import asyncio
import json
import logging

from fastapi import APIRouter
from fastapi.responses import StreamingResponse

from sentinel_gcp.persistence.event_stream import subscribe, unsubscribe
from sentinel_gcp.persistence.run_status_store import RunStatusStore

logger = logging.getLogger(__name__)
router = APIRouter()

_status_store = RunStatusStore()

_TERMINAL_EVENT_TYPES = {"run_paused", "run_completed", "run_failed"}


@router.get("/runs/{run_id}/events")
async def stream_run_events(run_id: str):
    async def event_generator():
        # If the run already reached a terminal state before this
        # connection opened (e.g. client reconnecting after a drop),
        # tell it immediately instead of hanging waiting for an event
        # that already happened and will never be re-published.
        existing = _status_store.get_latest_status(run_id)
        if existing and existing["status"] in ("PAUSED", "COMPLETED", "FAILED"):
            terminal_type = {"PAUSED": "run_paused", "COMPLETED": "run_completed", "FAILED": "run_failed"}[existing["status"]]
            yield f"data: {json.dumps({'type': terminal_type, 'run_id': run_id, 'already_terminal': True})}\n\n"
            return

        q = subscribe(run_id)
        try:
            while True:
                try:
                    event = await asyncio.wait_for(q.get(), timeout=15.0)
                except asyncio.TimeoutError:
                    # SSE comment line as a heartbeat — keeps the
                    # connection alive through proxies/load balancers
                    # that time out idle connections, without being a
                    # real event the client needs to parse.
                    yield ": heartbeat\n\n"
                    continue

                yield f"data: {json.dumps(event)}\n\n"
                if event.get("type") in _TERMINAL_EVENT_TYPES:
                    break
        finally:
            unsubscribe(run_id, q)

    return StreamingResponse(
        event_generator(),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "Connection": "keep-alive",
            "X-Accel-Buffering": "no",  # disables nginx buffering if ever deployed behind it
        },
    )