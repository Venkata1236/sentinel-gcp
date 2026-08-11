"""
persistence/event_stream.py — in-memory pub/sub for streaming pipeline
progress over SSE (GET /runs/{run_id}/events).

DELIBERATELY IN-MEMORY, NOT PERSISTENT: this dev server runs as a single
process (no multi-worker uvicorn, no separate task queue), so an
in-memory asyncio.Queue per run_id is sufficient and far simpler than
standing up Redis pub/sub for a local tool. Two real consequences of
this choice, worth knowing if this ever needs to scale:
  1. If the server restarts mid-run, any open SSE connection drops and
     replays nothing — the client would need to fall back to polling
     GET /review/{run_id} to recover (which the frontend does anyway
     once it sees the stream close without a terminal event).
  2. This only works with a single uvicorn worker process. Multiple
     workers would each have their own separate in-memory queues, and
     an SSE client connected to worker A would never see events
     published by worker B running the actual background task.
"""
import asyncio
import logging
from datetime import datetime, timezone

logger = logging.getLogger(__name__)

# run_id -> list of subscriber queues. A list (not a single queue) because
# nothing stops multiple browser tabs from watching the same run_id.
_subscribers: dict[str, list[asyncio.Queue]] = {}


def subscribe(run_id: str) -> asyncio.Queue:
    q: asyncio.Queue = asyncio.Queue()
    _subscribers.setdefault(run_id, []).append(q)
    return q


def unsubscribe(run_id: str, q: asyncio.Queue):
    subs = _subscribers.get(run_id)
    if subs and q in subs:
        subs.remove(q)
    if subs is not None and not subs:
        _subscribers.pop(run_id, None)


async def publish_event(run_id: str, event: dict):
    event = {**event, "run_id": run_id, "timestamp": datetime.now(timezone.utc).isoformat()}
    for q in _subscribers.get(run_id, []):
        await q.put(event)
    logger.debug(f"event_stream: published {event.get('type')} for {run_id}")