// Two clients with one interface, so the UI never branches on mode:
//   liveClient   — the real FastAPI backend (via /api on the same origin)
//   replayClient — plays back public/replay.json, a recorded real run, so a
//                  demo still works if the server, network or an upstream
//                  service is down. The UI labels replay mode on screen.

import { API_HOST } from "./lib.js";

async function json(res) {
  if (!res.ok) {
    const body = await res.json().catch(() => ({}));
    const detail = typeof body.detail === "string" ? body.detail : JSON.stringify(body.detail || body);
    throw new Error(`${res.status} — ${detail || res.statusText}`);
  }
  return res.json();
}

export const liveClient = {
  mode: "live",

  async health() {
    const res = await fetch(`${API_HOST}/health`, { cache: "no-store" });
    return json(res);
  },

  async analyze(file) {
    const fd = new FormData();
    fd.append("file", file);
    return json(await fetch(`${API_HOST}/analyze`, { method: "POST", body: fd }));
  },

  // onEvent receives the backend's SSE payloads unchanged:
  // {type: "stage_completed"|"run_paused"|"run_completed"|"run_failed", ...}
  stream(runId, onEvent, onError) {
    const es = new EventSource(`${API_HOST}/runs/${runId}/events`);
    es.onmessage = (m) => {
      const ev = JSON.parse(m.data);
      onEvent(ev);
      if (["run_paused", "run_completed", "run_failed"].includes(ev.type)) es.close();
    };
    es.onerror = () => onError?.();
    return () => es.close();
  },

  getReview: async (runId) => json(await fetch(`${API_HOST}/review/${runId}`)),
  getReport: async (runId) => json(await fetch(`${API_HOST}/report/${runId}`)),

  async submitReview(runId, decisions) {
    await json(
      await fetch(`${API_HOST}/review/${runId}`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ decisions }),
      })
    );
    // POST /review blocks until the run completes, so the report is ready.
    return this.getReport(runId);
  },
};

let fixture = null;
async function loadFixture() {
  if (!fixture) fixture = normalizeFixture(await json(await fetch("./replay.json", { cache: "no-store" })));
  return fixture;
}

// A fixture exported from a finished run (or fetched from GET /report) has
// the report but no review-stage snapshot. Rebuild the paused review from
// the report so the player can replay stages 1–11, pause for sign-off and
// then show the report — the same flow as a live run.
function normalizeFixture(f) {
  if (f.review || !f.report) return f;
  const r = f.report;
  const history = Object.fromEntries(
    Object.entries(r.stage_history || {}).filter(([n]) => Number(n) <= 12)
  );
  return {
    ...f,
    review: {
      run_id: r.run_id,
      status: "PAUSED",
      trial_identifier: r.trial_identifier,
      jurisdiction: r.jurisdiction,
      flags: (r.flags || []).map(({ human_decision, ...flag }) => flag),
      contradictions: r.contradictions || [],
      compliance_coverage: r.compliance_coverage || null,
      stage_history: history,
    },
  };
}

export const replayClient = {
  mode: "replay",

  async health() {
    const f = await loadFixture();
    return { status: "ok", replay: true, label: f.meta?.label };
  },

  async analyze() {
    const f = await loadFixture();
    return { run_id: f.review.run_id, status: "PENDING" };
  },

  // Replays stages 1–11 at a readable pace, then pauses at human review
  // exactly like the real pipeline does.
  stream(_runId, onEvent) {
    let cancelled = false;
    const timers = [];
    loadFixture().then((f) => {
      const hist = f.review.stage_history || {};
      const nums = Object.keys(hist).map(Number).filter((n) => n <= 11).sort((a, b) => a - b);
      nums.forEach((n, i) => {
        timers.push(
          setTimeout(() => {
            if (!cancelled) onEvent({ type: "stage_completed", stage: n, label: hist[n].label, summary: hist[n].summary });
          }, 650 * (i + 1) + (n === 1 ? 400 : 0))
        );
      });
      timers.push(setTimeout(() => !cancelled && onEvent({ type: "run_paused" }), 650 * (nums.length + 1) + 300));
    });
    return () => {
      cancelled = true;
      timers.forEach(clearTimeout);
    };
  },

  getReview: async () => (await loadFixture()).review,
  getReport: async () => (await loadFixture()).report,

  // Applies the presenter's actual decisions to the recorded report, so
  // what's on screen reflects the clicks made in the room.
  async submitReview(_runId, decisions) {
    const f = await loadFixture();
    const byId = Object.fromEntries(decisions.map((d) => [d.flag_id, d.decision]));
    await new Promise((r) => setTimeout(r, 900));
    return {
      ...f.report,
      generated_at: new Date().toISOString(),
      flags: f.report.flags.map((fl) => ({ ...fl, human_decision: byId[fl.flag_id] || "not_reviewed" })),
    };
  },
};
