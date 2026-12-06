import { useCallback, useEffect, useRef, useState } from "react";
import { FileText, History, LoaderCircle, Printer, Download, RotateCcw, TriangleAlert, Upload } from "lucide-react";
import { liveClient, replayClient } from "./api.js";
import { downloadJson, summarize } from "./lib.js";
import Tracker from "./components/Tracker.jsx";
import SummaryBand from "./components/SummaryBand.jsx";
import GapViewer from "./components/GapViewer.jsx";
import RequirementsChecklist from "./components/RequirementsChecklist.jsx";

// status: null (start) | PENDING | RUNNING | PAUSED | COMPLETED | FAILED
export default function App() {
  const startInReplay = new URLSearchParams(location.search).has("replay");
  const [mode, setMode] = useState(startInReplay ? "replay" : "live");
  const client = mode === "replay" ? replayClient : liveClient;

  const [engine, setEngine] = useState({ state: "checking" });
  const [runId, setRunId] = useState(null);
  const [status, setStatus] = useState(null);
  const [stageEvents, setStageEvents] = useState({});
  const [review, setReview] = useState(null);
  const [report, setReport] = useState(null);
  const [failDetail, setFailDetail] = useState(null);
  const [decisions, setDecisions] = useState({});
  const [comments, setComments] = useState({});
  const [error, setError] = useState(null);
  const [busy, setBusy] = useState(false);
  const [file, setFile] = useState(null);
  const [existingId, setExistingId] = useState("");
  const [baselineHours, setBaselineHours] = useState(0);
  const [startedAt, setStartedAt] = useState(null);
  const [finishedAt, setFinishedAt] = useState(null);
  const [now, setNow] = useState(Date.now());
  const stopStream = useRef(null);

  // Engine status — polled so the presenter sees trouble before the client does.
  useEffect(() => {
    let alive = true;
    const check = () =>
      client
        .health()
        .then((h) => alive && setEngine({ state: "online", model: h.model, label: h.label }))
        .catch(() => alive && setEngine({ state: "offline" }));
    check();
    const t = setInterval(check, 20000);
    return () => {
      alive = false;
      clearInterval(t);
    };
  }, [client]);

  // Ticking clock only while a run is in flight.
  useEffect(() => {
    if (status !== "RUNNING" && status !== "PENDING") return;
    const t = setInterval(() => setNow(Date.now()), 1000);
    return () => clearInterval(t);
  }, [status]);

  const elapsed = startedAt ? ((finishedAt || now) - startedAt) / 1000 : null;

  const reset = useCallback(() => {
    stopStream.current?.();
    setRunId(null); setStatus(null); setStageEvents({}); setReview(null); setReport(null);
    setFailDetail(null); setDecisions({}); setComments({}); setError(null); setFile(null);
    setStartedAt(null); setFinishedAt(null);
  }, []);

  const switchMode = (m) => {
    if (m === mode) return;
    reset();
    setMode(m);
  };

  const mergeHistory = (h) => h && setStageEvents((prev) => ({ ...prev, ...h }));

  const follow = useCallback(
    (id, c) => {
      stopStream.current?.();
      stopStream.current = c.stream(
        id,
        async (ev) => {
          if (ev.type === "stage_completed") {
            setStageEvents((p) => ({ ...p, [ev.stage]: { label: ev.label, summary: ev.summary } }));
          } else if (ev.type === "run_paused") {
            setFinishedAt(Date.now());
            const r = await c.getReview(id);
            setReview(r); mergeHistory(r.stage_history); setStatus("PAUSED");
          } else if (ev.type === "run_completed") {
            const r = await c.getReport(id);
            setReport(r); mergeHistory(r.stage_history); setStatus("COMPLETED");
          } else if (ev.type === "run_failed") {
            setFinishedAt(Date.now());
            setFailDetail(ev.detail || "The pipeline stopped without a detail message."); setStatus("FAILED");
          }
        },
        () => setError("Lost the live connection to the engine. It may still be running; reload this run by its ID to check.")
      );
    },
    []
  );

  const start = async () => {
    if (busy || (!file && mode === "live")) return;
    setBusy(true); setError(null);
    try {
      const { run_id } = await client.analyze(file);
      setRunId(run_id); setStatus("RUNNING"); setStartedAt(Date.now()); setFinishedAt(null);
      follow(run_id, client);
    } catch (e) {
      setError(`Couldn't start the analysis: ${e.message}`);
    } finally {
      setBusy(false);
    }
  };

  const openExisting = async () => {
    const id = existingId.trim();
    if (!id) return;
    setBusy(true); setError(null);
    try {
      const r = await client.getReview(id);
      setRunId(id);
      if (r.status === "PAUSED") {
        setReview(r); mergeHistory(r.stage_history); setStatus("PAUSED");
      } else if (r.status === "COMPLETED") {
        const rep = await client.getReport(id);
        setReport(rep); mergeHistory(rep.stage_history); setStatus("COMPLETED");
      } else if (r.status === "FAILED") {
        setFailDetail(r.detail); setStatus("FAILED");
      } else {
        setStatus("RUNNING"); follow(id, client);
      }
    } catch (e) {
      setError(`Couldn't open run ${id}: ${e.message}`);
    } finally {
      setBusy(false);
    }
  };

  const signOff = async () => {
    setBusy(true); setError(null);
    try {
      const payload = Object.entries(decisions).map(([flag_id, decision]) => ({ flag_id, decision, comment: comments[flag_id] || null }));
      const rep = await client.submitReview(runId, payload);
      setReport(rep); mergeHistory(rep.stage_history); setStatus("COMPLETED");
    } catch (e) {
      setError(`Sign-off didn't go through: ${e.message}`);
    } finally {
      setBusy(false);
    }
  };

  const flags = review?.flags || [];
  const undecided = flags.filter((f) => !decisions[f.flag_id]).length;
  const summary = summarize({ review, report, decisions });
  const subject = report || review;

  return (
    <div className="app">
      <header className="top">
        <div className="top__brand">
          <span className="wordmark">Sentinel</span>
          <span className="top__tag">Protocol compliance review</span>
        </div>
        <div className="top__right">
          <div className="mode" role="group" aria-label="Data source">
            <button className={mode === "live" ? "is-on" : ""} aria-pressed={mode === "live"} onClick={() => switchMode("live")}>Live engine</button>
            <button className={mode === "replay" ? "is-on" : ""} aria-pressed={mode === "replay"} onClick={() => switchMode("replay")}>Recorded run</button>
          </div>
          <span className={`engine engine--${mode === "replay" ? "replay" : engine.state}`}>
            {mode === "replay" ? "Replaying a recorded run" : engine.state === "online" ? `Engine online${engine.model ? ` · ${engine.model}` : ""}` : engine.state === "offline" ? "Engine offline" : "Checking engine…"}
          </span>
        </div>
      </header>

      <main className="main">
        {error && (
          <div className="alert" role="alert">
            <TriangleAlert size={16} /> <span>{error}</span>
          </div>
        )}

        {!status && (
          <section className="start">
            <h1 className="start__title">Check a protocol against FDA, EMA and ICH-GCP before it goes out.</h1>
            <p className="start__lede">
              Fixed rules run first, without AI. Every AI finding must cite regulatory text that was actually retrieved, or it is
              dropped. Nothing counts as reviewed until a named person signs off.
            </p>

            {mode === "live" ? (
              <>
                <Dropzone file={file} onFile={setFile} />
                <button className="btn btn--primary btn--wide" disabled={!file || busy} onClick={start}>
                  {busy ? <LoaderCircle size={16} className="spin" /> : null}
                  {busy ? "Uploading…" : "Run compliance review"}
                </button>
                {engine.state === "offline" && (
                  <p className="hint">
                    The engine isn't responding.{" "}
                    <button className="link" onClick={() => switchMode("replay")}>Switch to the recorded run</button> to demonstrate the workflow.
                  </p>
                )}
                <div className="reopen">
                  <label htmlFor="runid">Open an earlier run</label>
                  <div className="reopen__row">
                    <input id="runid" className="num" placeholder="run-xxxxxxxxxxxx" value={existingId} onChange={(e) => setExistingId(e.target.value)} onKeyDown={(e) => e.key === "Enter" && openExisting()} />
                    <button className="btn" disabled={!existingId.trim() || busy} onClick={openExisting}>
                      <History size={15} /> Open
                    </button>
                  </div>
                </div>
              </>
            ) : (
              <div className="replay-card">
                <p>
                  <strong>{engine.label || "Recorded run"}</strong>
                  <br />
                  Replays a real pipeline run end to end: the recorded finding, citation, scores and checks are unchanged. Your
                  decisions at the review step are applied live.
                </p>
                <button className="btn btn--primary" disabled={busy} onClick={start}>Play recorded run</button>
              </div>
            )}
          </section>
        )}

        {(status === "RUNNING" || status === "PENDING") && (
          <section>
            <RunHeading title="Reviewing protocol" runId={runId} />
            <Tracker stageEvents={stageEvents} status={status} elapsed={mode === "live" ? elapsed : null} />
          </section>
        )}

        {status === "FAILED" && (
          <section>
            <RunHeading title="The review stopped" runId={runId} />
            <div className="failbox">
              <p>{failDetail}</p>
              <p className="hint">Stages completed before the stop are shown below. Nothing has been marked as reviewed.</p>
            </div>
            <Tracker stageEvents={stageEvents} status={status} elapsed={elapsed} compact />
            <button className="btn" onClick={reset}><RotateCcw size={15} /> Start over</button>
          </section>
        )}

        {(status === "PAUSED" || status === "COMPLETED") && subject && (
          <section className="result">
            <div className="result__head">
              <div>
                <h1 className="result__trial">{subject.trial_identifier || "Untitled protocol"}</h1>
                <p className="result__facts">
                  {[report?.sponsor, report?.phase, subject.jurisdiction && `Jurisdiction: ${subject.jurisdiction}`].filter(Boolean).join("  ·  ")}
                </p>
              </div>
              <div className="result__actions">
                {status === "COMPLETED" && (
                  <>
                    <button className="btn" onClick={() => window.print()}><Printer size={15} /> Print or save PDF</button>
                    <button className="btn" onClick={() => downloadJson({ review: review || null, report, meta: { source: "export", label: `${report.trial_identifier} · exported ${new Date().toLocaleString()}` } }, `sentinel-${runId}.json`)}>
                      <Download size={15} /> Export run
                    </button>
                  </>
                )}
                <button className="btn btn--quiet" onClick={reset}><RotateCcw size={15} /> New review</button>
              </div>
            </div>

            {summary.warnings.length > 0 && (
              <div className="alert alert--warn" role="alert">
                <TriangleAlert size={16} />
                <div>
                  <strong>Some checks could not complete.</strong> Treat the results below as incomplete, not clean.
                  <ul>{summary.warnings.map((w, i) => <li key={i}>{w}</li>)}</ul>
                </div>
              </div>
            )}

            {/* Replay timing is animation, not a measurement — never show it as one. */}
            <SummaryBand summary={summary} elapsed={startedAt && mode === "live" ? elapsed : null} isReplay={mode === "replay"} baselineHours={baselineHours} onBaseline={setBaselineHours} />

            <div className="result__body">
              <div className="result__main">
                <h2 className="section-title">
                  {status === "PAUSED" ? "Review the findings" : "Reviewed findings"}
                </h2>
                <GapViewer
                  flags={status === "COMPLETED" ? report.flags : flags}
                  decisions={decisions}
                  comments={comments}
                  onDecide={(id, d) => setDecisions((p) => ({ ...p, [id]: d }))}
                  onComment={(id, c) => setComments((p) => ({ ...p, [id]: c }))}
                  readOnly={status === "COMPLETED"}
                />

                <RequirementsChecklist coverage={summary.coverage} />

                {subject.contradictions?.length > 0 && (
                  <>
                    <h2 className="section-title">Internal contradictions</h2>
                    <ul className="contradictions">
                      {subject.contradictions.map((c, i) => (
                        <li key={i}>
                          <span className={`tag tag--${c.severity}`}>{c.contradiction_type || c.check_stage}</span>
                          <p>{c.description}</p>
                          {c.section_refs?.length > 0 && <span className="finding__meta">Sections {c.section_refs.join(", ")}</span>}
                        </li>
                      ))}
                    </ul>
                  </>
                )}

                {status === "PAUSED" && (
                  <div className="signoff">
                    <p>
                      {flags.length === 0
                        ? "No findings were raised. Your sign-off records that a person reviewed this run."
                        : undecided
                          ? `${undecided} of ${flags.length} finding${flags.length === 1 ? "" : "s"} still ${undecided === 1 ? "needs" : "need"} a decision.`
                          : "All findings decided. Signing off records your decisions and issues the report."}
                    </p>
                    <button className="btn btn--primary" disabled={busy || undecided > 0} onClick={signOff}>
                      {busy ? <LoaderCircle size={16} className="spin" /> : null}
                      Sign off and issue report
                    </button>
                  </div>
                )}
                {status === "COMPLETED" && report?.generated_at && (
                  <p className="issued">Report issued {new Date(report.generated_at).toLocaleString()} · run <span className="num">{runId}</span></p>
                )}
              </div>

              <aside className="result__side">
                <h2 className="section-title">Audit trail</h2>
                <Tracker stageEvents={stageEvents} status={status} compact />
              </aside>
            </div>
          </section>
        )}
      </main>
    </div>
  );
}

function RunHeading({ title, runId }) {
  return (
    <div className="runhead">
      <h1>{title}</h1>
      {runId && <span className="num runhead__id">{runId}</span>}
    </div>
  );
}

function Dropzone({ file, onFile }) {
  const [over, setOver] = useState(false);
  const input = useRef(null);
  return (
    <div
      className={`drop ${over ? "drop--over" : ""} ${file ? "drop--has" : ""}`}
      role="button"
      tabIndex={0}
      onClick={() => input.current?.click()}
      onKeyDown={(e) => (e.key === "Enter" || e.key === " ") && input.current?.click()}
      onDragOver={(e) => { e.preventDefault(); setOver(true); }}
      onDragLeave={() => setOver(false)}
      onDrop={(e) => { e.preventDefault(); setOver(false); const f = e.dataTransfer.files?.[0]; if (f) onFile(f); }}
    >
      <input ref={input} type="file" accept="application/pdf,.pdf" hidden onChange={(e) => e.target.files?.[0] && onFile(e.target.files[0])} />
      {file ? (
        <span className="drop__file"><FileText size={18} /> {file.name}</span>
      ) : (
        <span className="drop__empty"><Upload size={18} /> Drop a protocol PDF here, or choose a file</span>
      )}
    </div>
  );
}
