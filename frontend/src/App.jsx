import { useState, useRef, useCallback, useEffect } from "react";
import { Upload, FileText, CheckCircle2, XCircle, AlertTriangle, ChevronRight, Loader2 } from "lucide-react";

const API_HOST = "http://localhost:8000";

// Matches backend graph/stage_summaries.py STAGE_META exactly — keep in sync.
const STAGES = [
  { num: 1, label: "Parse PDF" },
  { num: 2, label: "Discovery" },
  { num: 3, label: "Structured Extraction" },
  { num: 4, label: "Schema Validation" },
  { num: 5, label: "Contradiction Check" },
  { num: 6, label: "Jurisdiction" },
  { num: 7, label: "Rule Engine" },
  { num: 8, label: "Regulatory Retrieval" },
  { num: 9, label: "Compliance Analysis" },
  { num: 10, label: "Evidence Verification" },
  { num: 11, label: "Deep Contradiction Check" },
  { num: 12, label: "Human Review" },
  { num: 13, label: "Record Feedback" },
  { num: 14, label: "Report Generation" },
];

const SEVERITY_STYLE = {
  high: { bg: "#FBEAE9", fg: "#B3261E", label: "HIGH" },
  medium: { bg: "#FBF3E0", fg: "#9A6700", label: "MEDIUM" },
  low: { bg: "#EEF0F3", fg: "#5B6472", label: "LOW" },
};

function flagVisual(flag) {
  if (flag.insufficient_evidence) return { bg: "#EEF0F3", fg: "#5B6472", label: "NOTE" };
  return SEVERITY_STYLE[flag.severity] || SEVERITY_STYLE.low;
}

function Mono({ children, style }) {
  return (
    <span style={{ fontFamily: "ui-monospace, SFMono-Regular, 'Cascadia Code', Menlo, monospace", ...style }}>
      {children}
    </span>
  );
}

function StatusDot({ state }) {
  const color = state === "done" ? "#1B7A4A" : state === "active" ? "#0B7285" : state === "error" ? "#B3261E" : "#C9CED6";
  return (
    <span style={{ position: "relative", display: "inline-flex", width: 10, height: 10, flexShrink: 0 }}>
      <span style={{ width: 10, height: 10, borderRadius: "50%", background: color, display: "block" }} />
      {state === "active" && (
        <span style={{ position: "absolute", inset: 0, borderRadius: "50%", background: color, animation: "sentinel-pulse 1.4s ease-out infinite" }} />
      )}
    </span>
  );
}

// stageEvents: { [stageNum]: { summary: string } } — populated live from SSE.
function PipelineLedger({ stageEvents, status }) {
  const completedNums = Object.keys(stageEvents).map(Number);
  const maxCompleted = completedNums.length ? Math.max(...completedNums) : 0;

  return (
    <div style={{ borderLeft: "2px solid #E3E7EC", marginLeft: 5, paddingLeft: 24 }}>
      {STAGES.map((s) => {
        const done = !!stageEvents[s.num];
        const isNext = !done && s.num === maxCompleted + 1 && (status === "RUNNING" || status === "PENDING");
        const state = done ? "done" : isNext ? "active" : "pending";

        return (
          <div key={s.num} style={{ position: "relative", paddingBottom: 20, display: "flex", alignItems: "baseline", gap: 12, flexWrap: "wrap" }}>
            <span style={{ position: "absolute", left: -29, top: 4 }}>
              <StatusDot state={state} />
            </span>
            <Mono style={{ fontSize: 11, letterSpacing: "0.06em", color: state === "pending" ? "#B7BDC6" : "#14213D", fontWeight: state === "active" ? 700 : 500 }}>
              {String(s.num).padStart(2, "0")}·{s.label.toUpperCase()}
            </Mono>
            {done && (
              <span style={{ fontSize: 12, color: "#5B6472" }}>{stageEvents[s.num].summary}</span>
            )}
            {isNext && (
              <span style={{ fontSize: 11, color: "#0B7285", display: "inline-flex", alignItems: "center", gap: 4 }}>
                <Loader2 size={11} style={{ animation: "sentinel-spin 1s linear infinite" }} /> in progress
              </span>
            )}
          </div>
        );
      })}
    </div>
  );
}

function FlagCard({ flag, decision, comment, onDecision, onComment, readOnly }) {
  const visual = flagVisual(flag);
  return (
    <div style={{ border: "1px solid #E3E7EC", borderRadius: 6, background: "#fff", overflow: "hidden" }}>
      <div style={{ padding: "16px 18px", borderBottom: "1px solid #F0F2F4" }}>
        <div style={{ display: "flex", alignItems: "center", gap: 10, marginBottom: 8 }}>
          <span style={{ background: visual.bg, color: visual.fg, fontSize: 10.5, fontWeight: 700, letterSpacing: "0.06em", padding: "3px 8px", borderRadius: 3 }}>
            {visual.label}
          </span>
          <Mono style={{ fontSize: 10.5, color: "#9AA1AC" }}>{flag.flag_id}</Mono>
        </div>
        <p style={{ margin: 0, fontSize: 14.5, color: "#14213D", fontWeight: 600, lineHeight: 1.4 }}>{flag.issue}</p>
      </div>

      <div style={{ padding: "14px 18px", display: "flex", flexDirection: "column", gap: 10 }}>
        {flag.regulation_reference && (
          <div>
            <div style={{ fontSize: 10.5, color: "#9AA1AC", fontWeight: 600, letterSpacing: "0.05em", marginBottom: 3 }}>REGULATORY BASIS</div>
            <Mono style={{ fontSize: 12, color: "#14213D" }}>{flag.regulation_reference}</Mono>
          </div>
        )}
        {flag.supporting_quote && (
          <div style={{ borderLeft: "3px solid #E3E7EC", paddingLeft: 10 }}>
            <div style={{ fontSize: 10.5, color: "#9AA1AC", fontWeight: 600, letterSpacing: "0.05em", marginBottom: 3 }}>CITED TEXT</div>
            <p style={{ margin: 0, fontSize: 12.5, color: "#4A5261", fontStyle: "italic", lineHeight: 1.5 }}>&ldquo;{flag.supporting_quote}&rdquo;</p>
          </div>
        )}
        {flag.recommendation && (
          <div>
            <div style={{ fontSize: 10.5, color: "#9AA1AC", fontWeight: 600, letterSpacing: "0.05em", marginBottom: 3 }}>RECOMMENDATION</div>
            <p style={{ margin: 0, fontSize: 13, color: "#3A414D", lineHeight: 1.5 }}>{flag.recommendation}</p>
          </div>
        )}
        <div style={{ display: "flex", gap: 14, fontSize: 11, color: "#9AA1AC", paddingTop: 2 }}>
          {flag.llm_certainty != null && <Mono>certainty {flag.llm_certainty.toFixed(2)}</Mono>}
          {flag.retrieval_score != null && <Mono>retrieval {flag.retrieval_score.toFixed(2)}</Mono>}
        </div>
      </div>

      {!readOnly && (
        <div style={{ padding: "12px 18px", background: "#FAFBFC", borderTop: "1px solid #F0F2F4", display: "flex", flexDirection: "column", gap: 8 }}>
          <div style={{ display: "flex", gap: 8 }}>
            <button
              onClick={() => onDecision(flag.flag_id, "approve")}
              style={{
                flex: 1, padding: "8px 12px", borderRadius: 5, border: "1px solid " + (decision === "approve" ? "#1B7A4A" : "#D8DCE2"),
                background: decision === "approve" ? "#1B7A4A" : "#fff", color: decision === "approve" ? "#fff" : "#3A414D",
                fontSize: 12.5, fontWeight: 600, cursor: "pointer", display: "flex", alignItems: "center", justifyContent: "center", gap: 6,
              }}
            >
              <CheckCircle2 size={14} /> Approve
            </button>
            <button
              onClick={() => onDecision(flag.flag_id, "reject")}
              style={{
                flex: 1, padding: "8px 12px", borderRadius: 5, border: "1px solid " + (decision === "reject" ? "#B3261E" : "#D8DCE2"),
                background: decision === "reject" ? "#B3261E" : "#fff", color: decision === "reject" ? "#fff" : "#3A414D",
                fontSize: 12.5, fontWeight: 600, cursor: "pointer", display: "flex", alignItems: "center", justifyContent: "center", gap: 6,
              }}
            >
              <XCircle size={14} /> Reject
            </button>
          </div>
          <textarea
            placeholder="Optional comment..."
            value={comment || ""}
            onChange={(e) => onComment(flag.flag_id, e.target.value)}
            style={{ width: "100%", boxSizing: "border-box", fontSize: 12.5, padding: "8px 10px", borderRadius: 5, border: "1px solid #D8DCE2", resize: "vertical", minHeight: 34, fontFamily: "inherit" }}
          />
        </div>
      )}
      {readOnly && flag.human_decision && flag.human_decision !== "not_reviewed" && (
        <div style={{ padding: "10px 18px", background: "#FAFBFC", borderTop: "1px solid #F0F2F4" }}>
          <span style={{ fontSize: 11, fontWeight: 700, letterSpacing: "0.05em", color: flag.human_decision === "approve" ? "#1B7A4A" : "#B3261E" }}>
            {flag.human_decision === "approve" ? "✓ APPROVED BY REVIEWER" : "✕ REJECTED BY REVIEWER"}
          </span>
        </div>
      )}
    </div>
  );
}

export default function SentinelGCP() {
  const [file, setFile] = useState(null);
  const [dragOver, setDragOver] = useState(false);
  const [runId, setRunId] = useState(null);
  const [runStatus, setRunStatus] = useState(null); // PENDING | RUNNING | PAUSED | COMPLETED | FAILED
  const [stageEvents, setStageEvents] = useState({}); // { [stageNum]: {label, summary} }
  const [pausedData, setPausedData] = useState(null);
  const [report, setReport] = useState(null);
  const [failDetail, setFailDetail] = useState(null);
  const [decisions, setDecisions] = useState({});
  const [comments, setComments] = useState({});
  const [submitting, setSubmitting] = useState(false);
  const [error, setError] = useState(null);
  const fileInputRef = useRef(null);
  const esRef = useRef(null);

  const fetchPaused = useCallback(async (id) => {
    const res = await fetch(`${API_HOST}/review/${id}`);
    setPausedData(await res.json());
  }, []);

  const fetchReport = useCallback(async (id) => {
    const res = await fetch(`${API_HOST}/report/${id}`);
    setReport(await res.json());
  }, []);

  const connectStream = useCallback((id) => {
    if (esRef.current) esRef.current.close();
    const es = new EventSource(`${API_HOST}/runs/${id}/events`);
    esRef.current = es;

    es.onmessage = (msg) => {
      const event = JSON.parse(msg.data);
      if (event.type === "stage_completed") {
        setStageEvents((prev) => ({ ...prev, [event.stage]: { label: event.label, summary: event.summary } }));
      } else if (event.type === "run_paused") {
        setRunStatus("PAUSED");
        fetchPaused(id);
        es.close();
      } else if (event.type === "run_completed") {
        setRunStatus("COMPLETED");
        fetchReport(id);
        es.close();
      } else if (event.type === "run_failed") {
        setRunStatus("FAILED");
        setFailDetail(event.detail || "No detail available.");
        es.close();
      }
    };

    es.onerror = () => {
      // EventSource auto-reconnects by default; if the run already
      // reached a terminal state server-side, the reconnect will get
      // the "already_terminal" event and close cleanly. If the server
      // itself is down, surface that rather than retrying silently forever.
      setError(`Lost connection to ${API_HOST} — is the server still running?`);
    };
  }, [fetchPaused, fetchReport]);

  useEffect(() => {
    if (runId) {
      setRunStatus("RUNNING");
      connectStream(runId);
    }
    return () => { if (esRef.current) esRef.current.close(); };
  }, [runId, connectStream]);

  const handleUpload = async () => {
    if (!file) return;
    setError(null);
    const formData = new FormData();
    formData.append("file", file);
    try {
      const res = await fetch(`${API_HOST}/analyze`, { method: "POST", body: formData });
      if (!res.ok) {
        const body = await res.json().catch(() => ({}));
        throw new Error(body.detail ? JSON.stringify(body.detail) : `HTTP ${res.status}`);
      }
      const data = await res.json();
      setRunId(data.run_id);
    } catch (e) {
      setError(`Upload failed: ${e.message}. Confirm ${API_HOST} is running and CORS is enabled.`);
    }
  };

  const submitReview = async () => {
    setSubmitting(true);
    setError(null);
    const payload = {
      decisions: Object.entries(decisions).map(([flag_id, decision]) => ({ flag_id, decision, comment: comments[flag_id] || null })),
    };
    try {
      const res = await fetch(`${API_HOST}/review/${runId}`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(payload),
      });
      if (!res.ok) {
        const body = await res.json().catch(() => ({}));
        throw new Error(body.detail ? JSON.stringify(body.detail) : `HTTP ${res.status}`);
      }
      setRunStatus("RUNNING");
      setPausedData(null);
      connectStream(runId); // reconnect — human_review_gate/record_feedback/generate_report events still to come
    } catch (e) {
      setError(`Review submission failed: ${e.message}`);
    } finally {
      setSubmitting(false);
    }
  };

  const reset = () => {
    if (esRef.current) esRef.current.close();
    setFile(null); setRunId(null); setRunStatus(null); setStageEvents({});
    setPausedData(null); setReport(null); setFailDetail(null);
    setDecisions({}); setComments({}); setError(null);
  };

  const allDecided = pausedData?.flags?.length > 0 && pausedData.flags.every((f) => decisions[f.flag_id]);

  return (
    <div style={{ minHeight: "100vh", background: "#F7F8FA", fontFamily: "-apple-system, BlinkMacSystemFont, 'Segoe UI', Helvetica, Arial, sans-serif", color: "#14213D" }}>
      <style>{`
        @keyframes sentinel-pulse { 0% { transform: scale(1); opacity: 0.6; } 100% { transform: scale(2.4); opacity: 0; } }
        @keyframes sentinel-spin { to { transform: rotate(360deg); } }
        * { box-sizing: border-box; }
      `}</style>

      <header style={{ borderBottom: "1px solid #E3E7EC", background: "#fff" }}>
        <div style={{ maxWidth: 900, margin: "0 auto", padding: "20px 24px", display: "flex", alignItems: "baseline", justifyContent: "space-between" }}>
          <div style={{ display: "flex", alignItems: "baseline", gap: 10 }}>
            <Mono style={{ fontSize: 17, fontWeight: 700, letterSpacing: "-0.01em" }}>SENTINEL·GCP</Mono>
            <span style={{ fontSize: 12, color: "#9AA1AC" }}>Clinical Trial Protocol Compliance Analysis</span>
          </div>
          {runId && (
            <button onClick={reset} style={{ fontSize: 12, color: "#0B7285", background: "none", border: "none", cursor: "pointer", fontWeight: 600 }}>
              ← New analysis
            </button>
          )}
        </div>
      </header>

      <main style={{ maxWidth: 900, margin: "0 auto", padding: "40px 24px 80px" }}>
        {error && (
          <div style={{ background: "#FBEAE9", border: "1px solid #F0C4C1", borderRadius: 6, padding: "12px 16px", marginBottom: 24, fontSize: 13, color: "#8A1E17", display: "flex", gap: 10, alignItems: "start" }}>
            <AlertTriangle size={16} style={{ flexShrink: 0, marginTop: 1 }} />
            <span>{error}</span>
          </div>
        )}

        {!runId && (
          <div>
            <h1 style={{ fontSize: 22, fontWeight: 700, marginBottom: 6 }}>Analyze a protocol</h1>
            <p style={{ fontSize: 14, color: "#5B6472", marginBottom: 28, lineHeight: 1.5 }}>
              Upload a clinical trial protocol PDF. Sentinel-GCP checks it against deterministic
              rules and retrieved FDA / EMA / ICH-GCP regulatory text, with every AI-generated
              finding independently verified for groundedness and applicability before it reaches you.
            </p>
            <div
              onDragOver={(e) => { e.preventDefault(); setDragOver(true); }}
              onDragLeave={() => setDragOver(false)}
              onDrop={(e) => { e.preventDefault(); setDragOver(false); if (e.dataTransfer.files[0]) setFile(e.dataTransfer.files[0]); }}
              onClick={() => fileInputRef.current?.click()}
              style={{ border: `2px dashed ${dragOver ? "#0B7285" : "#D8DCE2"}`, borderRadius: 8, padding: "48px 24px", textAlign: "center", cursor: "pointer", background: dragOver ? "#EFF7F8" : "#fff", transition: "all 0.15s" }}
            >
              <input ref={fileInputRef} type="file" accept=".pdf" style={{ display: "none" }} onChange={(e) => setFile(e.target.files[0])} />
              {file ? (
                <div style={{ display: "flex", alignItems: "center", justifyContent: "center", gap: 10 }}>
                  <FileText size={20} color="#0B7285" />
                  <span style={{ fontSize: 14, fontWeight: 600 }}>{file.name}</span>
                </div>
              ) : (
                <div>
                  <Upload size={22} color="#9AA1AC" style={{ marginBottom: 10 }} />
                  <p style={{ margin: 0, fontSize: 13.5, color: "#5B6472" }}>Drop a protocol PDF here, or click to browse</p>
                </div>
              )}
            </div>
            <button
              onClick={handleUpload}
              disabled={!file}
              style={{ marginTop: 20, width: "100%", padding: "12px", borderRadius: 6, border: "none", background: file ? "#0B7285" : "#E3E7EC", color: file ? "#fff" : "#9AA1AC", fontSize: 14, fontWeight: 700, cursor: file ? "pointer" : "not-allowed" }}
            >
              Run analysis
            </button>
          </div>
        )}

        {runId && (runStatus === "PENDING" || runStatus === "RUNNING") && (
          <div>
            <div style={{ display: "flex", alignItems: "center", gap: 8, marginBottom: 4 }}>
              <h1 style={{ fontSize: 20, fontWeight: 700, margin: 0 }}>Processing</h1>
              <Mono style={{ fontSize: 12, color: "#9AA1AC" }}>{runId}</Mono>
            </div>
            <p style={{ fontSize: 13, color: "#5B6472", marginBottom: 32 }}>
              Live pipeline progress — updates as each stage completes. Document parsing can take
              several minutes on large or table-heavy protocols.
            </p>
            <PipelineLedger stageEvents={stageEvents} status={runStatus} />
          </div>
        )}

        {runId && runStatus === "FAILED" && (
          <div>
            <div style={{ display: "flex", alignItems: "center", gap: 8, marginBottom: 16 }}>
              <XCircle size={20} color="#B3261E" />
              <h1 style={{ fontSize: 20, fontWeight: 700, margin: 0, color: "#B3261E" }}>Analysis failed</h1>
            </div>
            <div style={{ background: "#fff", border: "1px solid #E3E7EC", borderRadius: 6, padding: 16, marginBottom: 20 }}>
              <Mono style={{ fontSize: 12, color: "#5B6472", whiteSpace: "pre-wrap" }}>{failDetail || "No detail available."}</Mono>
            </div>
            <PipelineLedger stageEvents={stageEvents} status={runStatus} />
          </div>
        )}

        {runId && runStatus === "PAUSED" && pausedData && (
          <div>
            <div style={{ marginBottom: 28 }}>
              <div style={{ display: "flex", alignItems: "baseline", gap: 10, marginBottom: 4 }}>
                <h1 style={{ fontSize: 20, fontWeight: 700, margin: 0 }}>{pausedData.trial_identifier}</h1>
                <span style={{ fontSize: 12.5, color: "#9AA1AC" }}>Jurisdiction: {pausedData.jurisdiction}</span>
              </div>
              <p style={{ fontSize: 13, color: "#5B6472", margin: 0 }}>
                {pausedData.flags?.length || 0} item{pausedData.flags?.length === 1 ? "" : "s"} awaiting your review.
              </p>
            </div>
            <div style={{ display: "flex", flexDirection: "column", gap: 14, marginBottom: 28 }}>
              {pausedData.flags?.map((flag) => (
                <FlagCard
                  key={flag.flag_id} flag={flag}
                  decision={decisions[flag.flag_id]} comment={comments[flag.flag_id]}
                  onDecision={(id, d) => setDecisions((prev) => ({ ...prev, [id]: d }))}
                  onComment={(id, c) => setComments((prev) => ({ ...prev, [id]: c }))}
                />
              ))}
            </div>
            <button
              onClick={submitReview}
              disabled={!allDecided || submitting}
              style={{ width: "100%", padding: "13px", borderRadius: 6, border: "none", background: allDecided ? "#14213D" : "#E3E7EC", color: allDecided ? "#fff" : "#9AA1AC", fontSize: 14, fontWeight: 700, cursor: allDecided ? "pointer" : "not-allowed", display: "flex", alignItems: "center", justifyContent: "center", gap: 8 }}
            >
              {submitting ? <Loader2 size={15} style={{ animation: "sentinel-spin 1s linear infinite" }} /> : <ChevronRight size={15} />}
              {allDecided ? "Submit review & resume" : `Decide on all ${pausedData.flags?.length} item(s) to continue`}
            </button>
          </div>
        )}

        {runId && runStatus === "COMPLETED" && report && (
          <div>
            <div style={{ marginBottom: 28 }}>
              <div style={{ display: "flex", alignItems: "center", gap: 8, marginBottom: 6 }}>
                <CheckCircle2 size={18} color="#1B7A4A" />
                <h1 style={{ fontSize: 20, fontWeight: 700, margin: 0 }}>{report.trial_identifier}</h1>
              </div>
              <p style={{ fontSize: 13, color: "#5B6472", margin: 0 }}>{report.sponsor} · Phase {report.phase} · {report.jurisdiction}</p>
            </div>
            <div style={{ display: "grid", gridTemplateColumns: "repeat(3, 1fr)", gap: 12, marginBottom: 28 }}>
              {[
                { label: "RULE CHECKS", value: `${report.rule_engine_summary?.checks_passed}/${report.rule_engine_summary?.checks_run}`, sub: "passed" },
                { label: "COMPLIANCE", value: report.agent_2_summary?.flags_raised, sub: "findings raised" },
                { label: "CONTRADICTIONS", value: (report.contradiction_summary?.early_check_findings || 0) + (report.contradiction_summary?.deep_check_findings || 0), sub: "unresolved" },
              ].map((stat) => (
                <div key={stat.label} style={{ background: "#fff", border: "1px solid #E3E7EC", borderRadius: 6, padding: "14px 16px" }}>
                  <div style={{ fontSize: 10, color: "#9AA1AC", fontWeight: 700, letterSpacing: "0.05em", marginBottom: 6 }}>{stat.label}</div>
                  <div style={{ fontSize: 22, fontWeight: 700 }}>{stat.value}</div>
                  <div style={{ fontSize: 11, color: "#9AA1AC" }}>{stat.sub}</div>
                </div>
              ))}import { useState, useRef, useCallback, useEffect } from "react";
import { Upload, FileText, CheckCircle2, XCircle, AlertTriangle, ChevronRight, Loader2 } from "lucide-react";

const API_HOST = "http://localhost:8000";

// Matches backend graph/stage_summaries.py STAGE_META exactly — keep in sync.
const STAGES = [
  { num: 1, label: "Parse PDF" },
  { num: 2, label: "Discovery" },
  { num: 3, label: "Structured Extraction" },
  { num: 4, label: "Schema Validation" },
  { num: 5, label: "Contradiction Check" },
  { num: 6, label: "Jurisdiction" },
  { num: 7, label: "Rule Engine" },
  { num: 8, label: "Regulatory Retrieval" },
  { num: 9, label: "Compliance Analysis" },
  { num: 10, label: "Evidence Verification" },
  { num: 11, label: "Deep Contradiction Check" },
  { num: 12, label: "Human Review" },
  { num: 13, label: "Record Feedback" },
  { num: 14, label: "Report Generation" },
];

const SEVERITY_STYLE = {
  high: { bg: "#FBEAE9", fg: "#B3261E", label: "HIGH" },
  medium: { bg: "#FBF3E0", fg: "#9A6700", label: "MEDIUM" },
  low: { bg: "#EEF0F3", fg: "#5B6472", label: "LOW" },
};

function flagVisual(flag) {
  if (flag.insufficient_evidence) return { bg: "#EEF0F3", fg: "#5B6472", label: "NOTE" };
  return SEVERITY_STYLE[flag.severity] || SEVERITY_STYLE.low;
}

function Mono({ children, style }) {
  return (
    <span style={{ fontFamily: "ui-monospace, SFMono-Regular, 'Cascadia Code', Menlo, monospace", ...style }}>
      {children}
    </span>
  );
}

function StatusDot({ state }) {
  const color = state === "done" ? "#1B7A4A" : state === "active" ? "#0B7285" : state === "error" ? "#B3261E" : "#C9CED6";
  return (
    <span style={{ position: "relative", display: "inline-flex", width: 10, height: 10, flexShrink: 0 }}>
      <span style={{ width: 10, height: 10, borderRadius: "50%", background: color, display: "block" }} />
      {state === "active" && (
        <span style={{ position: "absolute", inset: 0, borderRadius: "50%", background: color, animation: "sentinel-pulse 1.4s ease-out infinite" }} />
      )}
    </span>
  );
}

// stageEvents: { [stageNum]: { summary: string } } — populated live from SSE.
function PipelineLedger({ stageEvents, status }) {
  const completedNums = Object.keys(stageEvents).map(Number);
  const maxCompleted = completedNums.length ? Math.max(...completedNums) : 0;

  return (
    <div style={{ borderLeft: "2px solid #E3E7EC", marginLeft: 5, paddingLeft: 24 }}>
      {STAGES.map((s) => {
        const done = !!stageEvents[s.num];
        const isNext = !done && s.num === maxCompleted + 1 && (status === "RUNNING" || status === "PENDING");
        const state = done ? "done" : isNext ? "active" : "pending";

        return (
          <div key={s.num} style={{ position: "relative", paddingBottom: 20, display: "flex", alignItems: "baseline", gap: 12, flexWrap: "wrap" }}>
            <span style={{ position: "absolute", left: -29, top: 4 }}>
              <StatusDot state={state} />
            </span>
            <Mono style={{ fontSize: 11, letterSpacing: "0.06em", color: state === "pending" ? "#B7BDC6" : "#14213D", fontWeight: state === "active" ? 700 : 500 }}>
              {String(s.num).padStart(2, "0")}·{s.label.toUpperCase()}
            </Mono>
            {done && (
              <span style={{ fontSize: 12, color: "#5B6472" }}>{stageEvents[s.num].summary}</span>
            )}
            {isNext && (
              <span style={{ fontSize: 11, color: "#0B7285", display: "inline-flex", alignItems: "center", gap: 4 }}>
                <Loader2 size={11} style={{ animation: "sentinel-spin 1s linear infinite" }} /> in progress
              </span>
            )}
          </div>
        );
      })}
    </div>
  );
}

function FlagCard({ flag, decision, comment, onDecision, onComment, readOnly }) {
  const visual = flagVisual(flag);
  return (
    <div style={{ border: "1px solid #E3E7EC", borderRadius: 6, background: "#fff", overflow: "hidden" }}>
      <div style={{ padding: "16px 18px", borderBottom: "1px solid #F0F2F4" }}>
        <div style={{ display: "flex", alignItems: "center", gap: 10, marginBottom: 8 }}>
          <span style={{ background: visual.bg, color: visual.fg, fontSize: 10.5, fontWeight: 700, letterSpacing: "0.06em", padding: "3px 8px", borderRadius: 3 }}>
            {visual.label}
          </span>
          <Mono style={{ fontSize: 10.5, color: "#9AA1AC" }}>{flag.flag_id}</Mono>
        </div>
        <p style={{ margin: 0, fontSize: 14.5, color: "#14213D", fontWeight: 600, lineHeight: 1.4 }}>{flag.issue}</p>
      </div>

      <div style={{ padding: "14px 18px", display: "flex", flexDirection: "column", gap: 10 }}>
        {flag.regulation_reference && (
          <div>
            <div style={{ fontSize: 10.5, color: "#9AA1AC", fontWeight: 600, letterSpacing: "0.05em", marginBottom: 3 }}>REGULATORY BASIS</div>
            <Mono style={{ fontSize: 12, color: "#14213D" }}>{flag.regulation_reference}</Mono>
          </div>
        )}
        {flag.supporting_quote && (
          <div style={{ borderLeft: "3px solid #E3E7EC", paddingLeft: 10 }}>
            <div style={{ fontSize: 10.5, color: "#9AA1AC", fontWeight: 600, letterSpacing: "0.05em", marginBottom: 3 }}>CITED TEXT</div>
            <p style={{ margin: 0, fontSize: 12.5, color: "#4A5261", fontStyle: "italic", lineHeight: 1.5 }}>&ldquo;{flag.supporting_quote}&rdquo;</p>
          </div>
        )}
        {flag.recommendation && (
          <div>
            <div style={{ fontSize: 10.5, color: "#9AA1AC", fontWeight: 600, letterSpacing: "0.05em", marginBottom: 3 }}>RECOMMENDATION</div>
            <p style={{ margin: 0, fontSize: 13, color: "#3A414D", lineHeight: 1.5 }}>{flag.recommendation}</p>
          </div>
        )}
        <div style={{ display: "flex", gap: 14, fontSize: 11, color: "#9AA1AC", paddingTop: 2 }}>
          {flag.llm_certainty != null && <Mono>certainty {flag.llm_certainty.toFixed(2)}</Mono>}
          {flag.retrieval_score != null && <Mono>retrieval {flag.retrieval_score.toFixed(2)}</Mono>}
        </div>
      </div>

      {!readOnly && (
        <div style={{ padding: "12px 18px", background: "#FAFBFC", borderTop: "1px solid #F0F2F4", display: "flex", flexDirection: "column", gap: 8 }}>
          <div style={{ display: "flex", gap: 8 }}>
            <button
              onClick={() => onDecision(flag.flag_id, "approve")}
              style={{
                flex: 1, padding: "8px 12px", borderRadius: 5, border: "1px solid " + (decision === "approve" ? "#1B7A4A" : "#D8DCE2"),
                background: decision === "approve" ? "#1B7A4A" : "#fff", color: decision === "approve" ? "#fff" : "#3A414D",
                fontSize: 12.5, fontWeight: 600, cursor: "pointer", display: "flex", alignItems: "center", justifyContent: "center", gap: 6,
              }}
            >
              <CheckCircle2 size={14} /> Approve
            </button>
            <button
              onClick={() => onDecision(flag.flag_id, "reject")}
              style={{
                flex: 1, padding: "8px 12px", borderRadius: 5, border: "1px solid " + (decision === "reject" ? "#B3261E" : "#D8DCE2"),
                background: decision === "reject" ? "#B3261E" : "#fff", color: decision === "reject" ? "#fff" : "#3A414D",
                fontSize: 12.5, fontWeight: 600, cursor: "pointer", display: "flex", alignItems: "center", justifyContent: "center", gap: 6,
              }}
            >
              <XCircle size={14} /> Reject
            </button>
          </div>
          <textarea
            placeholder="Optional comment..."
            value={comment || ""}
            onChange={(e) => onComment(flag.flag_id, e.target.value)}
            style={{ width: "100%", boxSizing: "border-box", fontSize: 12.5, padding: "8px 10px", borderRadius: 5, border: "1px solid #D8DCE2", resize: "vertical", minHeight: 34, fontFamily: "inherit" }}
          />
        </div>
      )}
      {readOnly && flag.human_decision && flag.human_decision !== "not_reviewed" && (
        <div style={{ padding: "10px 18px", background: "#FAFBFC", borderTop: "1px solid #F0F2F4" }}>
          <span style={{ fontSize: 11, fontWeight: 700, letterSpacing: "0.05em", color: flag.human_decision === "approve" ? "#1B7A4A" : "#B3261E" }}>
            {flag.human_decision === "approve" ? "✓ APPROVED BY REVIEWER" : "✕ REJECTED BY REVIEWER"}
          </span>
        </div>
      )}
    </div>
  );
}

export default function SentinelGCP() {
  const [file, setFile] = useState(null);
  const [dragOver, setDragOver] = useState(false);
  const [runId, setRunId] = useState(null);
  const [runStatus, setRunStatus] = useState(null); // PENDING | RUNNING | PAUSED | COMPLETED | FAILED
  const [stageEvents, setStageEvents] = useState({}); // { [stageNum]: {label, summary} }
  const [pausedData, setPausedData] = useState(null);
  const [report, setReport] = useState(null);
  const [failDetail, setFailDetail] = useState(null);
  const [decisions, setDecisions] = useState({});
  const [comments, setComments] = useState({});
  const [submitting, setSubmitting] = useState(false);
  const [uploading, setUploading] = useState(false);
  const [error, setError] = useState(null);
  const fileInputRef = useRef(null);
  const esRef = useRef(null);

  const fetchPaused = useCallback(async (id) => {
    const res = await fetch(`${API_HOST}/review/${id}`);
    setPausedData(await res.json());
  }, []);

  const fetchReport = useCallback(async (id) => {
    const res = await fetch(`${API_HOST}/report/${id}`);
    setReport(await res.json());
  }, []);

  const connectStream = useCallback((id) => {
    if (esRef.current) esRef.current.close();
    const es = new EventSource(`${API_HOST}/runs/${id}/events`);
    esRef.current = es;

    es.onmessage = (msg) => {
      const event = JSON.parse(msg.data);
      if (event.type === "stage_completed") {
        setStageEvents((prev) => ({ ...prev, [event.stage]: { label: event.label, summary: event.summary } }));
      } else if (event.type === "run_paused") {
        setRunStatus("PAUSED");
        fetchPaused(id);
        es.close();
      } else if (event.type === "run_completed") {
        setRunStatus("COMPLETED");
        fetchReport(id);
        es.close();
      } else if (event.type === "run_failed") {
        setRunStatus("FAILED");
        setFailDetail(event.detail || "No detail available.");
        es.close();
      }
    };

    es.onerror = () => {
      // EventSource auto-reconnects by default; if the run already
      // reached a terminal state server-side, the reconnect will get
      // the "already_terminal" event and close cleanly. If the server
      // itself is down, surface that rather than retrying silently forever.
      setError(`Lost connection to ${API_HOST} — is the server still running?`);
    };
  }, [fetchPaused, fetchReport]);

  useEffect(() => {
    if (runId) {
      setRunStatus("RUNNING");
      connectStream(runId);
    }
    return () => { if (esRef.current) esRef.current.close(); };
  }, [runId, connectStream]);

  const handleUpload = async () => {
    if (!file || uploading) return; // re-entrancy guard — this is what was
    // missing before: nothing stopped a double-click (or any repeat call
    // while the first POST /analyze was still in flight) from firing a
    // second upload of the same file. Confirmed in real testing: two
    // run_ids parsing the same 137-page document simultaneously,
    // overwhelming the server.
    setUploading(true);
    setError(null);
    const formData = new FormData();
    formData.append("file", file);
    try {
      const res = await fetch(`${API_HOST}/analyze`, { method: "POST", body: formData });
      if (!res.ok) {
        const body = await res.json().catch(() => ({}));
        throw new Error(body.detail ? JSON.stringify(body.detail) : `HTTP ${res.status}`);
      }
      const data = await res.json();
      setRunId(data.run_id);
    } catch (e) {
      setError(`Upload failed: ${e.message}. Confirm ${API_HOST} is running and CORS is enabled.`);
    } finally {
      setUploading(false);
    }
  };

  const submitReview = async () => {
    setSubmitting(true);
    setError(null);
    const payload = {
      decisions: Object.entries(decisions).map(([flag_id, decision]) => ({ flag_id, decision, comment: comments[flag_id] || null })),
    };
    try {
      const res = await fetch(`${API_HOST}/review/${runId}`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(payload),
      });
      if (!res.ok) {
        const body = await res.json().catch(() => ({}));
        throw new Error(body.detail ? JSON.stringify(body.detail) : `HTTP ${res.status}`);
      }
      setRunStatus("RUNNING");
      setPausedData(null);
      connectStream(runId); // reconnect — human_review_gate/record_feedback/generate_report events still to come
    } catch (e) {
      setError(`Review submission failed: ${e.message}`);
    } finally {
      setSubmitting(false);
    }
  };

  const reset = () => {
    if (esRef.current) esRef.current.close();
    setFile(null); setRunId(null); setRunStatus(null); setStageEvents({});
    setPausedData(null); setReport(null); setFailDetail(null);
    setDecisions({}); setComments({}); setError(null);
  };

  const allDecided = pausedData?.flags?.length > 0 && pausedData.flags.every((f) => decisions[f.flag_id]);

  return (
    <div style={{ minHeight: "100vh", background: "#F7F8FA", fontFamily: "-apple-system, BlinkMacSystemFont, 'Segoe UI', Helvetica, Arial, sans-serif", color: "#14213D" }}>
      <style>{`
        @keyframes sentinel-pulse { 0% { transform: scale(1); opacity: 0.6; } 100% { transform: scale(2.4); opacity: 0; } }
        @keyframes sentinel-spin { to { transform: rotate(360deg); } }
        * { box-sizing: border-box; }
      `}</style>

      <header style={{ borderBottom: "1px solid #E3E7EC", background: "#fff" }}>
        <div style={{ maxWidth: 900, margin: "0 auto", padding: "20px 24px", display: "flex", alignItems: "baseline", justifyContent: "space-between" }}>
          <div style={{ display: "flex", alignItems: "baseline", gap: 10 }}>
            <Mono style={{ fontSize: 17, fontWeight: 700, letterSpacing: "-0.01em" }}>SENTINEL·GCP</Mono>
            <span style={{ fontSize: 12, color: "#9AA1AC" }}>Clinical Trial Protocol Compliance Analysis</span>
          </div>
          {runId && (
            <button onClick={reset} style={{ fontSize: 12, color: "#0B7285", background: "none", border: "none", cursor: "pointer", fontWeight: 600 }}>
              ← New analysis
            </button>
          )}
        </div>
      </header>

      <main style={{ maxWidth: 900, margin: "0 auto", padding: "40px 24px 80px" }}>
        {error && (
          <div style={{ background: "#FBEAE9", border: "1px solid #F0C4C1", borderRadius: 6, padding: "12px 16px", marginBottom: 24, fontSize: 13, color: "#8A1E17", display: "flex", gap: 10, alignItems: "start" }}>
            <AlertTriangle size={16} style={{ flexShrink: 0, marginTop: 1 }} />
            <span>{error}</span>
          </div>
        )}

        {!runId && (
          <div>
            <h1 style={{ fontSize: 22, fontWeight: 700, marginBottom: 6 }}>Analyze a protocol</h1>
            <p style={{ fontSize: 14, color: "#5B6472", marginBottom: 28, lineHeight: 1.5 }}>
              Upload a clinical trial protocol PDF. Sentinel-GCP checks it against deterministic
              rules and retrieved FDA / EMA / ICH-GCP regulatory text, with every AI-generated
              finding independently verified for groundedness and applicability before it reaches you.
            </p>
            <div
              onDragOver={(e) => { e.preventDefault(); setDragOver(true); }}
              onDragLeave={() => setDragOver(false)}
              onDrop={(e) => { e.preventDefault(); setDragOver(false); if (e.dataTransfer.files[0]) setFile(e.dataTransfer.files[0]); }}
              onClick={() => fileInputRef.current?.click()}
              style={{ border: `2px dashed ${dragOver ? "#0B7285" : "#D8DCE2"}`, borderRadius: 8, padding: "48px 24px", textAlign: "center", cursor: "pointer", background: dragOver ? "#EFF7F8" : "#fff", transition: "all 0.15s" }}
            >
              <input ref={fileInputRef} type="file" accept=".pdf" style={{ display: "none" }} onChange={(e) => setFile(e.target.files[0])} />
              {file ? (
                <div style={{ display: "flex", alignItems: "center", justifyContent: "center", gap: 10 }}>
                  <FileText size={20} color="#0B7285" />
                  <span style={{ fontSize: 14, fontWeight: 600 }}>{file.name}</span>
                </div>
              ) : (
                <div>
                  <Upload size={22} color="#9AA1AC" style={{ marginBottom: 10 }} />
                  <p style={{ margin: 0, fontSize: 13.5, color: "#5B6472" }}>Drop a protocol PDF here, or click to browse</p>
                </div>
              )}
            </div>
            <button
              onClick={handleUpload}
              disabled={!file || uploading}
              style={{ marginTop: 20, width: "100%", padding: "12px", borderRadius: 6, border: "none", background: file && !uploading ? "#0B7285" : "#E3E7EC", color: file && !uploading ? "#fff" : "#9AA1AC", fontSize: 14, fontWeight: 700, cursor: file && !uploading ? "pointer" : "not-allowed", display: "flex", alignItems: "center", justifyContent: "center", gap: 8 }}
            >
              {uploading && <Loader2 size={15} style={{ animation: "sentinel-spin 1s linear infinite" }} />}
              {uploading ? "Uploading..." : "Run analysis"}
            </button>
          </div>
        )}

        {runId && (runStatus === "PENDING" || runStatus === "RUNNING") && (
          <div>
            <div style={{ display: "flex", alignItems: "center", gap: 8, marginBottom: 4 }}>
              <h1 style={{ fontSize: 20, fontWeight: 700, margin: 0 }}>Processing</h1>
              <Mono style={{ fontSize: 12, color: "#9AA1AC" }}>{runId}</Mono>
            </div>
            <p style={{ fontSize: 13, color: "#5B6472", marginBottom: 32 }}>
              Live pipeline progress — updates as each stage completes. Document parsing can take
              several minutes on large or table-heavy protocols.
            </p>
            <PipelineLedger stageEvents={stageEvents} status={runStatus} />
          </div>
        )}

        {runId && runStatus === "FAILED" && (
          <div>
            <div style={{ display: "flex", alignItems: "center", gap: 8, marginBottom: 16 }}>
              <XCircle size={20} color="#B3261E" />
              <h1 style={{ fontSize: 20, fontWeight: 700, margin: 0, color: "#B3261E" }}>Analysis failed</h1>
            </div>
            <div style={{ background: "#fff", border: "1px solid #E3E7EC", borderRadius: 6, padding: 16, marginBottom: 20 }}>
              <Mono style={{ fontSize: 12, color: "#5B6472", whiteSpace: "pre-wrap" }}>{failDetail || "No detail available."}</Mono>
            </div>
            <PipelineLedger stageEvents={stageEvents} status={runStatus} />
          </div>
        )}

        {runId && runStatus === "PAUSED" && pausedData && (
          <div>
            <div style={{ marginBottom: 28 }}>
              <div style={{ display: "flex", alignItems: "baseline", gap: 10, marginBottom: 4 }}>
                <h1 style={{ fontSize: 20, fontWeight: 700, margin: 0 }}>{pausedData.trial_identifier}</h1>
                <span style={{ fontSize: 12.5, color: "#9AA1AC" }}>Jurisdiction: {pausedData.jurisdiction}</span>
              </div>
              <p style={{ fontSize: 13, color: "#5B6472", margin: 0 }}>
                {pausedData.flags?.length || 0} item{pausedData.flags?.length === 1 ? "" : "s"} awaiting your review.
              </p>
            </div>
            <div style={{ display: "flex", flexDirection: "column", gap: 14, marginBottom: 28 }}>
              {pausedData.flags?.map((flag) => (
                <FlagCard
                  key={flag.flag_id} flag={flag}
                  decision={decisions[flag.flag_id]} comment={comments[flag.flag_id]}
                  onDecision={(id, d) => setDecisions((prev) => ({ ...prev, [id]: d }))}
                  onComment={(id, c) => setComments((prev) => ({ ...prev, [id]: c }))}
                />
              ))}
            </div>
            <button
              onClick={submitReview}
              disabled={!allDecided || submitting}
              style={{ width: "100%", padding: "13px", borderRadius: 6, border: "none", background: allDecided ? "#14213D" : "#E3E7EC", color: allDecided ? "#fff" : "#9AA1AC", fontSize: 14, fontWeight: 700, cursor: allDecided ? "pointer" : "not-allowed", display: "flex", alignItems: "center", justifyContent: "center", gap: 8 }}
            >
              {submitting ? <Loader2 size={15} style={{ animation: "sentinel-spin 1s linear infinite" }} /> : <ChevronRight size={15} />}
              {allDecided ? "Submit review & resume" : `Decide on all ${pausedData.flags?.length} item(s) to continue`}
            </button>
          </div>
        )}

        {runId && runStatus === "COMPLETED" && report && (
          <div>
            <div style={{ marginBottom: 28 }}>
              <div style={{ display: "flex", alignItems: "center", gap: 8, marginBottom: 6 }}>
                <CheckCircle2 size={18} color="#1B7A4A" />
                <h1 style={{ fontSize: 20, fontWeight: 700, margin: 0 }}>{report.trial_identifier}</h1>
              </div>
              <p style={{ fontSize: 13, color: "#5B6472", margin: 0 }}>{report.sponsor} · Phase {report.phase} · {report.jurisdiction}</p>
            </div>
            <div style={{ display: "grid", gridTemplateColumns: "repeat(3, 1fr)", gap: 12, marginBottom: 28 }}>
              {[
                { label: "RULE CHECKS", value: `${report.rule_engine_summary?.checks_passed}/${report.rule_engine_summary?.checks_run}`, sub: "passed" },
                { label: "COMPLIANCE", value: report.agent_2_summary?.flags_raised, sub: "findings raised" },
                { label: "CONTRADICTIONS", value: (report.contradiction_summary?.early_check_findings || 0) + (report.contradiction_summary?.deep_check_findings || 0), sub: "unresolved" },
              ].map((stat) => (
                <div key={stat.label} style={{ background: "#fff", border: "1px solid #E3E7EC", borderRadius: 6, padding: "14px 16px" }}>
                  <div style={{ fontSize: 10, color: "#9AA1AC", fontWeight: 700, letterSpacing: "0.05em", marginBottom: 6 }}>{stat.label}</div>
                  <div style={{ fontSize: 22, fontWeight: 700 }}>{stat.value}</div>
                  <div style={{ fontSize: 11, color: "#9AA1AC" }}>{stat.sub}</div>
                </div>
              ))}
            </div>
            <details style={{ marginBottom: 24 }}>
              <summary style={{ fontSize: 12, color: "#0B7285", cursor: "pointer", fontWeight: 600 }}>View full pipeline trace</summary>
              <div style={{ marginTop: 16 }}>
                <PipelineLedger stageEvents={stageEvents} status="COMPLETED" />
              </div>
            </details>
            <h2 style={{ fontSize: 13, fontWeight: 700, letterSpacing: "0.05em", color: "#9AA1AC", marginBottom: 12 }}>FINDINGS</h2>
            <div style={{ display: "flex", flexDirection: "column", gap: 14 }}>
              {report.flags?.map((flag) => <FlagCard key={flag.flag_id} flag={flag} readOnly />)}
            </div>
          </div>
        )}
      </main>
    </div>
  );
}
            </div>
            <details style={{ marginBottom: 24 }}>
              <summary style={{ fontSize: 12, color: "#0B7285", cursor: "pointer", fontWeight: 600 }}>View full pipeline trace</summary>
              <div style={{ marginTop: 16 }}>
                <PipelineLedger stageEvents={stageEvents} status="COMPLETED" />
              </div>
            </details>
            <h2 style={{ fontSize: 13, fontWeight: 700, letterSpacing: "0.05em", color: "#9AA1AC", marginBottom: 12 }}>FINDINGS</h2>
            <div style={{ display: "flex", flexDirection: "column", gap: 14 }}>
              {report.flags?.map((flag) => <FlagCard key={flag.flag_id} flag={flag} readOnly />)}
            </div>
          </div>
        )}
      </main>
    </div>
  );
}