// Shared helpers for the executive UI. No React here — plain functions,
// so the derivation behind every number on screen is easy to audit.

// Production: nginx serves the UI and proxies /api/* to uvicorn on the same
// origin (deploy/nginx.conf) — no CORS, no mixed-content block over HTTPS.
// Dev: vite.config.js proxies /api to localhost:8000. Override with
// VITE_API_HOST only for a split UI/API deployment.
export const API_HOST = import.meta.env.VITE_API_HOST ?? "/api";

// Mirrors backend graph/stage_summaries.py STAGE_META (keep in sync),
// grouped into four phases a non-engineer can follow during a demo.
export const PHASES = [
  {
    key: "read",
    title: "Read the protocol",
    plain: "Parses the PDF and pulls out the trial's structured facts.",
    stages: [
      [1, "Parse document"],
      [2, "Learn this sponsor's field labels"],
      [3, "Extract trial facts"],
      [4, "Validate extraction"],
    ],
  },
  {
    key: "frame",
    title: "Establish the regulatory frame",
    plain: "Checks internal consistency, decides which authority applies, runs fixed rules.",
    stages: [
      [5, "Internal consistency check"],
      [6, "Determine jurisdiction"],
      [7, "Deterministic rule checks"],
    ],
  },
  {
    key: "reason",
    title: "Compare against regulation",
    plain: "Retrieves the applicable regulatory text and tests the protocol against it.",
    stages: [
      [8, "Retrieve regulatory text"],
      [9, "Compliance analysis"],
      [10, "Verify every citation"],
      [11, "Cross-section contradiction check"],
    ],
  },
  {
    key: "signoff",
    title: "Reviewer sign-off",
    plain: "Pauses for a named reviewer, records each decision, issues the report.",
    stages: [
      [12, "Awaiting reviewer"],
      [13, "Record decisions"],
      [14, "Issue report"],
    ],
  },
];

export const TOTAL_STAGES = 14;

// Which framework a citation belongs to, from its reference string.
export function frameworkOf(ref) {
  const r = (ref || "").toLowerCase();
  if (!r || r.startsWith("n/a")) return "Process";
  if (r.includes("cfr") || r.includes("fda")) return "FDA";
  if (r.includes("536/2014") || r.includes("eu clinical") || r.includes("ema") || r.includes("directive") || r.startsWith("eu ")) return "EU / EMA";
  if (r.includes("ich") || r.includes("e6")) return "ICH-GCP";
  return "Other";
}

export const SEVERITY_RANK = { high: 0, medium: 1, low: 2 };

// "Verify" = the pipeline's insufficient-evidence notes: it suspects a gap
// but could not confirm absence from the extracted text.
export function flagKind(flag) {
  if (flag.insufficient_evidence) return { key: "verify", label: "Verify" };
  const label = { high: "High", medium: "Medium", low: "Low" }[flag.severity] || "Low";
  return { key: flag.severity || "low", label };
}

// Mirrors confidence/scoring.py (default 0.3/0.3/0.4 weights).
export function confidenceOf(flag) {
  if (flag.final_confidence != null) return flag.final_confidence;
  if (flag.source === "rule_engine") return 1;
  const e = flag.extraction_confidence ?? 0.5;
  const r = flag.retrieval_score ?? 0.5;
  const l = flag.llm_certainty ?? 0.5;
  return 0.3 * e + 0.3 * r + 0.4 * l;
}

export function sortFlags(flags) {
  return [...(flags || [])].sort(
    (a, b) =>
      Number(!!a.insufficient_evidence) - Number(!!b.insufficient_evidence) ||
      (SEVERITY_RANK[a.severity] ?? 9) - (SEVERITY_RANK[b.severity] ?? 9)
  );
}

// "6/7 rule(s) passed" -> {passed: 6, run: 7}
export function parseRuleSummary(stageHistory) {
  const s = stageHistory?.[7]?.summary || stageHistory?.["7"]?.summary || "";
  const m = s.match(/(\d+)\s*\/\s*(\d+)/);
  return m ? { passed: Number(m[1]), run: Number(m[2]) } : null;
}

// Headline figures. Every number is computed from the API response —
// nothing invented. The manual baseline is typed in by the presenter from
// the client's own estimate; it is never defaulted.
export function summarize({ review, report, decisions }) {
  const src = report || review || {};
  const flags = src.flags || [];
  const rules = report?.rule_engine_summary
    ? { passed: report.rule_engine_summary.checks_passed, run: report.rule_engine_summary.checks_run }
    : parseRuleSummary(src.stage_history);

  const open = flags.filter((f) => (decisions?.[f.flag_id] || f.human_decision) !== "reject");
  let openLevel = "None";
  if (open.some((f) => !f.insufficient_evidence && f.severity === "high")) openLevel = "High";
  else if (open.some((f) => !f.insufficient_evidence && f.severity === "medium")) openLevel = "Medium";
  else if (open.some((f) => !f.insufficient_evidence)) openLevel = "Low";
  else if (open.length) openLevel = "Verify only";

  const cited = flags.filter((f) => !["Process", "Other"].includes(frameworkOf(f.regulation_reference)));
  const frameworks = [...new Set(cited.map((f) => frameworkOf(f.regulation_reference)))];

  const stageWarnings = Object.values(src.stage_history || {})
    .filter((s) => /could not complete/i.test(s.summary || ""))
    .map((s) => `${s.label}: ${s.summary}`);

  // Requirement-by-requirement verdicts (newer runs). Older runs and the
  // recorded fixture don't have it — the UI falls back to citation counts.
  const coverage = src.compliance_coverage && src.compliance_coverage.requirements_checked ? src.compliance_coverage : null;

  return {
    coverage,
    flagsTotal: flags.length,
    openLevel,
    citations: cited.length,
    frameworks,
    rules,
    contradictions: (src.contradictions || []).length,
    warnings: [...(report?.analysis_warnings || []), ...stageWarnings],
  };
}

export function formatDuration(sec) {
  if (sec == null || !isFinite(sec)) return null;
  const m = Math.floor(sec / 60);
  const s = Math.round(sec % 60);
  if (m >= 60) return `${Math.floor(m / 60)} h ${m % 60} min`;
  if (m === 0) return `${s} s`;
  return `${m} min ${String(s).padStart(2, "0")} s`;
}

export function downloadJson(obj, filename) {
  const blob = new Blob([JSON.stringify(obj, null, 1)], { type: "application/json" });
  const url = URL.createObjectURL(blob);
  const a = document.createElement("a");
  a.href = url;
  a.download = filename;
  a.click();
  URL.revokeObjectURL(url);
}
