import { formatDuration } from "../lib.js";

// One ruled band of headline figures (not a row of cards). The manual
// baseline is entered live from the client's own estimate — the comparison
// only appears once they give a number, so nothing here is assumed.
export default function SummaryBand({ summary, elapsed, isReplay, baselineHours, onBaseline }) {
  const automated = formatDuration(elapsed);
  const saved =
    baselineHours > 0 && elapsed != null ? Math.max(0, baselineHours - elapsed / 3600) : null;

  return (
    <dl className="band">
      <div className="band__item">
        <dt>Automated first pass</dt>
        <dd className="band__value num">{automated ?? (isReplay ? "Recorded run" : "—")}</dd>
        <dd className="band__sub">
          {isReplay && <span className="band__note">Timing is measured on live runs only.</span>}
          <label className="baseline">
            Your team's manual review
            <input
              type="number"
              min="0"
              step="1"
              inputMode="decimal"
              placeholder="hours"
              value={baselineHours || ""}
              onChange={(e) => onBaseline(Number(e.target.value) || 0)}
              aria-label="Your team's manual review time in hours"
            />
            h
          </label>
          {saved != null && <span className="band__delta num">≈ {saved.toFixed(1)} reviewer hours returned</span>}
        </dd>
      </div>

      <div className="band__item">
        <dt>Deterministic checks</dt>
        <dd className="band__value num">{summary.rules ? `${summary.rules.passed} / ${summary.rules.run}` : "—"}</dd>
        <dd className="band__sub">passed, run without AI</dd>
      </div>

      {summary.coverage ? (
        <div className="band__item">
          <dt>Regulatory requirements checked</dt>
          <dd className="band__value num">{summary.coverage.requirements_checked}</dd>
          <dd className="band__sub">
            {summary.coverage.satisfied} satisfied, {summary.coverage.gap} gap, {summary.coverage.unclear} to verify
            {summary.coverage.not_assessed ? <span className="band__warn">, {summary.coverage.not_assessed} not assessed</span> : null}
          </dd>
        </div>
      ) : (
        <div className="band__item">
          <dt>Findings with a regulatory citation</dt>
          <dd className="band__value num">{summary.citations}</dd>
          <dd className="band__sub">{summary.frameworks.length ? summary.frameworks.join(", ") : "no framework cited"}</dd>
        </div>
      )}

      <div className="band__item">
        <dt>Highest open risk</dt>
        <dd className={`band__value risk risk--${summary.openLevel.toLowerCase().replace(/\s+/g, "-")}`}>{summary.openLevel}</dd>
        <dd className="band__sub">
          {summary.flagsTotal} item{summary.flagsTotal === 1 ? "" : "s"} for review
          {summary.contradictions ? `, ${summary.contradictions} internal contradiction${summary.contradictions === 1 ? "" : "s"}` : ""}
        </dd>
      </div>
    </dl>
  );
}
