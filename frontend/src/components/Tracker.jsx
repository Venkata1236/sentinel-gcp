import { Check, LoaderCircle } from "lucide-react";
import { PHASES, TOTAL_STAGES, formatDuration } from "../lib.js";

// Live audit tracker: four plain-language phases, each expanding to the
// real pipeline stages with the backend's own one-line summary per stage.
export default function Tracker({ stageEvents, status, elapsed, compact = false }) {
  const done = Object.keys(stageEvents).map(Number);
  const maxDone = done.length ? Math.max(...done) : 0;
  const running = status === "RUNNING" || status === "PENDING";
  const activeStage = running ? maxDone + 1 : null;
  const pct = Math.round((done.length / TOTAL_STAGES) * 100);

  return (
    <section className={`tracker ${compact ? "tracker--compact" : ""}`} aria-live="polite">
      {!compact && (
        <div className="tracker__meter">
          <div className="tracker__bar" role="progressbar" aria-valuenow={pct} aria-valuemin={0} aria-valuemax={100}>
            <span style={{ width: `${pct}%` }} />
          </div>
          <div className="tracker__meta">
            <span>
              Stage {Math.min(done.length + (running ? 1 : 0), TOTAL_STAGES)} of {TOTAL_STAGES}
            </span>
            {elapsed != null && <span className="num">{formatDuration(elapsed)} elapsed</span>}
          </div>
        </div>
      )}

      <ol className="phases">
        {PHASES.map((phase) => {
          const nums = phase.stages.map(([n]) => n);
          const phaseDone = nums.every((n) => stageEvents[n]);
          const phaseActive = !phaseDone && (nums.includes(activeStage) || nums.some((n) => stageEvents[n]));
          const state = phaseDone ? "done" : phaseActive ? "active" : "waiting";
          return (
            <li key={phase.key} className={`phase phase--${state}`}>
              <div className="phase__head">
                <span className="phase__mark" aria-hidden="true">
                  {state === "done" ? (
                    <Check size={14} strokeWidth={2.5} />
                  ) : state === "active" && running ? (
                    <LoaderCircle size={14} className="spin" />
                  ) : state === "active" ? (
                    <span className="phase__dot" />
                  ) : null}
                </span>
                <div>
                  <h3 className="phase__title">{phase.title}</h3>
                  {!compact && <p className="phase__plain">{phase.plain}</p>}
                </div>
              </div>
              {(!compact || state !== "waiting") && (
                <ul className="stages">
                  {phase.stages.map(([n, label]) => {
                    const ev = stageEvents[n];
                    const isActive = n === activeStage;
                    const failed = /could not complete|failed/i.test(ev?.summary || "");
                    return (
                      <li key={n} className={`stage ${ev ? "stage--done" : isActive ? "stage--active" : ""} ${failed ? "stage--warn" : ""}`}>
                        <span className="stage__label">{label}</span>
                        <span className="stage__summary">{ev ? ev.summary : isActive ? "working…" : ""}</span>
                      </li>
                    );
                  })}
                </ul>
              )}
            </li>
          );
        })}
      </ol>
    </section>
  );
}
