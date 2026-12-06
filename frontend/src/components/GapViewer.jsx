import { useMemo, useState } from "react";
import { Check, X } from "lucide-react";
import { confidenceOf, flagKind, frameworkOf, sortFlags } from "../lib.js";

const FRAMEWORK_ORDER = ["FDA", "EU / EMA", "ICH-GCP", "Process", "Other"];

// Side-by-side "redline": what the protocol says (left) against what the
// cited regulation requires (right), joined by the citation chain in the
// gutter — the retrieved chunk the finding is bound to, and its score.
export default function GapViewer({ flags, decisions, comments, onDecide, onComment, readOnly }) {
  const sorted = useMemo(() => sortFlags(flags), [flags]);
  const counts = useMemo(() => {
    const c = {};
    sorted.forEach((f) => {
      const k = frameworkOf(f.regulation_reference);
      c[k] = (c[k] || 0) + 1;
    });
    return c;
  }, [sorted]);
  const [filter, setFilter] = useState("All");
  const visible = filter === "All" ? sorted : sorted.filter((f) => frameworkOf(f.regulation_reference) === filter);
  const frameworks = FRAMEWORK_ORDER.filter((k) => counts[k]);

  if (!sorted.length) {
    return (
      <div className="empty">
        <h3>No findings to review</h3>
        <p>
          Every deterministic check passed and no AI finding survived citation verification. The run still needs your sign-off
          before it counts as reviewed.
        </p>
      </div>
    );
  }

  return (
    <section className="gaps">
      {frameworks.length > 1 && (
        <div className="filters" role="group" aria-label="Filter findings by framework">
          {["All", ...frameworks].map((k) => (
            <button key={k} className={`chip ${filter === k ? "chip--on" : ""}`} aria-pressed={filter === k} onClick={() => setFilter(k)}>
              {k} <span className="num">{k === "All" ? sorted.length : counts[k]}</span>
            </button>
          ))}
        </div>
      )}

      <ol className="findings">
        {visible.map((flag) => (
          <Finding
            key={flag.flag_id}
            flag={flag}
            decision={readOnly ? flag.human_decision : decisions[flag.flag_id]}
            comment={comments?.[flag.flag_id]}
            onDecide={onDecide}
            onComment={onComment}
            readOnly={readOnly}
          />
        ))}
      </ol>
    </section>
  );
}

function Finding({ flag, decision, comment, onDecide, onComment, readOnly }) {
  const kind = flagKind(flag);
  const isRule = flag.source === "rule_engine";
  const framework = frameworkOf(flag.regulation_reference);
  const conf = confidenceOf(flag);
  const [open, setOpen] = useState(false);
  const long = (flag.evidence || "").length > 420;

  return (
    <li className={`finding finding--${kind.key}`}>
      <header className="finding__head">
        <span className={`tag tag--${kind.key}`}>{kind.label}</span>
        <h3 className="finding__issue">{flag.issue}</h3>
        <span className="finding__meta">
          {isRule ? "Fixed rule, no AI" : "AI analysis, citation-bound"} · {framework} · confidence{" "}
          <span className="num">{conf.toFixed(2)}</span>
        </span>
      </header>

      <div className="redline">
        <div className="redline__side redline__protocol">
          <h4>In the protocol</h4>
          {flag.evidence ? (
            <p className={`doc ${long && !open ? "doc--clamp" : ""}`}>{flag.evidence}</p>
          ) : (
            <p className="doc doc--muted">
              {isRule ? "Checked against the extracted protocol fields; the required item was not found." : "No excerpt recorded."}
            </p>
          )}
          {long && (
            <button className="link" onClick={() => setOpen((o) => !o)}>
              {open ? "Show less" : "Show full reasoning"}
            </button>
          )}
        </div>

        <div className="redline__gutter" aria-hidden={isRule}>
          {isRule ? (
            <span className="chain chain--rule">rule</span>
          ) : (
            <>
              <span className="chain__line" />
              <span className="chain" title="Retrieved regulatory chunk this finding is bound to">
                {flag.retrieved_chunk_id?.replace(/^chunk-/, "")}
              </span>
              {flag.retrieval_score != null && <span className="chain__score num">match {flag.retrieval_score.toFixed(2)}</span>}
              <span className="chain__line" />
            </>
          )}
        </div>

        <div className="redline__side redline__reg">
          <h4>What the regulation requires</h4>
          <p className="reg-ref">{flag.regulation_reference || "—"}</p>
          {flag.supporting_quote ? (
            <blockquote className="doc doc--quote">{flag.supporting_quote}</blockquote>
          ) : (
            flag.impact && <p className="doc">{flag.impact}</p>
          )}
        </div>
      </div>

      {(flag.recommendation || (flag.impact && flag.supporting_quote)) && (
        <div className="finding__action">
          {flag.recommendation && (
            <p>
              <strong>Recommended action.</strong> {flag.recommendation}
            </p>
          )}
          {flag.impact && flag.supporting_quote && (
            <p className="finding__impact">
              <strong>If unaddressed.</strong> {flag.impact}
            </p>
          )}
        </div>
      )}

      <footer className="finding__review">
        {readOnly ? (
          <span className={`verdict verdict--${decision || "not_reviewed"}`}>
            {decision === "approve" ? "Confirmed by reviewer" : decision === "reject" ? "Dismissed by reviewer" : "Not reviewed"}
          </span>
        ) : (
          <>
            <div className="decide" role="group" aria-label={`Decision for ${flag.flag_id}`}>
              <button className={`btn btn--decide ${decision === "approve" ? "is-confirm" : ""}`} aria-pressed={decision === "approve"} onClick={() => onDecide(flag.flag_id, "approve")}>
                <Check size={15} /> Confirm finding
              </button>
              <button className={`btn btn--decide ${decision === "reject" ? "is-dismiss" : ""}`} aria-pressed={decision === "reject"} onClick={() => onDecide(flag.flag_id, "reject")}>
                <X size={15} /> Dismiss
              </button>
            </div>
            <label className="note">
              <span className="sr-only">Reviewer note for {flag.flag_id}</span>
              <input type="text" placeholder="Reviewer note (optional)" value={comment || ""} onChange={(e) => onComment(flag.flag_id, e.target.value)} />
            </label>
          </>
        )}
        <span className="finding__id num">{flag.flag_id}</span>
      </footer>
    </li>
  );
}
