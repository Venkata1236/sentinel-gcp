import { useState } from "react";

const LABEL = {
  satisfied: "Satisfied",
  gap: "Gap",
  unclear: "Verify",
  not_applicable: "Not applicable",
  rejected_by_verification: "Rejected by verification",
};
const ORDER = ["gap", "unclear", "rejected_by_verification", "satisfied", "not_applicable"];

// Every retrieved requirement and the verdict it received — the evidence
// behind "N requirements checked". Collapsed on screen, always printed.
export default function RequirementsChecklist({ coverage }) {
  const [open, setOpen] = useState(false);
  if (!coverage?.assessments) return null;
  const rows = [...coverage.assessments].sort((a, b) => ORDER.indexOf(a.verdict) - ORDER.indexOf(b.verdict));
  const missing = coverage.not_assessed_chunk_ids || [];

  return (
    <section className={`checklist ${open ? "checklist--open" : ""}`}>
      <div className="checklist__head">
        <h2 className="section-title">Requirements checked</h2>
        <button className="link" aria-expanded={open} onClick={() => setOpen((o) => !o)}>
          {open ? "Hide the list" : `Show all ${coverage.requirements_checked}`}
        </button>
      </div>
      <div className="checklist__body">
        <table className="reqs">
          <thead>
            <tr><th>Verdict</th><th>Requirement</th><th>Source</th></tr>
          </thead>
          <tbody>
            {rows.map((a) => (
              <tr key={a.chunk_id}>
                <td><span className={`verdict-tag verdict-tag--${a.verdict}`}>{LABEL[a.verdict] || a.verdict}</span></td>
                <td>
                  <span className="reqs__req">{a.requirement || "—"}</span>
                  {a.reasoning && <span className="reqs__why">{a.reasoning}</span>}
                </td>
                <td className="reqs__src">{a.regulation_source}{a.section_ref ? `, ${a.section_ref}` : ""}</td>
              </tr>
            ))}
            {missing.map((id) => (
              <tr key={id}>
                <td><span className="verdict-tag verdict-tag--missing">Not assessed</span></td>
                <td><span className="reqs__why">The model returned no verdict for this passage. It was skipped, not passed.</span></td>
                <td className="reqs__src num">{id}</td>
              </tr>
            ))}
          </tbody>
        </table>
      </div>
    </section>
  );
}
