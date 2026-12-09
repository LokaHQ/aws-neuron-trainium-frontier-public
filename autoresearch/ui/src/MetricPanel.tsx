import {
  type Experiment,
  type ResearchLink,
  metricNames,
  metricValue,
  deltaValue,
  budgets,
  budgetLabel,
  fileUrl,
  score,
  resultsAtBudget,
} from "./types";
export function BudgetSummary({ run }: { run: Experiment }) {
  return (
    <div className="metric-panel budget-summary">
      <table aria-label="Results by training budget">
        <thead>
          <tr><th>Budget / source</th><th>BPB ↓</th><th>CORE ↑</th><th title="Current leaderboard scale; estimates are marked">Comp ↓</th></tr>
        </thead>
        <tbody>
          {budgets.map((budget) => {
            const { results, official } = resultsAtBudget(run, budget);
            const composite = official ? official.composite : run.budgetComposite[String(budget)];
            return (
              <tr key={budget} className={run.activeBudget === budget ? "active-budget" : ""}>
                <th>{budgetLabel(budget)}{official ? " · official" : run.budgetResults[String(budget)] ? " · local" : ""}</th>
                <td>{metricValue(results.val_bpb, "val_bpb")}</td>
                <td>{metricValue(results.core, "core")}</td>
                <td>{score(composite)}{composite != null && (!official || official.compositeEstimated) ? " est." : ""}</td>
              </tr>
            );
          })}
        </tbody>
      </table>
    </div>
  );
}
export function MetricPanel({
  run,
  parent,
  link,
}: {
  run: Experiment;
  parent?: Experiment;
  link?: ResearchLink;
}) {
  const entry = run.budgetResults[String(run.activeBudget ?? 14400)];
  const official = run.resultSource === "official" ? run.officialResult : null;
  const keys = [
    ...new Set([
      "val_bpb",
      "core",
      "val_bpb_score",
      "core_score",
      "step_ms",
      "tokens_per_second",
      ...Object.keys(run.results),
    ]),
  ];
  return (
    <div className="metric-panel">
      <table>
        <thead>
          <tr>
            <th>Metric</th>
            {parent && <th>Parent</th>}
            <th>{parent ? "Current" : "Value"}</th>
            {parent && <th>Delta</th>}
          </tr>
        </thead>
        <tbody>
          {keys.map((key) => {
            const comparison = link?.metrics[key];
            return (
              <tr key={key}>
                <th>{metricNames[key] ?? key}</th>
                {parent && <td>{metricValue(parent.results[key], key)}</td>}
                <td>{metricValue(run.results[key], key)}</td>
                {parent && (
                  <td
                    title={comparison?.reason ?? ""}
                    className={comparison?.delta != null ? "delta" : "muted"}
                  >
                    {comparison?.delta != null
                      ? deltaValue(
                          comparison.delta,
                          key,
                          comparison.after?.unit,
                        )
                      : comparison?.reason?.startsWith("Different")
                        ? "Mismatch"
                        : "—"}
                  </td>
                )}
              </tr>
            );
          })}
        </tbody>
      </table>
      <p className="protocol-note">
        {budgetLabel(run.activeBudget ?? 14400)} · {official
          ? `Official organizer execution · ${official.submissionId}` : entry
          ? `Attempt ${entry.attempt_id} · ${entry.schedule_kind === "standalone" ? "Standalone schedule" : "Full-schedule prefix"}`
          : "No measurements recorded at this budget."}
        {parent &&
          " · Deltas require matching hardware, seed, budget, schedule kind, stage and evaluator."}
        {(run.results.core?.unit === "%" ||
          parent?.results.core?.unit === "%") &&
          " CORE percentages are displayed as decimal fractions; recorded units are preserved."}
      </p>
      {official?.rulesStatus && <p className="protocol-note">{official.rulesStatus}</p>}
      {(official || entry) && (
        <div className="budget-evidence">
          {(official?.evidence ?? entry!.evidence).map((path) => (
            <a key={path} href={fileUrl(path)} target="_blank" rel="noreferrer">
              {path.split("/").pop()}
            </a>
          ))}
        </div>
      )}
    </div>
  );
}
