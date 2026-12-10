import { useMemo, useState } from "react";
import {
  type Experiment,
  type GraphData,
  type ResearchLink,
  fileUrl,
  deltaValue,
  budgetLabel,
  score,
  signed,
  staticSite,
} from "./types";
import { useUI } from "./store";
import { MarkdownView } from "./MarkdownView";
import { MetricPanel, BudgetSummary } from "./MetricPanel";
function Changes({ link }: { link?: ResearchLink }) {
  return (
    <div className="configuration-changes">
      {link?.changes.length ? (
        link.changes.map((change) => (
          <div key={change.key}>
            <span>{change.key.replaceAll("_", " ")}</span>
            <code>
              {String(change.before ?? "unset")} <b>→</b>{" "}
              {String(change.after ?? "unset")}
            </code>
          </div>
        ))
      ) : (
        <p className="muted">No recorded configuration change.</p>
      )}
    </div>
  );
}
export function NodeDrawer({ graph }: { graph: GraphData }) {
  const { selected, edge, select, selectEdge } = useUI();
  const [parentId, setParentId] = useState("");
  const publishedFiles = useMemo(
    () => staticSite ? new Set(graph.nodes.flatMap((node) => node.artifacts)) : undefined,
    [graph.nodes],
  );
  const selectedEdge = graph.edges.find((item) => item.id === edge);
  const run = graph.nodes.find(
    (item) => item.id === (selectedEdge?.target ?? selected),
  );
  if (!run) return null;
  const parents = run.parentIds.map(
    (id) => graph.nodes.find((item) => item.id === id)!,
  );
  const parent = graph.nodes.find(
    (item) =>
      item.id ===
      (selectedEdge?.source ??
        (run.parentIds.includes(parentId) ? parentId : run.parentIds[0])),
  );
  const link = graph.edges.find(
    (item) => item.source === parent?.id && item.target === run.id,
  );
  const official = run.officialResult;
  const close = () => {
    select(null);
    selectEdge(null);
  };
  return (
    <aside
      className="drawer"
      aria-label={
        selectedEdge ? "Experiment change details" : "Experiment details"
      }
    >
      <header className="drawer-header">
        <div>
          <span className="eyebrow">
            {selectedEdge ? "EXPERIMENT DELTA" : "RESEARCH REPORT"}
          </span>
          <h2>
            {selectedEdge ? `${parent?.title} → ${run.title}` : run.title}
          </h2>
          <p>{run.id}</p>
        </div>
        <button
          className="icon-button"
          onClick={close}
          aria-label="Close details"
        >
          ×
        </button>
      </header>
      <div className="drawer-content">
        <div className="drawer-status">
          <span className={`badge ${run.isBest ? "best" : run.displayStatus}`}>
            {run.isBest ? "BEST RESULT" : run.displayStatus.toUpperCase()}
          </span>
          <span>
            {run.status} · {run.decision}
          </span>
        </div>
        <section>
          <h3>Results by training budget</h3>
          <BudgetSummary run={run} />
          {official && (
              <div className="official-result">
                <span className="eyebrow">
                  {official.rank != null ? `LEADERBOARD SNAPSHOT · #${official.rank} of ${graph.leaderboard!.entries.length}` : "OFFICIAL 4-HOUR RESULT · HISTORICAL"}
                </span>
                <dl>
                  <dt>BPB ↓</dt>
                  <dd>{score(official.results.val_bpb?.value)}</dd>
                  <dt>CORE ↑</dt>
                  <dd>{score(official.results.core?.value)}</dd>
                  <dt>Composite ↓{official.compositeEstimated && " (est.)"}</dt>
                  <dd>{score(official.composite)}</dd>
                </dl>
                <small>
                  {official.submissionId} · {official.observedAt ? `observed ${official.observedAt.slice(0, 16).replace("T", " ")}Z` : "see receipt"}
                  {run.budgetComposite["14400"] != null && official.composite != null && ` · official − local estimate ${signed(official.composite - run.budgetComposite["14400"]!)}`}
                </small>
                {official.rulesStatus && <p className="protocol-note">{official.rulesStatus}</p>}
                <div className="budget-evidence">
                  {official.evidence.map((path) => <a key={path} href={fileUrl(path)} target="_blank" rel="noreferrer">{path.split("/").pop()}</a>)}
                </div>
              </div>
          )}
        </section>
        <p className="drawer-summary">{run.summary}</p>
        <section>
          <div className="section-title">
            <h3>{budgetLabel(run.activeBudget ?? 14400)} · {parent ? "Parent comparison" : "Measured results"}</h3>
            {parents.length > 1 && !selectedEdge && (
              <select
                aria-label="Comparison parent"
                value={parent?.id}
                onChange={(event) => setParentId(event.target.value)}
              >
                {parents.map((item) => (
                  <option key={item.id} value={item.id}>
                    {item.title}
                  </option>
                ))}
              </select>
            )}
          </div>
          <MetricPanel run={run} parent={parent} link={link} />
        </section>
        {parent && (
          <section>
            <h3>What changed</h3>
            <Changes link={link} />
            {link && (
              <div className="delta-summary">
                {link.metrics.tokens_per_second.percent != null && (
                  <span>
                    Throughput{" "}
                    {deltaValue(
                      link.metrics.tokens_per_second.percent,
                      "percent",
                    )}
                    %
                  </span>
                )}
              </div>
            )}
          </section>
        )}
        {selectedEdge ? (
          <button className="primary-button" onClick={() => select(run.id)}>
            Open full research report →
          </button>
        ) : (
          <>
            <section className="report-section">
              <MarkdownView markdown={run.reportMarkdown} report={run.report} publishedFiles={publishedFiles} />
            </section>
            <section>
              <h3>Sources & artifacts</h3>
              <div className="artifact-list">
                {run.artifacts.map((path) => (
                  <a
                    key={path}
                    href={fileUrl(path)}
                    target="_blank"
                    rel="noreferrer"
                  >
                    <span className="file-type">{path.split(".").pop()}</span>
                    <span>{path.replace(`runs/${run.id}/`, "")}</span>
                    <span>↗</span>
                  </a>
                ))}
              </div>
            </section>
            <section>
              <h3>Provenance</h3>
              <dl className="metadata">
                <dt>Created</dt>
                <dd>{new Date(run.createdAt).toLocaleString()}</dd>
                <dt>Hardware</dt>
                <dd>{run.hardware}</dd>
                <dt>Parallelism</dt>
                <dd>{run.parallelism}</dd>
                <dt>Seed</dt>
                <dd>{run.seed}</dd>
                <dt>{run.publication ? "Published training SHA256" : "Training SHA256"}</dt>
                <dd>
                  <code>{run.source_sha256}</code>
                </dd>
                {run.publication?.original_source_sha256 && (
                  <>
                    <dt>Original training SHA256</dt>
                    <dd><code>{run.publication.original_source_sha256}</code></dd>
                    <dt>Publication edits</dt>
                    <dd>{run.publication.source_redaction}</dd>
                  </>
                )}
                <dt>Inference SHA256</dt>
                <dd>
                  <code>{run.inference_sha256}</code>
                </dd>
                <dt>Parents</dt>
                <dd>
                  {parents.length
                    ? parents.map((item) => (
                        <button
                          key={item.id}
                          className="text-button"
                          onClick={() => select(item.id)}
                        >
                          {item.title}
                        </button>
                      ))
                    : "Independent starting point"}
                </dd>
                <dt>Children</dt>
                <dd>
                  {graph.nodes
                    .filter((item) => item.parentIds.includes(run.id))
                    .map((item) => (
                      <button
                        key={item.id}
                        className="text-button"
                        onClick={() => select(item.id)}
                      >
                        {item.title}
                      </button>
                    ))}
                </dd>
              </dl>
            </section>
          </>
        )}
      </div>
    </aside>
  );
}
