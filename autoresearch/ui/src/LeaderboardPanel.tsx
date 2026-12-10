import { type GraphData, score, signed } from "./types";
import { useUI } from "./store";

type Row = {
  key: string;
  rank: number | null;
  name: string;
  detail: string;
  bpb: number;
  core: number;
  composite: number;
  kind: "official" | "ours" | "local";
  run: string | null;
};

const stamp = (value: string | null) =>
  value ? new Date(value).toISOString().slice(0, 16).replace("T", " ") + "Z" : "—";

export function LeaderboardPanel({ graph }: { graph: GraphData }) {
  const select = useUI((state) => state.select);
  const board = graph.leaderboard;
  if (!board) return null;
  const { ours, top, fit, finalStanding } = board;
  const roundLabel = board.round?.replace(/^round(\d+)$/i, "Round $1") ?? "—";
  const snapshotRank = ours ? `#${ours.rank} of ${board.entries.length}` : "Not ranked";
  // Local four-hour runs are placed on the leaderboard scale with the snapshot fit.
  const local: Row[] = graph.nodes.flatMap((run) => {
    const composite = run.budgetComposite["14400"];
    const results = run.budgetResults["14400"]?.results;
    if (composite == null || !results?.val_bpb || !results.core) return [];
    const core =
      results.core.unit === "%" ? results.core.value / 100 : results.core.value;
    return [
      {
        key: `local-${run.id}`,
        rank: null,
        name: run.id,
        detail: "local 4h · est.",
        bpb: results.val_bpb.value,
        core,
        composite,
        kind: "local" as const,
        run: run.id,
      },
    ];
  });
  const rows: Row[] = [
    ...board.entries.map((entry) => ({
      key: entry.submissionId,
      rank: entry.rank,
      name: entry.teamName,
      detail: entry.ours && entry.run ? `official · ${entry.run}` : "official",
      bpb: entry.valBpb,
      core: entry.core,
      composite: entry.composite,
      kind: entry.ours ? ("ours" as const) : ("official" as const),
      run: entry.run,
    })),
    ...local,
  ].sort((a, b) => a.composite - b.composite);
  return (
    <details className="leaderboard-panel">
      <summary>
        <span className="eyebrow">PUBLIC LEADERBOARD · {roundLabel}</span>
        <strong>
          {finalStanding ? `#${finalStanding.rank} final` : snapshotRank}
        </strong>
        <small>
          {finalStanding && "Snapshot · "}
          {ours && `ours ${score(ours.composite)}`}
          {top && ` · #1 ${top.teamName} ${score(top.composite)}`}
        </small>
      </summary>
      {ours && top && ours !== top && (
        <div className="leaderboard-gap" aria-label="Snapshot gap to first place">
          <span>
            Snapshot gap to #1 <b>{signed(ours.composite - top.composite)}</b> composite
          </span>
          <span>
            BPB <b>{signed(ours.valBpb - top.valBpb)}</b>
          </span>
          <span>
            CORE <b>{signed(ours.core - top.core)}</b>
          </span>
        </div>
      )}
      <div className="leaderboard-table">
        <table aria-label="Public leaderboard snapshot with local estimates">
          <thead>
            <tr>
              <th>#</th>
              <th>Team / run</th>
              <th>BPB ↓</th>
              <th>CORE ↑</th>
              <th>Comp ↓</th>
            </tr>
          </thead>
          <tbody>
            {rows.map((row) => (
              <tr
                key={row.key}
                className={`lb-${row.kind} ${row.run ? "lb-link" : ""}`}
                onClick={() => row.run && select(row.run)}
                title={row.run ? `Open ${row.run}` : undefined}
              >
                <td>{row.rank ?? "·"}</td>
                <td>
                  <strong>{row.name}</strong>
                  <small>{row.detail}</small>
                </td>
                <td>{row.bpb.toFixed(4)}</td>
                <td>{row.core.toFixed(4)}</td>
                <td>{score(row.composite)}</td>
              </tr>
            ))}
          </tbody>
        </table>
      </div>
      <p className="leaderboard-note">
        {finalStanding && `Final placement reported by ${finalStanding.source}. `}
        Snapshot updated {stamp(board.lastUpdated)} · fetched {stamp(board.fetchedAt)}.{" "}
        {fit &&
          `Composite ≈ ${fit.val_bpb.toFixed(3)}·BPB ${fit.core < 0 ? "−" : "+"} ${Math.abs(fit.core).toFixed(3)}·CORE ${fit.intercept < 0 ? "−" : "+"} ${Math.abs(fit.intercept).toFixed(3)}, fitted to this snapshot (max residual ${fit.max_residual.toExponential(0)}); it is field-relative and refitted on refresh.`}{" "}
        Local BPB uses dev shard 06542; official BPB uses held-out shards.{" "}
        <a href={board.uiUrl} target="_blank" rel="noreferrer">
          Leaderboard ↗
        </a>{" "}
        ·{" "}
        <a href={board.sourceUrl} target="_blank" rel="noreferrer">
          API ↗
        </a>
      </p>
    </details>
  );
}
