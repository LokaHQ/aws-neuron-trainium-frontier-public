import { type GraphData, metricValue, score } from "./types";
import { LeaderboardPanel } from "./LeaderboardPanel";
import { useUI } from "./store";

export function ScoreCards({ graph }: { graph: GraphData }) {
  const select = useUI((state) => state.select);
  const winner = graph.nodes.find((run) => run.id === graph.best.id);
  const official = graph.leaderboard?.ours;
  const officialLabel = graph.leaderboard?.finalStanding ? "Archived score" : `Official #${official?.rank}`;
  const officialRun = graph.nodes.find((run) => run.id === official?.run);
  const compositeLeader = graph.nodes.find(
    (run) => run.id === graph.metricLeaders.composite,
  );
  return (
    <div className="score-overview" aria-label="Phase 2 primary metrics">
      <div className="score-cards">
        {(["val_bpb", "core"] as const).map((metric) => {
          const leader = graph.nodes.find(
            (run) => run.id === graph.metricLeaders[metric],
          );
          const run = officialRun ?? winner ?? leader;
          return (
            <button
              className="score-card"
              key={metric}
              disabled={!run}
              onClick={() => run && select(run.id)}
              title={
                officialRun ? "Official team entry from the public leaderboard snapshot" : winner
                  ? `Measured ${metric} of the best combined-score experiment`
                  : `Standalone ${metric} leader; Phase 2 winner pending`
              }
            >
              <span>
                {metric === "val_bpb" ? "VALIDATION BPB ↓" : "CORE SCORE ↑"}
              </span>
              <strong>
                {officialRun && official ? score(metric === "val_bpb" ? official.valBpb : official.core) : run?.results[metric]
                  ? metricValue(run.results[metric], metric)
                  : "—"}
              </strong>
              <small>4 hours · {run?.title ?? "Awaiting measurement"}</small>
              <em>
                {official
                  ? `${officialLabel} · ${score(metric === "val_bpb" ? official.valBpb : official.core)}`
                  : winner
                    ? `Score ${metricValue(run?.results[metric === "val_bpb" ? "val_bpb_score" : "core_score"])}`
                    : run
                      ? "Metric leader"
                      : "Not measured"}
              </em>
            </button>
          );
        })}
        <button
          className="score-card"
          disabled={!officialRun && !compositeLeader}
          onClick={() => { const run = officialRun ?? compositeLeader; if (run) select(run.id); }}
          title={officialRun ? "Official team entry from the public leaderboard snapshot" : "Best kept four-hour run on the public leaderboard composite scale (local estimate)"}
        >
          <span>COMPOSITE ↓</span>
          <strong>{score(officialRun ? official?.composite : compositeLeader?.budgetComposite["14400"])}</strong>
          <small>4 hours · {(officialRun ?? compositeLeader)?.title ?? "Awaiting measurement"}</small>
          <em>
            {official
              ? `${officialLabel} · ${score(official.composite)}`
              : "Local estimate"}
          </em>
        </button>
        {graph.best.score !== null && (
        <button
          className="score-card"
          disabled={!winner}
          onClick={() => winner && select(winner.id)}
          title={graph.best.reason}
        >
          <span>MEAN SCORE ↑</span>
          <strong>
            {graph.best.score === null
              ? "Pending"
              : graph.best.score.toFixed(4)}
          </strong>
          <small>{winner?.title ?? "Normalized scores needed"}</small>
          <em>4 hours · 50/50 normalized</em>
        </button>
        )}
      </div>
      <LeaderboardPanel graph={graph} />
    </div>
  );
}
