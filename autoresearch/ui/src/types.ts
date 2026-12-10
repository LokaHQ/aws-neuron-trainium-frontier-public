export type Metric = {
  value: number;
  unit: string;
  stage: "smoke" | "probe" | "full";
  budget_seconds: number;
  evaluator: string;
};
export type Results = Record<string, Metric | null>;
export const budgets = [600, 1800, 14400] as const;
export type Budget = (typeof budgets)[number];
export const budgetLabel = (budget: number) =>
  budget === 14400 ? "4 hours" : `${budget / 60} min`;
export type BudgetResult = {
  attempt_id: string;
  schedule_kind: "standalone" | "full_prefix";
  results: Results;
  evidence: string[];
};
export type OfficialResult = {
  submissionId: string;
  results: Results;
  evidence: string[];
  observedAt: string | null;
  composite: number | null;
  compositeEstimated: boolean;
  rank: number | null;
  rulesStatus: string | null;
};
export type Experiment = {
  id: string;
  title: string;
  number: number;
  depth: number;
  parentIds: string[];
  createdAt: string;
  summary: string;
  status: string;
  displayStatus: string;
  decision: string;
  isBest: boolean;
  phase2Score: number | null;
  budgetComposite: Record<string, number | null>;
  composite?: number | null;
  categories: string[];
  parallelism: string;
  settings: Record<string, string | number | boolean>;
  results: Results;
  budgetResults: Record<string, BudgetResult | null>;
  officialResult: OfficialResult | null;
  resultSource?: "official" | "local";
  activeBudget?: Budget;
  hardware: string;
  report: string;
  reportMarkdown: string;
  source: string;
  inference: string;
  source_sha256: string;
  inference_sha256: string;
  publication?: {
    original_source_sha256?: string;
    original_inference_sha256?: string;
    source_redaction?: string;
    inference_redaction?: string;
  } | null;
  seed: number;
  artifacts: string[];
  control: string | null;
  analysisStage: string;
};
export type Comparison = {
  before: Metric | null;
  after: Metric | null;
  delta: number | null;
  percent?: number | null;
  reason: string | null;
};
export type ResearchLink = {
  id: string;
  source: string;
  target: string;
  changes: { key: string; before: unknown; after: unknown }[];
  metrics: Record<string, Comparison>;
  budgetMetrics: Record<string, Record<string, Comparison>>;
};
export type GraphData = {
  schema_version: number;
  baseline: string;
  nodes: Experiment[];
  edges: ResearchLink[];
  best: {
    id: string | null;
    path: string[];
    reason: string;
    score: number | null;
  };
  metricLeaders: {
    val_bpb: string | null;
    core: string | null;
    composite: string | null;
  };
  leaderboard: Leaderboard | null;
  categories: Record<string, { label: string; color: string }>;
};
export type LeaderboardEntry = {
  rank: number;
  teamName: string;
  valBpb: number;
  core: number;
  composite: number;
  submissionId: string;
  submittedAt: string;
  paramCount: number | null;
  checkpointBytes: number | null;
  ours: boolean;
  run: string | null;
  budget: number | null;
};
export type Leaderboard = {
  sourceUrl: string;
  uiUrl: string;
  team: string;
  fetchedAt: string;
  lastUpdated: string | null;
  round: string | null;
  finalStanding: { rank: number; source: string } | null;
  fit: {
    val_bpb: number;
    core: number;
    intercept: number;
    max_residual: number;
    entries: number;
  } | null;
  entries: LeaderboardEntry[];
  ours: LeaderboardEntry | null;
  top: LeaderboardEntry | null;
};
export type Layout = Record<string, { x: number; y: number }>;
export function resultsAtBudget(run: Experiment, budget: Budget) {
  const local = run.budgetResults[String(budget)];
  const official = budget === 14400 && (!local?.results.val_bpb || !local.results.core)
    ? run.officialResult : null;
  return {
    results: official?.results ?? local?.results ?? { val_bpb: null, core: null },
    official,
  };
}
export function graphAtBudget(graph: GraphData, budget: Budget): GraphData {
  const nodes = graph.nodes.map((run) => {
    const { results, official } = resultsAtBudget(run, budget);
    return {
      ...run,
      results,
      resultSource: official ? "official" as const : "local" as const,
      activeBudget: budget,
      phase2Score: official ? null : budget === 14400 ? run.phase2Score : null,
      composite: official ? official.composite : run.budgetComposite[String(budget)] ?? null,
    };
  });
  const byId = new Map(nodes.map((run) => [run.id, run]));
  return {
    ...graph,
    nodes,
    edges: graph.edges.map((edge) => {
      const parent = byId.get(edge.source)!;
      const child = byId.get(edge.target)!;
      const metrics = { ...edge.budgetMetrics[String(budget)] };
      if (parent.resultSource === "official" || child.resultSource === "official") {
        for (const key of Object.keys(metrics)) {
          const before = parent.results[key] ?? null;
          const after = child.results[key] ?? null;
          const mismatch = before && after && (
            before.evaluator !== after.evaluator || before.unit !== after.unit ||
            before.stage !== after.stage || before.budget_seconds !== after.budget_seconds ||
            parent.seed !== child.seed || parent.hardware !== child.hardware ||
            parent.resultSource !== child.resultSource
          );
          const delta = before && after && !mismatch ? after.value - before.value : null;
          metrics[key] = {
            before, after, delta,
            percent: delta != null && before?.value ? 100 * delta / Math.abs(before.value) : null,
            reason: !before || !after ? "Not measured in both runs" : mismatch
              ? "Different measurement source or protocol" : null,
          };
        }
      }
      return { ...edge, metrics };
    }),
  };
}
export const metricNames: Record<string, string> = {
  val_bpb: "Validation BPB",
  step_ms: "Step time",
  tokens_per_second: "Throughput",
  core: "CORE (decimal)",
  val_bpb_score: "Normalized validation score",
  core_score: "Normalized CORE score",
};
export function metricValue(metric?: Metric | null, name?: string): string {
  if (!metric) return "Not measured";
  if (name === "core")
    return (metric.unit === "%" ? metric.value / 100 : metric.value).toFixed(4);
  if (metric.unit === "bits/byte" || metric.unit === "score")
    return metric.value.toFixed(4);
  if (metric.unit === "tok/s")
    return (
      new Intl.NumberFormat("en", {
        maximumFractionDigits: 1,
        notation: "compact",
      }).format(metric.value) + " tok/s"
    );
  return (
    new Intl.NumberFormat("en", { maximumFractionDigits: 1 }).format(
      metric.value,
    ) +
    " " +
    metric.unit
  );
}
export function deltaValue(
  delta: number | null,
  metric: string,
  unit?: string,
): string {
  if (delta === null) return "—";
  if (metric === "core" && unit === "%") delta /= 100;
  return (
    (delta > 0 ? "+" : "") +
    (metric === "val_bpb" || metric.endsWith("_score") || metric === "core"
      ? delta.toFixed(4)
      : new Intl.NumberFormat("en", { maximumFractionDigits: 1 }).format(delta))
  );
}
export const score = (value: number | null | undefined) =>
  value == null ? "—" : value.toFixed(4);
export const signed = (value: number) =>
  (value > 0 ? "+" : "") + value.toFixed(4);
export const staticSite = import.meta.env.MODE === "pages";
export const apiBase = import.meta.env.BASE_URL + "api/";
export function fileUrl(path: string): string {
  return apiBase + "files/" + path.split("/").map(encodeURIComponent).join("/");
}
