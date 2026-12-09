// Run with node --experimental-strip-types; no browser, devices or network needed.
import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import { graphAtBudget } from "../../../ui/src/types.ts";

const graph = JSON.parse(readFileSync(new URL("../../../graph/graph.json", import.meta.url), "utf8"));
const original = JSON.stringify(graph);
const full = graphAtBudget(graph, 14400);
const runs = new Map(full.nodes.map((run) => [run.id, run]));
const official = runs.get("75-hostmem-4gram")!;
assert.equal(official.resultSource, "official");
assert.equal(official.results.val_bpb?.value, 0.728845629920956);
assert.equal(official.composite, 0.22327684760000138);
assert.equal(official.results.step_ms, undefined);
assert.equal(runs.get("61-depth-grow-fast")!.resultSource, "local");
assert.equal(runs.get("77-hostmem-case-mixed")!.results.val_bpb, null);
assert.equal(runs.get("81-count-memory-1gib")!.results.val_bpb, null);
assert.ok(runs.get("80-count-memory")!.officialResult?.rulesStatus);
const comparable = full.edges.find((edge) => edge.source === "62-data-select" && edge.target === "75-hostmem-4gram")!;
assert.ok(Math.abs(comparable.metrics.val_bpb.delta! - (0.728845629920956 - 0.7315859086986743)) < 1e-12);
const mixed = full.edges.find((edge) => edge.source === "59-hostmem-ema05" && edge.target === "62-data-select")!;
assert.equal(mixed.metrics.val_bpb.delta, null);
assert.match(mixed.metrics.val_bpb.reason!, /^Different/);
assert.equal(graphAtBudget(graph, 1800).nodes.find((run) => run.id === official.id)!.results.val_bpb, null);
assert.equal(graphAtBudget(graph, 600).nodes.find((run) => run.id === official.id)!.results.core, null);
assert.equal(JSON.stringify(graph), original);
console.log("Official graph UI: PASS (four-hour fallback, local precedence, provenance-safe deltas, probes unchanged)");
