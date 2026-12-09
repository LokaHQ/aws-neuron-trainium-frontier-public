// CPU-only checks against the real routing module and the current tracked graph.
import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import { fileURLToPath } from "node:url";
import { createServer } from "../../../ui/node_modules/vite/dist/node/index.js";

const graph = JSON.parse(readFileSync(new URL("../../../graph/graph.json", import.meta.url), "utf8"));
const saved = readFileSync(new URL("../../../graph/layout.json", import.meta.url), "utf8");
const server = await createServer({
  root: fileURLToPath(new URL("../../../ui", import.meta.url)),
  configFile: false,
  server: { middlewareMode: true, hmr: false },
  appType: "custom",
});
try {
  const { layeredLayout } = await server.ssrLoadModule("/src/Timeline.tsx");
  const { roundedRoute, canvasConnection, connectionFocus, edgeSummary, routeLabelCandidates, nodeSize } =
    await server.ssrLoadModule("/src/graphGeometry.ts");
  const { clusterLayout, orbitalConnection } = await server.ssrLoadModule("/src/Orbital.ts");
  const clusters = clusterLayout(graph);
  assert.deepEqual(clusterLayout(graph), clusters, "Orbital layout must be deterministic");
  assert.equal(Object.keys(clusters.positions).length, graph.nodes.length);
  assert.equal(new Set(clusters.families.flatMap((family) => family.members)).size, graph.nodes.length);
  assert.ok(clusters.families.length > 0);
  for (const family of clusters.families) {
    assert.ok(family.members.includes(family.id));
    for (const id of family.members) {
      assert.equal(clusters.familyOf[id], family.id);
      const position = clusters.positions[id];
      assert.ok(Number.isFinite(position.x) && Number.isFinite(position.y));
      if (id !== family.id) {
        const parent = graph.nodes.find((run) => run.id === id).parentIds[0];
        assert.equal(clusters.familyOf[parent], family.id, "Members follow primary ancestry");
      }
    }
    for (const other of clusters.families) {
      if (family.id === other.id) continue;
      assert.ok(Math.hypot(family.center.x - other.center.x, family.center.y - other.center.y) >
        family.radius + other.radius, "Family boundaries must not overlap");
    }
  }
  const positionsList = Object.values(clusters.positions);
  for (let i = 0; i < positionsList.length; i++) {
    for (let j = i + 1; j < positionsList.length; j++) {
      assert.ok(Math.hypot(positionsList[i].x - positionsList[j].x,
        positionsList[i].y - positionsList[j].y) > 174, "Planet circles must not overlap at overview scale");
    }
  }
  for (const edge of graph.edges) {
    const from = clusters.positions[edge.source], to = clusters.positions[edge.target];
    const family = clusters.families.find((item) => item.id === clusters.familyOf[edge.source]);
    for (const radius of [38, 93.4]) {
      const curve = orbitalConnection(from, to, family.center, radius);
      assert.ok(!/NaN|Infinity/.test(curve.path));
      const boundaryRadius = Math.min(radius, Math.hypot(to.x - from.x, to.y - from.y) * 0.49);
      const values = curve.path.match(/-?\d+(?:\.\d+)?(?:e[+-]?\d+)?/g).map(Number);
      assert.ok(Math.abs(Math.hypot(values[0] - from.x - 90, values[1] - from.y - 24) - boundaryRadius) < 0.01);
      assert.ok(Math.abs(Math.hypot(values[4] - to.x - 90, values[5] - to.y - 24) - boundaryRadius) < 0.01);
    }
  }
  const layout = await layeredLayout(graph);
  assert.equal(Object.keys(layout.positions).length, graph.nodes.length);
  assert.equal(Object.keys(layout.routes).length, graph.edges.length);
  for (const edge of graph.edges) {
    const points = layout.routes[edge.id];
    assert.ok(points.length >= 2, edge.id);
    assert.ok(!/NaN|Infinity/.test(roundedRoute(points)), edge.id);
    for (let index = 1; index < points.length; index++) {
      const a = points[index - 1], b = points[index];
      assert.ok(a.x === b.x || a.y === b.y, `Non-orthogonal route: ${edge.id}`);
      for (const node of graph.nodes) {
        if (node.id === edge.source || node.id === edge.target) continue;
        const p = layout.positions[node.id];
        const crosses = a.x === b.x
          ? a.x > p.x + 1 && a.x < p.x + nodeSize.width - 1 && Math.max(a.y, b.y) > p.y + 1 && Math.min(a.y, b.y) < p.y + nodeSize.height - 1
          : a.y > p.y + 1 && a.y < p.y + nodeSize.height - 1 && Math.max(a.x, b.x) > p.x + 1 && Math.min(a.x, b.x) < p.x + nodeSize.width - 1;
        assert.ok(!crosses, `${edge.id} crosses ${node.id}`);
      }
    }
  }
  const direct = connectionFocus(graph.nodes, graph.edges, "75-hostmem-4gram", null, false);
  const incident = graph.edges.filter((edge) => edge.source === "75-hostmem-4gram" || edge.target === "75-hostmem-4gram");
  assert.deepEqual(direct.nodes, new Set(incident.flatMap((edge) => [edge.source, edge.target])));
  assert.equal(direct.edges.size, incident.length);
  assert.ok(direct.nodes.has("62-data-select") && direct.nodes.has("81-count-memory-1gib"));
  assert.ok(!direct.nodes.has("74-edu-anneal"));
  const ancestry = connectionFocus(graph.nodes, graph.edges, "75-hostmem-4gram", null, true);
  assert.ok(ancestry.nodes.has("00-baseline"));
  assert.ok(!ancestry.nodes.has("79-hostmem-4gram-77b"));
  const selectedEdge = graph.edges.find((edge) => edge.source === "75-hostmem-4gram" && edge.target === "79-hostmem-4gram-77b");
  const focused = connectionFocus(graph.nodes, graph.edges, null, selectedEdge.id, false);
  assert.equal(focused.nodes.size, 2);
  assert.equal(focused.edges.size, 1);
  assert.equal(edgeSummary(selectedEdge), "Memory capacity");
  assert.equal(edgeSummary({ changes: [{ key: "configuration_state" }, { key: "official_rank" }] }), "Source lineage");
  assert.equal(roundedRoute([{ x: 0, y: 0 }, { x: 0, y: 0 }, { x: 20, y: 0 }]), "M 0 0 L 20 0");
  assert.equal(routeLabelCandidates([{ x: 0, y: 0 }, { x: 10, y: 0 }]).length, 0);
  // A below-to-above canvas link must take a lane outside both text boxes.
  for (const source of [{ x: 0, y: 400 }, { x: -20, y: -400 }, { x: 700, y: 50 }]) {
    const route = canvasConnection(source, { x: 0, y: 0 });
    assert.ok(!/NaN|Infinity/.test(route.path));
    if (Math.abs(source.x) < 180) assert.ok(route.points[1].x < -20 || route.points[1].x > 180);
  }
  const source = { x: 0, y: 0 }, target = { x: 400, y: 350 }, obstacle = { x: 200, y: 40 };
  assert.ok(!canvasConnection(source, target, [source, target, obstacle]).obstructed);
  const stackedSource = { x: 0, y: 0 }, stackedTarget = { x: -224, y: -85 };
  const stacked = canvasConnection(stackedSource, stackedTarget);
  for (const endpoint of [stackedSource, stackedTarget]) {
    for (let index = 1; index < stacked.points.length; index++) {
      const a = stacked.points[index - 1], b = stacked.points[index];
      const crossesText = a.x === b.x
        ? a.x > endpoint.x && a.x < endpoint.x + nodeSize.width && Math.max(a.y, b.y) > endpoint.y + 52 && Math.min(a.y, b.y) < endpoint.y + nodeSize.height
        : a.y > endpoint.y + 52 && a.y < endpoint.y + nodeSize.height && Math.max(a.x, b.x) > endpoint.x && Math.min(a.x, b.x) < endpoint.x + nodeSize.width;
      assert.ok(!crossesText, "Canvas connection crossed an endpoint's text");
    }
  }
  // Canvas now uses clusterLayout/orbitalConnection (checked for every node and
  // edge above). Legacy radial/manual positions are user data, not its layout.
  // Preserve those bytes without applying obsolete routing assertions to them.
  assert.equal(readFileSync(new URL("../../../graph/layout.json", import.meta.url), "utf8"), saved);
  console.log(`Graph routing: PASS (${graph.edges.length} clear timeline routes; ${clusters.families.length} separated orbital families with boundary-anchored curves; canvas detour fixtures; focus and saved layout preserved)`);
} finally {
  await server.close();
}
