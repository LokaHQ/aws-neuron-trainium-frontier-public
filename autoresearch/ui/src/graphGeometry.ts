import type { Experiment, ResearchLink } from "./types";

export type Point = { x: number; y: number };
export const nodeSize = { width: 180, height: 146, centerX: 90, centerY: 24 };

/** Round a routed polyline without cutting across its clearance corridor. */
export function roundedRoute(input: Point[], radius = 12): string {
  const points = input.filter((point, index) => !index || point.x !== input[index - 1].x || point.y !== input[index - 1].y);
  if (!points.length) return "";
  let path = `M ${points[0].x} ${points[0].y}`;
  for (let index = 1; index < points.length - 1; index++) {
    const previous = points[index - 1], corner = points[index], next = points[index + 1];
    const incoming = Math.hypot(corner.x - previous.x, corner.y - previous.y);
    const outgoing = Math.hypot(next.x - corner.x, next.y - corner.y);
    const distance = Math.min(radius, incoming / 2, outgoing / 2);
    const before = { x: corner.x + (previous.x - corner.x) * distance / incoming, y: corner.y + (previous.y - corner.y) * distance / incoming };
    const after = { x: corner.x + (next.x - corner.x) * distance / outgoing, y: corner.y + (next.y - corner.y) * distance / outgoing };
    path += ` L ${before.x} ${before.y} Q ${corner.x} ${corner.y} ${after.x} ${after.y}`;
  }
  const last = points[points.length - 1];
  return `${path} L ${last.x} ${last.y}`;
}

/** Place a label on the longest horizontal routing segment, away from nodes. */
export function routeLabel(points: Point[]): Point & { room: boolean } {
  let best = { x: points[0]?.x ?? 0, y: points[0]?.y ?? 0, room: false };
  let longest = 0;
  for (let index = 1; index < points.length; index++) {
    const before = points[index - 1], after = points[index];
    const length = Math.abs(after.x - before.x);
    if (before.y === after.y && length > longest) {
      longest = length;
      best = { x: (before.x + after.x) / 2, y: before.y, room: length >= 140 };
    }
  }
  return best;
}

export function routeLabelCandidates(points: Point[]): Point[] {
  const segments = points.slice(1).flatMap((after, index) => {
    const before = points[index];
    return before.y === after.y && Math.abs(after.x - before.x) >= 170 ? [{ before, after }] : [];
  }).sort((a, b) => Math.abs(b.after.x - b.before.x) - Math.abs(a.after.x - a.before.x));
  return segments.flatMap(({ before, after }) => [0.5, 0.25, 0.75].map((fraction) => ({
    x: Math.max(Math.min(before.x, after.x) + 80,
      Math.min(Math.max(before.x, after.x) - 80, before.x + (after.x - before.x) * fraction)),
    y: before.y,
  })));
}

/** Connect orbital nodes at their rings, keeping departure tangents off labels. */
export function canvasConnection(source: Point, target: Point, obstacles: Point[] = []) {
  const from = { x: source.x + nodeSize.centerX, y: source.y + nodeSize.centerY };
  const to = { x: target.x + nodeSize.centerX, y: target.y + nodeSize.centerY };
  const direction = to.x >= from.x ? 1 : -1;
  const separated = Math.abs(to.x - from.x) >= nodeSize.width + 48;
  const start = { x: from.x + direction * 27, y: from.y };
  const end = { x: to.x + (separated ? -direction : direction) * 27, y: to.y };
  // Vertically stacked nodes share an outside lane; a direct cubic would cut
  // through the target's title and metrics when approaching from below.
  const lane = separated ? (from.x + to.x) / 2 : direction > 0
    ? Math.max(source.x, target.x) + nodeSize.width + 36
    : Math.min(source.x, target.x) - 36;
  let points = [start, { x: lane, y: start.y }, { x: lane, y: end.y }, end];
  const allNodes = [...new Set([source, target, ...obstacles])];
  const blocked = (route: Point[]) => allNodes.some((node) => route.slice(1).some((b, index) => {
    const a = route[index];
    // Endpoint stubs may cross their own orb row, never their title/metrics.
    const top = node === source || node === target ? node.y + 52 : node.y - 8;
    return a.x === b.x
      ? a.x > node.x - 8 && a.x < node.x + nodeSize.width + 8 && Math.max(a.y, b.y) > top && Math.min(a.y, b.y) < node.y + nodeSize.height + 8
      : a.y > top && a.y < node.y + nodeSize.height + 8 && Math.max(a.x, b.x) > node.x - 8 && Math.min(a.x, b.x) < node.x + nodeSize.width + 8;
  }));
  if (blocked(points)) {
    const xLanes = [lane, ...allNodes.flatMap((node) => [node.x - 24, node.x + nodeSize.width + 24])];
    const candidates: Point[][] = xLanes.filter((x) => [source, target].every((node) => x < node.x - 16 || x > node.x + nodeSize.width + 16)).map((x) => [
      { x: from.x + (x > from.x ? 27 : -27), y: from.y }, { x, y: from.y },
      { x, y: to.y }, { x: to.x + (x > to.x ? 27 : -27), y: to.y },
    ]);
    const yLanes = allNodes.flatMap((node) => [node.y - 24, node.y + nodeSize.height + 24]);
    for (const y of yLanes.filter((y) => [source, target].every((node) => y < node.y - 16 || y > node.y + nodeSize.height + 16))) {
      for (const s of [-1, 1]) for (const t of [-1, 1]) {
        const sx = s < 0 ? source.x - 24 : source.x + nodeSize.width + 24;
        const tx = t < 0 ? target.x - 24 : target.x + nodeSize.width + 24;
        candidates.push([{ x: from.x + s * 27, y: from.y }, { x: sx, y: from.y },
          { x: sx, y }, { x: tx, y }, { x: tx, y: to.y }, { x: to.x + t * 27, y: to.y }]);
      }
    }
    const length = (route: Point[]) => route.slice(1).reduce((sum, point, index) =>
      sum + Math.abs(point.x - route[index].x) + Math.abs(point.y - route[index].y), route.length * 12);
    candidates.sort((a, b) => length(a) - length(b));
    points = candidates.find((candidate) => !blocked(candidate)) ?? points;
  }
  return { path: roundedRoute(points, 12), label: routeLabel(points), points, obstructed: blocked(points) };
}

const changeNames: Record<string, string> = {
  depth: "Depth", embedding_width: "Width", hostmem_heads: "Memory heads",
  hostmem_rows: "Memory capacity", hostmem_orders: "Memory context",
  data_selection: "Data selection", cooldown_fraction: "Cooldown",
  matrix_lr: "Matrix LR", device_batch_size: "Batch size", value_embeds: "Value embeddings",
};

export function modelChanges(link: ResearchLink) {
  return link.changes.filter(({ key }) =>
    !/^(configuration_state|official_|leaderboard_|rules_status|data_selection_authority)/.test(key));
}

export function edgeSummary(link: ResearchLink): string {
  const meaningful = modelChanges(link);
  const priority = Object.keys(changeNames);
  const change = priority.map((key) => meaningful.find((item) => item.key === key)).find(Boolean) ?? meaningful[0];
  return change ? changeNames[change.key] ?? change.key.replaceAll("_", " ") : "Source lineage";
}

/** Select connected context without changing graph topology or saved positions. */
export function connectionFocus(nodes: Experiment[], edges: ResearchLink[], selected: string | null, edgeId: string | null, ancestors: boolean) {
  const active = new Set<string>();
  const links = new Set<string>();
  if (edgeId) {
    const edge = edges.find((link) => link.id === edgeId);
    if (edge) { active.add(edge.source); active.add(edge.target); links.add(edge.id); }
  } else if (selected) {
    active.add(selected);
    if (ancestors) {
      const byId = new Map(nodes.map((node) => [node.id, node]));
      const pending = [selected];
      for (const id of pending) {
        for (const parent of byId.get(id)?.parentIds ?? []) {
          if (!active.has(parent)) { active.add(parent); pending.push(parent); }
        }
      }
      for (const edge of edges) if (active.has(edge.source) && active.has(edge.target)) links.add(edge.id);
    } else {
      for (const edge of edges) {
        if (edge.source === selected || edge.target === selected) {
          active.add(edge.source); active.add(edge.target); links.add(edge.id);
        }
      }
    }
  }
  return { nodes: active, edges: links };
}
