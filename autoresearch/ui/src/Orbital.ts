import type { GraphData, Layout } from "./types";
import { nodeSize, type Point } from "./graphGeometry";

export type Family = {
  id: string;
  title: string;
  members: string[];
  center: Point;
  rings: number[];
  radius: number;
};

// Families follow the primary source. Supporting sources remain visible as links.
export function clusterLayout(graph: GraphData): {
  positions: Layout; families: Family[]; familyOf: Record<string, string>;
} {
  const runs = [...graph.nodes].sort((a, b) => a.number - b.number);
  const byId = new Map(runs.map((run) => [run.id, run]));
  const children = new Map<string, number>();
  for (const run of runs) {
    const parent = run.parentIds[0];
    if (parent) children.set(parent, (children.get(parent) ?? 0) + 1);
  }
  const hubs = new Set(runs.filter((run) => run.id === graph.baseline || !run.parentIds.length ||
    (children.get(run.id) ?? 0) >= 4).map((run) => run.id));
  const familyOf: Record<string, string> = {};
  for (const run of runs) {
    let ancestor = run;
    const visited = new Set<string>();
    while (!hubs.has(ancestor.id) && !visited.has(ancestor.id)) {
      visited.add(ancestor.id);
      const parent = byId.get(ancestor.parentIds[0]);
      if (!parent) break;
      ancestor = parent;
    }
    familyOf[run.id] = ancestor.id;
  }
  const families = runs.filter((run) => hubs.has(run.id)).map((hub): Family => {
    const members = runs.filter((run) => familyOf[run.id] === hub.id).map((run) => run.id);
    const rings: number[] = [];
    let remaining = members.length - 1;
    for (let ring = 0; remaining > 0; ring++) {
      rings.push(240 + ring * 220);
      remaining -= 8 + ring * 4;
    }
    return { id: hub.id, title: hub.title, members, center: { x: 0, y: 0 }, rings,
      radius: (rings.at(-1) ?? 0) + 150 };
  });
  const outer = families.filter((family) => family.id !== graph.baseline);
  const maxRadius = Math.max(300, ...families.map((family) => family.radius));
  const orbit = Math.max(2 * maxRadius + 140,
    (2 * maxRadius + 180) / (2 * Math.sin(Math.PI / Math.max(outer.length, 2))));
  outer.forEach((family, index) => {
    const theta = -Math.PI / 2 + index * Math.PI * 2 / outer.length;
    family.center = { x: Math.cos(theta) * orbit, y: Math.sin(theta) * orbit };
  });
  const positions: Layout = {};
  for (const family of families) {
    const place = (id: string, x: number, y: number) => {
      positions[id] = { x: family.center.x + x - nodeSize.centerX,
        y: family.center.y + y - nodeSize.centerY };
    };
    place(family.id, 0, 0);
    const members = family.members.filter((id) => id !== family.id);
    let offset = 0;
    family.rings.forEach((radius, ring) => {
      const count = Math.min(members.length - offset, 8 + ring * 4);
      for (let index = 0; index < count; index++) {
        const theta = -Math.PI / 2 + index * Math.PI * 2 / count + ring * 0.18;
        place(members[offset + index], Math.cos(theta) * radius, Math.sin(theta) * radius);
      }
      offset += count;
    });
  }
  return { positions, families, familyOf };
}

// Curves leave and enter the circular node boundary; same-family links follow its orbit.
export function orbitalConnection(source: Point, target: Point, origin: Point, radius = 38) {
  const a = { x: source.x + nodeSize.centerX, y: source.y + nodeSize.centerY };
  const b = { x: target.x + nodeSize.centerX, y: target.y + nodeSize.centerY };
  const length = Math.hypot(b.x - a.x, b.y - a.y);
  if (length < 1) return { path: `M ${a.x} ${a.y}`, label: a };
  const midpoint = { x: (a.x + b.x) / 2, y: (a.y + b.y) / 2 };
  const radial = { x: midpoint.x - origin.x, y: midpoint.y - origin.y };
  const radialLength = Math.hypot(radial.x, radial.y);
  const bend = Math.min(length * 0.28, 240);
  const normal = radialLength > 1
    ? { x: radial.x / radialLength, y: radial.y / radialLength }
    : { x: -(b.y - a.y) / length, y: (b.x - a.x) / length };
  const control = { x: midpoint.x + normal.x * bend, y: midpoint.y + normal.y * bend };
  const boundary = (p: Point) => {
    const distance = Math.hypot(control.x - p.x, control.y - p.y);
    const offset = Math.min(radius, length * 0.49);
    return { x: p.x + (control.x - p.x) / distance * offset,
      y: p.y + (control.y - p.y) / distance * offset };
  };
  const start = boundary(a), end = boundary(b);
  return {
    path: `M ${start.x} ${start.y} Q ${control.x} ${control.y} ${end.x} ${end.y}`,
    label: { x: (start.x + 2 * control.x + end.x) / 4,
      y: (start.y + 2 * control.y + end.y) / 4 },
  };
}
