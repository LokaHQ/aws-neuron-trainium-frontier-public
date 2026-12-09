import { type GraphData, type Layout } from "./types";
import { nodeSize, type Point } from "./graphGeometry";
import type { ElkNode } from "elkjs/lib/elk-api";

export type RoutedLayout = { positions: Layout; routes: Record<string, Point[]> };

export async function layeredLayout(graph: GraphData): Promise<RoutedLayout> {
  const { default: ELK } = await import("elkjs/lib/elk.bundled.js");
  const elk = new ELK();
  const result = await elk.layout<ElkNode>({
    id: "research",
    layoutOptions: {
      "elk.algorithm": "layered",
      "elk.direction": "RIGHT",
      "elk.edgeRouting": "ORTHOGONAL",
      "elk.spacing.nodeNode": "64",
      "elk.spacing.edgeEdge": "22",
      "elk.layered.spacing.edgeNodeBetweenLayers": "30",
      "elk.layered.spacing.nodeNodeBetweenLayers": "160",
      "elk.layered.considerModelOrder.strategy": "NODES_AND_EDGES",
    },
    children: graph.nodes.map((run) => ({
      id: run.id,
      width: nodeSize.width,
      height: nodeSize.height,
      layoutOptions: { "elk.portConstraints": "FIXED_POS" },
      ports: [
        { id: `${run.id}:in`, x: 0, y: nodeSize.centerY, width: 0, height: 0, layoutOptions: { "elk.port.side": "WEST" } },
        { id: `${run.id}:out`, x: nodeSize.width, y: nodeSize.centerY, width: 0, height: 0, layoutOptions: { "elk.port.side": "EAST" } },
      ],
    })),
    edges: graph.edges.map((edge) => ({
      id: edge.id,
      sources: [`${edge.source}:out`],
      targets: [`${edge.target}:in`],
    })),
  });
  const positions = Object.fromEntries(
    (result.children ?? []).map((node) => [
      node.id,
      { x: node.x ?? 0, y: node.y ?? 0 },
    ]),
  );
  const routes = Object.fromEntries(graph.edges.map((edge) => {
    const sections = result.edges?.find((item) => item.id === edge.id)?.sections;
    if (!sections?.length) throw new Error(`Layout omitted route ${edge.id}`);
    const points = sections.flatMap((section) => [section.startPoint, ...(section.bendPoints ?? []), section.endPoint]);
    const source = positions[edge.source], target = positions[edge.target];
    return [edge.id, [
      { x: source.x + nodeSize.centerX + 27, y: source.y + nodeSize.centerY },
      ...points,
      { x: target.x + nodeSize.centerX - 27, y: target.y + nodeSize.centerY },
    ]];
  }));
  return { positions, routes };
}

// Legacy fallback for Saved layout; existing manual positions override these coordinates.
export function radialLayout(graph: GraphData): Layout {
  const byId = new Map(graph.nodes.map((run) => [run.id, run]));
  const children = new Map(
    graph.nodes.map((run) => [
      run.id,
      graph.nodes.filter((child) => child.parentIds[0] === run.id),
    ]),
  );
  const leaves = graph.nodes.filter((run) => !children.get(run.id)?.length);
  const angles = new Map<string, number>();
  leaves.forEach((run, index) =>
    angles.set(
      run.id,
      -Math.PI * 0.85 + (index * Math.PI * 2) / Math.max(leaves.length, 1),
    ),
  );
  function angle(id: string): number {
    if (angles.has(id)) return angles.get(id)!;
    const descendants = children.get(id) ?? [];
    const values = descendants.map((run) => angle(run.id));
    const result = values.length
      ? Math.atan2(
          values.reduce((sum, value) => sum + Math.sin(value), 0),
          values.reduce((sum, value) => sum + Math.cos(value), 0),
        )
      : 0;
    angles.set(id, result);
    return result;
  }
  return Object.fromEntries(
    graph.nodes.map((run) => {
      const radius = run.depth * 240;
      const theta = angle(run.id);
      const rootOffset =
        run.parentIds.length === 0 && run.id !== graph.baseline
          ? (byId.size + 1) * 240
          : 0;
      return [
        run.id,
        {
          x: radius * Math.cos(theta) + rootOffset,
          y: radius * Math.sin(theta),
        },
      ];
    }),
  );
}
