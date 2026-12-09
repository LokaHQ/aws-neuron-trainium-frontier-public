import {
  BaseEdge,
  EdgeLabelRenderer,
  getBezierPath,
  type Edge,
  type EdgeProps,
} from "@xyflow/react";
import { type ResearchLink, deltaValue } from "./types";
import { canvasConnection, edgeSummary, roundedRoute, routeLabel, type Point } from "./graphGeometry";
import { useUI } from "./store";
export type FlowEdge = Edge<
  { link: ResearchLink; onPath: boolean; dimmed: boolean; focused: boolean;
    secondary: boolean; color: string; showLabel: boolean; label?: Point; curvePath?: string; scale?: number; route?: Point[]; from?: Point; to?: Point },
  "research"
>;
export function ResearchEdge({
  id,
  data,
  selected,
  ...props
}: EdgeProps<FlowEdge>) {
  const selectEdge = useUI((state) => state.selectEdge);
  const [fallback, x, y] = getBezierPath(props);
  const geometry = data?.curvePath
    ? { path: data.curvePath, label: data.label ?? { x, y } }
    : data?.route?.length
    ? { path: roundedRoute(data.route), label: routeLabel(data.route.slice(1, -1)) }
    : data?.from && data.to ? canvasConnection(data.from, data.to)
    : { path: fallback, label: { x, y, room: true } };
  const delta = data?.link.metrics.val_bpb.delta ?? null;
  const active = selected || data?.focused || data?.onPath;
  const label = data?.label ?? geometry.label;
  return (
    <>
      {active && <path d={geometry.path} fill="none" stroke="var(--canvas)" strokeWidth={7 * (data?.scale ?? 1)} opacity={0.95} className="edge-clearance" />}
      <BaseEdge
        id={id}
        path={geometry.path}
        markerEnd={props.markerEnd}
        interactionWidth={28}
        style={{
          stroke: data?.color,
          strokeWidth: (active ? 2 : 1.2) * (data?.scale ?? 1),
          strokeDasharray: data?.secondary ? "6 6" : undefined,
          strokeLinecap: "round",
          strokeLinejoin: "round",
          opacity: data?.dimmed ? 0.08 : active ? 1 : data?.secondary ? 0.45 : 0.72,
        }}
      />
      {data?.showLabel && !data.dimmed && <EdgeLabelRenderer>
        <button
          type="button"
          aria-label={`Inspect connection: ${data.link.source} to ${data.link.target}`}
          onClick={() => selectEdge(id)}
          className={`edge-label nodrag nopan ${active ? "selected" : ""}`}
          style={{
            transform: `translate(-50%, -50%) translate(${label.x}px, ${label.y}px)`,
          }}
        >
          {edgeSummary(data.link)}
          {delta !== null && <span>{deltaValue(delta, "val_bpb")} BPB</span>}
        </button>
      </EdgeLabelRenderer>}
    </>
  );
}
