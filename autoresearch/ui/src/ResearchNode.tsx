import { Handle, Position, type Node, type NodeProps } from "@xyflow/react";
import { memo, type CSSProperties } from "react";
import { type Experiment, metricValue, deltaValue, budgetLabel } from "./types";
export type FlowNode = Node<
  {
    experiment: Experiment;
    delta: number | null;
    dimmed: boolean;
    onPath: boolean;
    color: string;
    orbital?: boolean;
    orbScale?: number;
  },
  "research"
>;

export const ResearchNode = memo(function ResearchNode({
  data,
  selected,
}: NodeProps<FlowNode>) {
  const { experiment: run, delta, dimmed, onPath, color } = data;
  return (
    <div
      style={
        {
          "--orb-scale": data.orbScale ?? 1,
          "--node-color": run.isBest ? "var(--contrast)" : color,
        } as CSSProperties
      }
      className={`research-node ${data.orbital ? "orbital-node" : ""} ${selected ? "selected" : ""} ${run.isBest ? "best" : ""} ${dimmed ? "dimmed" : ""} ${onPath ? "on-path" : ""}`}
    >
      <Handle type="target" position={Position.Left} isConnectable={false} />
      <div className={`node-orb ${run.displayStatus}`}>
        <span>{String(run.number).padStart(2, "0")}</span>
      </div>
      <Handle type="source" position={Position.Right} isConnectable={false} />
      {!data.orbital && <>
      <div className="node-label">
        <strong className="node-title">{run.title}</strong>
        <span className="node-status">
          {run.resultSource === "official" ? run.officialResult?.rulesStatus ? "NON-COMPLIANT" : "OFFICIAL" : run.isBest ? "BEST" : run.displayStatus.toUpperCase()}
        </span>
      </div>
      <div className="node-primary">
        <span>
          {run.results.val_bpb
            ? metricValue(run.results.val_bpb)
            : "Unmeasured"}
        </span>
        <small>
          {delta !== null
            ? deltaValue(delta, "val_bpb")
            : run.results.val_bpb
              ? "BPB"
              : run.status}
        </small>
      </div>
      <div className="node-core">
        {budgetLabel(run.activeBudget ?? 14400)} · {" "}
        {run.resultSource === "official" && "official · "}
        CORE {run.results.core ? metricValue(run.results.core, "core") : "—"}
        {run.phase2Score !== null && <> · Score {run.phase2Score.toFixed(4)}</>}
        {run.composite != null && (
          <span className="node-comp">Composite {run.composite.toFixed(4)}{run.resultSource === "official" && !run.officialResult?.compositeEstimated ? "" : " est."}</span>
        )}
      </div>
      <div className="node-footer">
        <span>
          {run.results.step_ms ? metricValue(run.results.step_ms) : "Step —"}
        </span>
        <span>
          {run.results.tokens_per_second
            ? metricValue(run.results.tokens_per_second)
            : "tok/s —"}
        </span>
      </div>
      </>}
    </div>
  );
});
