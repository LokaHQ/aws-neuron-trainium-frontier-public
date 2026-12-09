import { useCallback, useEffect, useMemo, useRef, useState } from "react";
import {
  ViewportPortal,
  Controls,
  ControlButton,
  MiniMap,
  ReactFlow,
  ReactFlowProvider,
  MarkerType,
  useNodesInitialized,
  useNodesState,
  useReactFlow,
  useViewport,
  getViewportForBounds,
  type MiniMapNodeProps,
} from "@xyflow/react";
import "@xyflow/react/dist/style.css";
import {
  type GraphData,
  type Experiment,
  type ResearchLink,
  metricValue,
  deltaValue,
} from "./types";
import { ResearchNode, type FlowNode } from "./ResearchNode";
import { ResearchEdge, type FlowEdge } from "./ResearchEdge";
import { layeredLayout } from "./Timeline";
import { clusterLayout, orbitalConnection } from "./Orbital";
import { useUI } from "./store";
import { connectionFocus, edgeSummary, modelChanges, routeLabel, routeLabelCandidates, type Point } from "./graphGeometry";
const nodeTypes = { research: ResearchNode };
const edgeTypes = { research: ResearchEdge };
export function matches(
  run: Experiment,
  filter: string,
  query: string,
): boolean {
  return (
    (filter === "all" || run.displayStatus === filter) &&
    (!query ||
      [run.title, run.id, run.summary]
        .join(" ")
        .toLowerCase()
        .includes(query.toLowerCase()))
  );
}
function MiniMapCircle({ id, x, y, color, onClick }: MiniMapNodeProps) {
  return (
    <circle
      className="minimap-node"
      cx={x + 90}
      cy={y + 24}
      r={24}
      fill={color}
      stroke={color}
      strokeWidth={4}
      aria-label={`Focus ${id}`}
      onClick={(event) => {
        event.stopPropagation();
        onClick?.(event, id);
      }}
    />
  );
}
function Canvas({
  graph,
  reportError,
}: {
  graph: GraphData;
  reportError: (value: string) => void;
}) {
  const [nodes, setNodes, onNodesChange] = useNodesState<FlowNode>([]);
  const [routes, setRoutes] = useState<Record<string, Point[]>>({});
  const [activeFamily, setActiveFamily] = useState<string | null>(null);
  const [traceAncestors, setTraceAncestors] = useState(false);
  const canvasRef = useRef<HTMLDivElement>(null);
  const hoverAfter = useRef(0);
  const [smallViewport, setSmallViewport] = useState(window.innerWidth < 760);
  useEffect(() => {
    const resize = () => setSmallViewport(window.innerWidth < 760);
    window.addEventListener("resize", resize);
    return () => window.removeEventListener("resize", resize);
  }, []);
  const initialized = useNodesInitialized();
  const topology = graph.nodes
    .map((run) => `${run.id}:${run.parentIds.join(",")}`)
    .join("|");
  const lastFit = useRef("");
  const [arranged, setArranged] = useState("");
  const [hover, setHover] = useState<{
    run?: Experiment;
    link?: ResearchLink;
    x: number;
    y: number;
  } | null>(null);
  const {
    selected,
    edge,
    select,
    selectEdge,
    view,
    bestPath,
    filter,
    query,
    theme,
    toggleTheme,
  } = useUI();
  const orbital = view === "canvas";
  const clusters = useMemo(() => clusterLayout(graph), [topology]);
  const arrangementKey = `${view}:${topology}:${smallViewport ? "compact" : "wide"}`;
  const flow = useReactFlow<FlowNode, FlowEdge>();
  const { zoom } = useViewport();
  const edgeScale = Math.min(6, Math.max(1, 0.65 / zoom));
  const orbScale = Math.min(2.7, Math.max(1, 0.32 / zoom));
  const focus = useMemo(() => connectionFocus(graph.nodes, graph.edges, selected, edge, traceAncestors),
    [graph.nodes, graph.edges, selected, edge, traceAncestors]);
  const fitContext = useCallback((ids: string[], duration = 300, reservePanel = true) => {
    const element = canvasRef.current;
    const available = ids.map((id) => flow.getNode(id)).filter((node) => node !== undefined);
    if (!element || !available.length) return;
    const top = smallViewport ? 20 : 175;
    const width = Math.max(260, element.clientWidth - ((selected || edge) && reservePanel && !smallViewport ? 490 : 48));
    const height = Math.max(220, element.clientHeight - top - 65);
    const viewport = getViewportForBounds(flow.getNodesBounds(available), width, height, 0.04, 1, 0.2);
    hoverAfter.current = Date.now() + duration + 150;
    setHover(null);
    void flow.setViewport({ ...viewport, x: viewport.x + 24, y: viewport.y + top }, { duration });
  }, [flow, smallViewport, selected, edge]);
  useEffect(() => setTraceAncestors(false), [selected, edge]);
  useEffect(() => {
    let cancelled = false;
    (view === "timeline"
      ? layeredLayout(graph)
      : Promise.resolve({ positions: clusters.positions, routes: {} })
    )
      .then((automatic) => {
        if (cancelled) return;
        setRoutes(automatic.routes);
        setNodes(() =>
          graph.nodes.map((run) => ({
            id: run.id,
            type: "research",
            ariaLabel: `${run.title} experiment`,
            position: automatic.positions[run.id],
            data: {
              experiment: run,
              delta: null,
              dimmed: false,
              onPath: false,
              color: graph.categories[run.categories[0]]?.color ?? "#1877F2",
            },
          })),
        );
        setArranged(arrangementKey);
      })
      .catch((error: unknown) =>
        reportError(`Layout failed: ${String(error)}`),
      );
    return () => {
      cancelled = true;
    };
  // Budget/result refreshes update node data below, not coordinates or ELK routes.
  }, [topology, view, setNodes, arrangementKey, reportError]);
  useEffect(() => {
    if (
      initialized &&
      arranged === arrangementKey &&
      lastFit.current !== arrangementKey
    ) {
      lastFit.current = arrangementKey;
      if (orbital) fitContext(graph.nodes.map((run) => run.id), 0);
      else void flow.fitView({ padding: 0.22, duration: 0, maxZoom: 1.1 });
    }
  }, [initialized, arranged, arrangementKey, flow, fitContext, orbital]);
  useEffect(() => {
    if (!initialized || arranged !== arrangementKey) return;
    if (selected) fitContext([selected]);
    else if (edge) {
      const link = graph.edges.find((item) => item.id === edge);
      if (link) fitContext([link.source, link.target]);
    }
  }, [selected, edge, initialized, arranged, arrangementKey, fitContext]);
  const displayed = useMemo(
    () =>
      nodes.map((node) => {
        const run = graph.nodes.find((item) => item.id === node.id) ?? node.data.experiment;
        const link = graph.edges.find(
          (item) => item.target === run.id && item.source === run.parentIds[0],
        );
        return {
          ...node,
          selected: selected === run.id,
          draggable: false,
          data: {
            ...node.data,
            experiment: run,
            orbital,
            orbScale,
            color:
              theme === "light" &&
              ["#FFFFFF", "#E5E5E5"].includes(node.data.color)
                ? "#050517"
                : node.data.color,
            delta: link?.metrics.val_bpb.delta ?? null,
            dimmed:
              !matches(run, filter, query) ||
              (focus.nodes.size > 0 && !focus.nodes.has(run.id)) ||
              (orbital && activeFamily !== null && !focus.nodes.size && clusters.familyOf[run.id] !== activeFamily) ||
              (bestPath && !graph.best.path.includes(run.id)),
            onPath: bestPath && graph.best.path.includes(run.id),
          },
        };
      }),
    [nodes, graph, selected, view, filter, query, bestPath, theme, focus, orbital, orbScale, activeFamily, clusters],
  );
  const positioned = new Map(displayed.map((node) => [node.id, node]));
  const labels: Point[] = [];
  const edges: FlowEdge[] = [...graph.edges].sort((a, b) =>
    Number(b.id === edge || b.id === hover?.link?.id) - Number(a.id === edge || a.id === hover?.link?.id)
  ).map((link) => {
    const focused = focus.edges.has(link.id) || hover?.link?.id === link.id;
    const color = focused || bestPath ? "#1877F2" : theme === "dark" ? "#7487ad" : "#7b8daa";
    const source = positioned.get(link.source), target = positioned.get(link.target);
    const sourceFamily = clusters.familyOf[link.source];
    const origin = sourceFamily === clusters.familyOf[link.target]
      ? clusters.families.find((family) => family.id === sourceFamily)?.center ?? { x: 0, y: 0 }
      : { x: 0, y: 0 };
    const curve = orbital && source && target
      ? orbitalConnection(source.position, target.position, origin, 32 * orbScale + 7) : undefined;
    const showLabel = focused && (!traceAncestors || link.target === selected || edge === link.id)
      || !focus.nodes.size && zoom >= 0.9 && link.metrics.val_bpb.delta != null;
    const routing = view === "timeline" ? routes[link.id]?.slice(1, -1) ?? [] : [];
    const candidates = curve ? focused && zoom >= 0.35 ? [curve.label] : [] : routeLabelCandidates(routing);
    if (!candidates.length && routing.length && (link.id === edge || link.id === hover?.link?.id)) candidates.push(routeLabel(routing));
    const label = showLabel ? candidates.find((point) => labels.every((other) =>
      Math.abs(point.x - other.x) > 160 || Math.abs(point.y - other.y) > 48)) : undefined;
    if (label) labels.push(label);
    return {
    id: link.id,
    source: link.source,
    target: link.target,
    type: "research",
    selected: edge === link.id,
    zIndex: focused ? 3 : 0,
    focusable: true,
    ariaLabel: `${link.source} to ${link.target}: ${edgeSummary(link)}`,
    markerEnd: {
      type: MarkerType.ArrowClosed,
      color,
      width: (orbital ? 8 * edgeScale : 12),
      height: (orbital ? 8 * edgeScale : 12),
      markerUnits: "userSpaceOnUse",
    },
    data: {
      link,
      curvePath: curve?.path,
      scale: orbital ? edgeScale : 1,
      color,
      focused,
      secondary: target?.data.experiment.parentIds[0] !== link.source,
      route: view === "timeline" ? routes[link.id] : undefined,
      from: source?.position,
      to: target?.position,
      showLabel: label !== undefined,
      label,
      onPath:
        bestPath &&
        graph.best.path.includes(link.source) &&
        graph.best.path.includes(link.target),
      dimmed:
        !!source?.data.dimmed || !!target?.data.dimmed ||
        focus.nodes.size > 0 && !focus.edges.has(link.id),
    },
  };
  });
  const hoverLink = hover?.run
    ? graph.edges.find(
        (link) =>
          link.target === hover.run?.id &&
          link.source === hover.run.parentIds[0],
      )
    : undefined;
  const focusedLink = graph.edges.find((link) => link.id === edge);
  const focusTitle = selected ?? (focusedLink
    ? `Run ${graph.nodes.find((run) => run.id === focusedLink.source)?.number} → Run ${graph.nodes.find((run) => run.id === focusedLink.target)?.number}`
    : "Selected connection");
  return (
    <div className={`graph-canvas ${focus.nodes.size ? "has-focus" : ""}`} ref={canvasRef}>
      <ReactFlow<FlowNode, FlowEdge>
        nodes={displayed}
        edges={edges}
        nodeTypes={nodeTypes}
        edgeTypes={edgeTypes}
        onNodesChange={onNodesChange}
        onNodeClick={(_, node) => {
          setHover(null);
          select(node.id);
        }}
        onEdgeClick={(_, link) => {
          setHover(null);
          selectEdge(link.id);
        }}
        onNodeMouseEnter={(event, node) => {
          if (Date.now() < hoverAfter.current) return;
          setHover({
            run: node.data.experiment,
            x: event.clientX,
            y: event.clientY,
          });
        }}
        onNodeMouseLeave={() => setHover(null)}
        onEdgeMouseEnter={(event, link) => {
          if (Date.now() < hoverAfter.current) return;
          setHover({
            link: link.data?.link,
            x: event.clientX,
            y: event.clientY,
          });
        }}
        onEdgeMouseLeave={() => setHover(null)}
        onMoveStart={() => setHover(null)}
        onPaneClick={() => { select(null); selectEdge(null); setHover(null); }}
        nodesConnectable={false}
        edgesReconnectable={false}
        deleteKeyCode={null}
        minZoom={0.04}
        maxZoom={1.6}
        fitView
        proOptions={{ hideAttribution: false }}
      >
        {orbital && (
          <ViewportPortal>
            {clusters.families.map((family) => (
              <div className={`orbital-family ${activeFamily === family.id ? "active" : ""} ${activeFamily && activeFamily !== family.id ? "muted" : ""}`} key={family.id}
                style={{ left: family.center.x, top: family.center.y }}>
                <svg className="family-orbits" width={family.radius * 2} height={family.radius * 2}
                  style={{ left: -family.radius, top: -family.radius }} aria-hidden="true">
                  <circle cx={family.radius} cy={family.radius} r={family.radius - 28} className="family-halo" />
                  {family.rings.map((radius) => <circle key={radius} cx={family.radius} cy={family.radius} r={radius} className="family-ring" />)}
                </svg>
                <button className="family-title nodrag nopan"
                  style={{ top: -family.radius - 15, transform: `translate(-50%, -50%) scale(${Math.min(7, Math.max(1, 0.8 / zoom))})` }}
                  onClick={() => { select(null); selectEdge(null); setActiveFamily(family.id); fitContext(family.members, 300, false); }} aria-label={`Explore ${family.id} family: ${family.members.length} experiments`}>
                  <strong>{family.id.replace(/^0?(\d+)-/, "Run $1 · ").replaceAll("-", " ")}</strong>
                  <span>{family.members.length} {family.members.length === 1 ? "experiment" : "experiments"} <span aria-hidden="true">↗</span></span>
                </button>
              </div>
            ))}
          </ViewportPortal>
        )}
        <Controls
          showInteractive={false}
          showFitView={!orbital}
          fitViewOptions={{ padding: 0.22, maxZoom: 1.1 }}
        >
          {orbital && <ControlButton aria-label="Fit orbital overview" title="Fit orbital overview"
            onClick={() => { select(null); selectEdge(null); setActiveFamily(null); fitContext(graph.nodes.map((run) => run.id), 300, false); }}>
            <svg viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="1.6" aria-hidden="true"><path d="M8 3H3v5m13-5h5v5M3 16v5h5m13-5v5h-5" /></svg>
          </ControlButton>}
          <ControlButton
            onClick={toggleTheme}
            aria-label={
              theme === "dark" ? "Switch to light mode" : "Switch to dark mode"
            }
            title={
              theme === "dark" ? "Switch to light mode" : "Switch to dark mode"
            }
          >
            <svg
              viewBox="0 0 24 24"
              fill="none"
              stroke="currentColor"
              strokeWidth="1.6"
              aria-hidden="true"
            >
              {theme === "dark" ? (
                <>
                  <circle cx="12" cy="12" r="4" />
                  <path d="M12 2v2m0 16v2M2 12h2m16 0h2M5 5l1.5 1.5m11 11L19 19M5 19l1.5-1.5m11-11L19 5" />
                </>
              ) : (
                <path d="M20.5 13.5A8.5 8.5 0 0 1 10.5 3.5a8.5 8.5 0 1 0 10 10Z" />
              )}
            </svg>
          </ControlButton>
        </Controls>
        <MiniMap<FlowNode>
          pannable
          zoomable
          style={{
            width: smallViewport ? 104 : 160,
            height: smallViewport ? 68 : 104,
          }}
          nodeComponent={MiniMapCircle}
          bgColor={theme === "dark" ? "#090d23" : "#FFFFFF"}
          maskColor={theme === "dark" ? "#050517a8" : "#e5e5e580"}
          maskStrokeColor="#1877F2"
          maskStrokeWidth={1}
          ariaLabel="Research overview: click to navigate, drag to pan, scroll to zoom"
          nodeColor={(node) =>
            node.data.experiment.isBest
              ? theme === "dark"
                ? "#FFFFFF"
                : "#050517"
              : node.data.color
          }
          onClick={(_, position) =>
            void flow.setCenter(position.x, position.y, {
              zoom: flow.getZoom(),
              duration: 200,
            })
          }
          onNodeClick={(_, node) =>
            void flow.setCenter(node.position.x + 90, node.position.y + 24, {
              zoom: Math.max(flow.getZoom(), 0.9),
              duration: 200,
            })
          }
        />
      </ReactFlow>
      {orbital && <div className="canvas-overview">
        <button onClick={() => { select(null); selectEdge(null); setActiveFamily(null); fitContext(graph.nodes.map((run) => run.id), 300, false); }}>Overview</button>
      </div>}
      {focus.nodes.size > 0 && (
        <div className="graph-focus-bar" role="group" aria-label="Connection focus">
          <div><span className="eyebrow">{traceAncestors ? "ANCESTRY" : "CONNECTIONS"}</span><strong>{focusTitle}</strong><small>{focus.nodes.size} runs · {focus.edges.size} {focus.edges.size === 1 ? "connection" : "connections"}</small></div>
          <button onClick={() => fitContext([...focus.nodes])}>Fit connections</button>
          {selected && <button aria-pressed={traceAncestors} onClick={() => setTraceAncestors(!traceAncestors)}>{traceAncestors ? "Direct connections" : "Trace ancestors"}</button>}
          <button aria-label="Clear connection focus" onClick={() => { select(null); selectEdge(null); setHover(null); }}>×</button>
        </div>
      )}
      <div className="canvas-caption">
        <span className="edge-legend-line" />
        {view === "timeline"
          ? "Source parent → experiment"
          : "Source families · click a family to explore"}
        <span className="edge-legend-line secondary" />
        <span>Additional source</span>
      </div>
      {hover && (
        <div
          className="hover-card"
          style={{
            left: Math.max(8, Math.min(hover.x + 18, window.innerWidth - 330)),
            top: Math.max(12, Math.min(hover.y + 14, window.innerHeight - 540)),
          }}
        >
          {hover.run ? (
            <>
              <span className="eyebrow">EXPERIMENT PREVIEW</span>
              <h3>{hover.run.title}</h3>
              <p>{hover.run.summary}</p>
              {hover.run.resultSource === "official" && <p>Official · {hover.run.officialResult?.submissionId}{hover.run.officialResult?.rulesStatus ? " · Non-compliant historical result" : ""}</p>}
              <dl>
                <dt>Validation BPB</dt>
                <dd>{metricValue(hover.run.results.val_bpb)}</dd>
                <dt>CORE</dt>
                <dd>{metricValue(hover.run.results.core, "core")}</dd>
                <dt>Composite{hover.run.resultSource === "official" && !hover.run.officialResult?.compositeEstimated ? "" : " (est.)"}</dt>
                <dd>
                  {hover.run.composite == null
                    ? "Needs BPB and CORE"
                    : hover.run.composite.toFixed(4)}
                </dd>
                <dt>50/50 score</dt>
                <dd>
                  {hover.run.phase2Score === null
                    ? "Awaiting normalized scores"
                    : hover.run.phase2Score.toFixed(4)}
                </dd>
                <dt>Δ BPB vs parent</dt>
                <dd>
                  {deltaValue(
                    hoverLink?.metrics.val_bpb.delta ?? null,
                    "val_bpb",
                  )}
                </dd>
                <dt>Step time</dt>
                <dd>{metricValue(hover.run.results.step_ms)}</dd>
                <dt>Δ step vs parent</dt>
                <dd>
                  {deltaValue(
                    hoverLink?.metrics.step_ms.delta ?? null,
                    "step_ms",
                  )}{" "}
                  ms
                </dd>
                <dt>Throughput</dt>
                <dd>{metricValue(hover.run.results.tokens_per_second)}</dd>
                <dt>State</dt>
                <dd>
                  {hover.run.displayStatus} · {hover.run.status}
                </dd>
              </dl>
            </>
          ) : (
            hover.link && (
              <>
                <span className="eyebrow">SOURCE CONNECTION</span>
                <h3>{edgeSummary(hover.link)}</h3>
                <p>{hover.link.source} → {hover.link.target}</p>
                {modelChanges(hover.link).slice(0, 3).map((change) => (
                  <p key={change.key}>
                    {change.key.replaceAll("_", " ")}: {String(change.before)} →{" "}
                    {String(change.after)}
                  </p>
                ))}
                <dl>
                  {Object.entries(hover.link.metrics).map(([key, value]) => (
                    <div className="hover-metric" key={key}>
                      <dt>{key}</dt>
                      <dd>
                        {deltaValue(value.delta, key, value.after?.unit)}
                        {value.reason && <small>{value.reason}</small>}
                      </dd>
                    </div>
                  ))}
                </dl>
                <p>Click the edge for the full comparison.</p>
              </>
            )
          )}
        </div>
      )}
    </div>
  );
}
export function Graph(props: Parameters<typeof Canvas>[0]) {
  return (
    <ReactFlowProvider>
      <Canvas {...props} />
    </ReactFlowProvider>
  );
}
