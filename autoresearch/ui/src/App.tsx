import { useCallback, useEffect, useMemo, useRef, useState } from "react";
import { Graph, matches } from "./Graph";
import { NodeDrawer } from "./NodeDrawer";
import {
  type GraphData,
  type Budget,
  budgets,
  budgetLabel,
  graphAtBudget,
  apiBase,
  staticSite,
} from "./types";
import { useUI } from "./store";
import { ScoreCards } from "./ScoreCards";
async function readJSON(path: string) {
  const response = await fetch(path, { cache: "no-store" });
  if (!response.ok) throw new Error(`${path}: HTTP ${response.status}`);
  return response.json();
}
export function App() {
  const [sidebarOpen, setSidebarOpen] = useState(false);
  const [budget, setBudget] = useState<Budget>(14400);
  const [graph, setGraph] = useState<GraphData | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [uiError, setUIError] = useState<string | null>(null);
  // A dismissed notice stays hidden until its text changes.
  const [dismissedNotice, setDismissedNotice] = useState<string | null>(null);
  const [connected, setConnected] = useState(false);
  const budgetGraph = useMemo(
    () => (graph ? graphAtBudget(graph, budget) : null),
    [graph, budget],
  );
  const previous = useRef("");
  const state = useUI();
  useEffect(() => {
    document.documentElement.dataset.theme = state.theme;
    document.documentElement.style.colorScheme = state.theme;
  }, [state.theme]);
  const reportError = useCallback((message: string) => setUIError(message), []);
  useEffect(() => {
    let active = true;
    let timer: ReturnType<typeof setTimeout>;
    const poll = async () => {
      try {
        const value = await readJSON(apiBase + (staticSite ? "graph.json" : "graph"));
        if (!active) return;
        if (value.graph.schema_version !== 6)
          throw new Error(
            "Unsupported graph schema; rebuild the UI and graph together.",
          );
        const encoded = JSON.stringify(value.graph);
        if (encoded !== previous.current) {
          previous.current = encoded;
          setGraph(value.graph);
        }
        setError(value.error);
        setConnected(true);
      } catch (failure) {
        if (active) {
          setError(`Cannot refresh the graph: ${String(failure)}`);
          setConnected(false);
        }
      } finally {
        if (active && !staticSite) timer = setTimeout(poll, 1500);
      }
    };
    void poll();
    return () => {
      active = false;
      clearTimeout(timer);
    };
  }, [reportError]);
  if (!graph || !budgetGraph)
    return (
      <main className="loading">
        <span className="brand-mark">AR</span>
        <p className="loading-title">Loading experiment graph</p>
        <p>{error ?? (staticSite ? "Loading the published snapshot…" : "Reading the local research ledger…")}</p>
      </main>
    );
  const winner = graph.nodes.find((run) => run.id === graph.best.id);
  const visible = graph.nodes.filter(
    (run) =>
      matches(run, state.filter, state.query) &&
      (!state.bestPath || graph.best.path.includes(run.id)),
  );
  return (
    <div className="app-shell">
      <aside className={`sidebar ${sidebarOpen ? "is-open" : ""}`}>
        <a href={import.meta.env.BASE_URL} className="brand">
          <span className="brand-mark">AR</span>
          <span>
            AutoResearch<small>TRAINIUM FRONTIER</small>
          </span>
        </a>
        <div className="workspace-label">
          <span className="eyebrow">RESEARCH WORKSPACE</span>
          <strong>Phase 2</strong>
          <p>Ideas → evidence → next experiment</p>
        </div>
        <div className="sidebar-section">
          <label htmlFor="search" className="eyebrow">
            FIND AN EXPERIMENT
          </label>
          <div className="search-box">
            <span>⌕</span>
            <input
              id="search"
              placeholder="Search name or ID…"
              value={state.query}
              onChange={(event) => state.setQuery(event.target.value)}
            />
            {state.query && (
              <button
                onClick={() => state.setQuery("")}
                aria-label="Clear search"
              >
                ×
              </button>
            )}
          </div>
        </div>
        <div className="sidebar-section filters">
          <span className="eyebrow">VIEWS</span>
          <button
            className={
              state.filter === "all" && !state.bestPath ? "active" : ""
            }
            onClick={() => {
              state.setFilter("all");
              state.setBestPath(false);
            }}
          >
            <span>All experiments</span>
            <b>{graph.nodes.length}</b>
          </button>
          <button
            className={state.bestPath ? "active" : ""}
            disabled={!winner}
            onClick={() => {
              state.setBestPath(!state.bestPath);
              state.setFilter("all");
            }}
          >
            <span>Path to best</span>
            <b>{graph.best.path.length || "—"}</b>
          </button>
          {["keep", "discard", "failed", "running"].map((filter) => (
            <button
              key={filter}
              className={state.filter === filter ? "active" : ""}
              onClick={() => {
                state.setFilter(filter);
                state.setBestPath(false);
              }}
            >
              <span>
                <i className={`status-dot ${filter}`} />
                {
                  (
                    {
                      keep: "Kept",
                      discard: "Discarded",
                      failed: "Failed",
                      running: "Running",
                    } as Record<string, string>
                  )[filter]
                }
              </span>
              <b>
                {
                  graph.nodes.filter((run) => run.displayStatus === filter)
                    .length
                }
              </b>
            </button>
          ))}
        </div>
        <div className="sidebar-section experiment-list">
          <div className="section-title">
            <span className="eyebrow">EXPERIMENTS</span>
            <span>{visible.length}</span>
          </div>
          {visible.length ? (
            visible.map((run) => (
              <button
                className={state.selected === run.id ? "selected" : ""}
                key={run.id}
                onClick={() => state.select(run.id)}
              >
                <span className="run-number">
                  {String(run.number).padStart(2, "0")}
                </span>
                <span>
                  <strong>{run.title}</strong>
                  <small>{run.id}</small>
                </span>
                {run.isBest && (
                  <i className="best-mark" aria-label="Best result">
                    ★
                  </i>
                )}
              </button>
            ))
          ) : (
            <p className="muted">No matching experiments.</p>
          )}
        </div>
        <div className="sidebar-footer">
          <span className={`connection-dot ${connected ? "online" : ""}`} />
          {connected ? (staticSite ? "Published snapshot" : "Local · live refresh") : "Disconnected"}
          <small>Ledger remains the source of truth</small>
        </div>
      </aside>
      <main className="workspace">
        <header className="page-header">
          <div>
            <div className="wordmark">
              <img className="loka-logo" src={`${import.meta.env.BASE_URL}favicon.svg`} alt="Loka" />
              AutoResearch
            </div>
          </div>
          <div className="header-count">
            <strong>{graph.nodes.length}</strong>
            <span>experiments</span>
          </div>
        </header>
        {(error || uiError) && (error ?? uiError) !== dismissedNotice && (
          <div className="error-banner" role="alert">
            <span>{error ?? uiError}</span>
            <button
              type="button"
              aria-label="Dismiss notice"
              onClick={() => setDismissedNotice(error ?? uiError)}
            >
              ×
            </button>
          </div>
        )}
        <ScoreCards graph={graph} />
        <section
          className="graph-workspace"
          aria-label="Experiment graph workspace"
        >
          <div className="graph-toolbar">
            <button
              className={`browse-button ${sidebarOpen ? "active" : ""}`}
              onClick={() => setSidebarOpen(!sidebarOpen)}
              aria-expanded={sidebarOpen}
            >
              {sidebarOpen ? "Hide experiments" : "Browse experiments"}
            </button>
            <div className="segmented" aria-label="Graph view">
              <button
                className={state.view === "timeline" ? "active" : ""}
                onClick={() => state.setView("timeline")}
              >
                Timeline
              </button>
              <button
                className={state.view === "canvas" ? "active" : ""}
                onClick={() => state.setView("canvas")}
              >
                Canvas
              </button>
            </div>
            <div className="toolbar-actions">
              <label className="budget-picker">
                Training budget
                <select
                  aria-label="Training budget"
                  value={budget}
                  onChange={(event) => setBudget(Number(event.target.value) as Budget)}
                >
                  {budgets.map((value) => (
                    <option key={value} value={value}>{budgetLabel(value)}</option>
                  ))}
                </select>
              </label>
              <span className="metric-label">
                Primary metrics <b>BPB ↓ · CORE ↑</b>
              </span>
              <button
                className={`path-button ${state.bestPath ? "active" : ""}`}
                title={graph.best.reason}
                disabled={!winner}
                onClick={() => state.setBestPath(!state.bestPath)}
              >
                {state.bestPath ? "Showing best path" : "Show best path"}
              </button>
            </div>
          </div>
          <div className="graph-and-drawer">
            <Graph
              graph={budgetGraph}
              reportError={reportError}
            />
            <NodeDrawer graph={budgetGraph} />
          </div>
        </section>
        <footer className="workspace-footer">
          <span>
            Ancestry is source lineage. Each full run starts from fresh
            initialization.
          </span>
          <span>
            runs.jsonl · {graph.nodes.length} nodes · {graph.edges.length} edges
          </span>
          <a href="#archive-overview">About this archive</a>
        </footer>
      </main>
    </div>
  );
}
