import { create } from "zustand";

function savedTheme(): "dark" | "light" {
  try {
    return localStorage.getItem("autoresearch-theme") === "light"
      ? "light"
      : "dark";
  } catch {
    // Storage can be disabled; theme switching still works for this session.
    return "dark";
  }
}

type UIState = {
  selected: string | null;
  edge: string | null;
  view: "canvas" | "timeline";
  bestPath: boolean;
  filter: string;
  query: string;
  theme: "dark" | "light";
  toggleTheme: () => void;
  select: (id: string | null) => void;
  selectEdge: (id: string | null) => void;
  setView: (view: "canvas" | "timeline") => void;
  setBestPath: (value: boolean) => void;
  setFilter: (value: string) => void;
  setQuery: (value: string) => void;
};
export const useUI = create<UIState>((set) => ({
  selected: null,
  edge: null,
  view: "timeline",
  bestPath: false,
  filter: "all",
  query: "",
  theme: savedTheme(),
  toggleTheme: () =>
    set((state) => {
      const theme = state.theme === "dark" ? "light" : "dark";
      try {
        localStorage.setItem("autoresearch-theme", theme);
      } catch {
        // Keep the selected theme even if the browser cannot persist it.
      }
      return { theme };
    }),
  select: (selected) => set({ selected, edge: null }),
  selectEdge: (edge) => set({ edge, selected: null }),
  setView: (view) => set({ view }),
  setBestPath: (bestPath) => set({ bestPath }),
  setFilter: (filter) => set({ filter }),
  setQuery: (query) => set({ query }),
}));
