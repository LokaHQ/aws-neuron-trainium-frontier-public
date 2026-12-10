import { create } from "zustand";

function initialTheme(): "dark" | "light" {
  const defaultTheme = new URLSearchParams(window.location.search).get("theme") === "light"
    ? "light"
    : "dark";
  try {
    const savedTheme = localStorage.getItem("autoresearch-theme");
    return savedTheme === "dark" || savedTheme === "light" ? savedTheme : defaultTheme;
  } catch {
    // The default still applies when an embedded workspace cannot access storage.
    return defaultTheme;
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
  theme: initialTheme(),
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
