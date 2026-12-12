// The reactive entry point: a table in, the charts out. The networks are
// pure functions, so the result is simply recomputed when the table changes.
import { useDeferredValue, useEffect, useMemo, useState } from "react";
import { INPUTS, PLACEMENTS } from "./net/chartNet";
import { Trace, traced } from "./net/layers";
import { NoChart, Recommendation, Spec, Table, alternatives, cleanText, fullSpec, placementLabel, recommend } from "./pipeline";

export interface ChartOption {
  name: string; // "recommended", or the name of the alternative
  label: string;
  score: number | null; // the network's score of an alternative
  spec: Spec;
}

export type Result =
  | { status: "empty" }
  | { status: "none"; message: string }
  | { status: "ok"; recommendation: Recommendation; charts: ChartOption[]; ms: number; trace: Trace };

// What the input network did when it cleaned a table, kept beside the table for the network view.
const INPUT_TRACE = new WeakMap<Table, Trace>();

/** Runs the networks on a clean table: the recommended chart first, then
 *  every workable alternative, best first. */
export function recommendCharts(table: Table | null): Result {
  if (!table || !table.grid.length || !table.grid[0].length) return { status: "empty" };
  const start = performance.now();
  try {
    const [r, seen] = traced(() => recommend(table.grid, table.info));
    const input = INPUT_TRACE.get(table);
    const trace: Trace = { layers: { ...input?.layers, ...seen.layers }, values: { ...input?.values, ...seen.values } };
    const charts: ChartOption[] = [
      { name: "recommended", label: FORM_NAMES[r.form] ?? MARK_NAMES[r.mark] ?? r.mark, score: null, spec: fullSpec(r) },
      ...alternatives(r).map((a) => lazy({
        name: a.name,
        // another placement of the columns says what it moves: "product on the axis"
        label: PLACEMENTS.includes(a.name) ? placementLabel(r, a.name) : a.name === "grid" ? "bubble grid" : a.name === "stacked" ? "stacked bars" : a.name === "grouped" ? "bars side by side" : a.name === "areas" ? "map" : a.name === "strip" ? "every row" : a.name === "parallel" ? "parallel lines" : a.name === "plain" ? (MARK_NAMES[r.mark] ?? r.mark) : a.name,
        // a placement is ranked by its head, and shown with the probability the type network gave it
        score: PLACEMENTS.includes(a.name) ? r.inputs[INPUTS.indexOf(`${a.name}_tie`)] : a.score,
        make: () => ({ ...SCHEMA, ...a.spec }),
      })),
    ];
    return { status: "ok", recommendation: r, charts, ms: performance.now() - start, trace };
  } catch (e) {
    if (e instanceof NoChart) return { status: "none", message: e.message };
    throw e;
  }
}

/** A chart whose spec is written when it is first shown, and then kept. */
function lazy(option: Omit<ChartOption, "spec"> & { make: () => Spec }): ChartOption {
  const { make, ...rest } = option;
  let spec: Spec | undefined;
  return {
    ...rest,
    get spec() {
      return (spec ??= make());
    },
  };
}

const SCHEMA = { $schema: "https://vega.github.io/schema/vega-lite/v5.json" };
const FORM_NAMES: Record<string, string> = { range: "ranges", density: "density", map: "map", areas: "map", table: "table" };
const MARK_NAMES: Record<string, string> = { bar: "bars", line: "line", text: "number", point: "scatter", rect: "heatmap" };

/** The charts for a table, recomputed as the table changes. The table
 *  comes from the input network: cleanText for a paste, cleanRecords for
 *  the result of a query. */
export function useRecommendation(table: Table | null): Result {
  const deferred = useDeferredValue(table);
  return useMemo(() => recommendCharts(deferred), [deferred]);
}

/** The table in a text field: the input network decides how the text is
 *  spelled and cleans it. */
export function useTextTable(text: string): Table {
  const settled = useSettled(text, TYPING_PAUSE);
  return useMemo(() => {
    const [table, trace] = traced(() => cleanText(settled));
    INPUT_TRACE.set(table, trace);
    return table;
  }, [settled]);
}

const TYPING_PAUSE = 250; // ms without a keystroke before the networks read the text again

/** A value that follows another once it has stopped changing. The networks
 *  run on the page's own thread, so reading the table on every keystroke
 *  would make typing lag; they read it when the typing pauses. */
function useSettled<T>(value: T, ms: number): T {
  const [settled, setSettled] = useState(value);
  useEffect(() => {
    const timer = window.setTimeout(() => setSettled(value), ms);
    return () => window.clearTimeout(timer);
  }, [value, ms]);
  return settled;
}
