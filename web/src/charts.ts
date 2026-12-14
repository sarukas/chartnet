// A table in, the charts out: the recommended chart and every workable
// alternative. The networks are pure functions, so this runs the same on
// the page's own thread and in a worker beside it.
import { INPUTS, PLACEMENTS } from "./net/chartNet";
import { Trace, traced } from "./net/layers";
import { NoChart, Recommendation, Spec, Table, alternatives, cleanText, pairColumns, fullSpec, placementLabel, recommend } from "./pipeline";

export interface ChartOption {
  name: string; // "recommended", or the name of the alternative
  label: string;
  score: number | null; // the network's score of an alternative
  spec: Spec | null; // null while the worker is still writing it
}

export type Result =
  | { status: "empty" }
  | { status: "none"; message: string }
  | { status: "ok"; recommendation: Recommendation; charts: ChartOption[]; ms: number; trace: Trace };

// What the input network did when it cleaned a table, kept beside the table for the network view.
const INPUT_TRACE = new WeakMap<Table, Trace>();

/** The table in a text: the input network decides how the text is spelled and cleans it. */
export function readText(text: string): Table {
  const [table, trace] = traced(() => cleanText(text));
  INPUT_TRACE.set(table, trace);
  return table;
}

/** Runs the networks on a clean table: the recommended chart first, then
 *  every workable alternative, best first. The spec of an alternative is
 *  written when it is first shown, and then kept. */
export function recommendCharts(table: Table | null): Result {
  const [result, write] = chartsLater(table);
  if (result.status !== "ok") return result;
  const charts = result.charts.map((option, i) => {
    if (option.spec) return option;
    let spec: Spec | undefined;
    return {
      ...option,
      get spec() {
        return (spec ??= write(i));
      },
    };
  });
  return { ...result, charts };
}

/** The same, with the alternatives not written yet: their specs are null, and the second value
 *  writes the spec of one of them. The worker sends the answer first and each spec after it. */
export function chartsLater(table: Table | null): [Result, (index: number) => Spec] {
  const none = (): Spec => ({});
  if (!table || !table.grid.length || !table.grid[0].length) return [{ status: "empty" }, none];
  const start = performance.now();
  try {
    const [r, seen] = traced(() => recommend(table.grid, table.info));
    const input = INPUT_TRACE.get(table);
    const trace: Trace = { layers: { ...input?.layers, ...seen.layers }, values: { ...input?.values, ...seen.values } };
    const others = alternatives(r);
    const charts: ChartOption[] = [
      { name: "recommended", label: FORM_NAMES[r.form] ?? MARK_NAMES[r.mark] ?? r.mark, score: null, spec: fullSpec(r) },
      ...others.map((a) => ({
        name: a.name,
        // another placement of the columns says what it moves: "product on the axis"
        label: PLACEMENTS.includes(a.name) ? placementLabel(r, a.name) : a.name.startsWith("against:") ? `against ${r.titles[pairColumns(r)[Number(a.name.slice(8))]]}` : (ALTERNATIVE_NAMES[a.name] ?? (a.name === "plain" ? (MARK_NAMES[r.mark] ?? r.mark) : a.name)),
        // a placement is ranked by its head, and shown with the probability the type network gave it
        score: PLACEMENTS.includes(a.name) ? r.inputs[INPUTS.indexOf(`${a.name}_tie`)] : a.score,
        spec: null,
      })),
    ];
    return [{ status: "ok", recommendation: r, charts, ms: performance.now() - start, trace }, (index) => ({ ...SCHEMA, ...others[index - 1].spec })];
  } catch (e) {
    if (e instanceof NoChart) return [{ status: "none", message: e.message }, none];
    throw e;
  }
}

const SCHEMA = { $schema: "https://vega.github.io/schema/vega-lite/v5.json" };
const FORM_NAMES: Record<string, string> = { range: "ranges", density: "density", map: "map", areas: "map", table: "table", heatmap: "heatmap", pairs: "every pair" };
const MARK_NAMES: Record<string, string> = { bar: "bars", line: "line", text: "number", point: "scatter", rect: "heatmap" };
const ALTERNATIVE_NAMES: Record<string, string> = {
  grid: "bubble grid",
  stacked: "stacked bars",
  grouped: "bars side by side",
  moment: "one line over days and hours",
  areas: "map",
  strip: "every row",
  parallel: "parallel lines",
  errorbars: "mean and spread",
  smooth: "density curve",
  path: "connected scatter",
  share: "shares of each bar",
  pairs: "every pair",
};
