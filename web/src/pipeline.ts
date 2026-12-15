// Table -> type network -> chart network -> Vega-Lite spec. A port of
// python/pipeline.py. The two networks make every decision; the code here
// is plumbing: once the networks have decided, it writes their tokens
// into a spec with the data of the columns that the attention points at.
import * as chartNet from "./net/chartNet";
import type { InputInfo } from "./net/inputNet";
import { argmax, forget, isWatching, show } from "./net/layers";
import * as typeNet from "./net/typeNet";
import type { Grid } from "./net/typeNet";
import OUTLINES_JSON from "./net/outlines.json";
import WEIGHTS_JSON from "./net/weights.json";
const WEIGHTS = WEIGHTS_JSON as unknown as { limits: Record<string, number> };
/** The outlines of the countries and of the US states, the box around each, and the id that each name stands for. */
interface Atlas {
  outlines: Spec;
  feature: string;
  boxes: Record<string, number[]>;
  names: Record<string, string | number>;
}
const OUTLINES = OUTLINES_JSON as unknown as Record<"world" | "us", Atlas>;

export type { Grid, InputInfo };
export { cleanRecords, cleanText } from "./net/inputNet";
export type { Table } from "./net/inputNet";
export type Spec = Record<string, any>;

/** Raised where the networks leave nothing to draw. */
export class NoChart extends Error {}

const MONTHS = ["jan", "feb", "mar", "apr", "may", "jun", "jul", "aug", "sep", "oct", "nov", "dec"];
const SCHEMA = { $schema: "https://vega.github.io/schema/vega-lite/v5.json" };

// ---- formatting values for Vega (after the networks have decided) --------
export const parseNumber = typeNet.numberValue; // the network's own reader: one reading of every number

/** Rewrites a date as ISO local time, which is what Vega reads. The network
 *  has already decided that the column holds dates; this only changes the
 *  spelling. Returns null for a spelling it does not know. */
export function toIso(text: string, dayFirst: boolean | null = null): string | null {
  const seconds = typeNet.epochSeconds(text);
  if (seconds !== null) return new Date(seconds * 1000).toISOString().slice(0, 19); // a timestamp: the same moment, spelled in UTC
  let s = text;
  let time = "00:00:00";
  const m = /^(.+?)[T ](\d{1,2}):(\d{2})(?::(\d{2})(?:\.\d+)?)?(?:Z|[+-]\d{2}:?\d{2})?$/.exec(s);
  if (m) {
    s = m[1];
    time = `${String(parseInt(m[2], 10)).padStart(2, "0")}:${m[3]}:${m[4] ?? "00"}`;
  }
  const parts = s
    .split(/[-/. ,]+/)
    .filter(Boolean)
    .map((p) => p.toLowerCase());
  const year = (p: string) => (/^\d{4}$/.test(p) ? parseInt(p, 10) : 0);
  const num = (p: string, hi: number) => (/^\d{1,2}$/.test(p) && +p >= 1 && +p <= hi ? +p : 0);
  const month = (p: string) => (MONTHS.includes(p.slice(0, 3)) && /^\p{L}+$/u.test(p) ? MONTHS.indexOf(p.slice(0, 3)) + 1 : 0);
  const quarter = (p: string) => (/^q[1-4]$/.test(p) ? (+p[1] - 1) * 3 + 1 : 0);
  let y = 0;
  let mo = 0;
  let d = 0;
  if (parts.length === 1) {
    [y, mo, d] = [year(parts[0]), 1, 1];
  } else if (parts.length === 2) {
    const [a, b] = parts;
    d = 1;
    if (year(a)) [y, mo] = [year(a), num(b, 12) || quarter(b) || month(b)];
    else [y, mo] = [year(b), quarter(a) || month(a)];
  } else if (parts.length === 3) {
    const [a, b, c] = parts;
    if (year(a)) {
      [y, mo, d] = [year(a), num(b, 12), num(c, 31)];
    } else {
      y = year(c) || (/^\d{2}$/.test(c) ? 2000 + +c : 0);
      if (month(b)) [mo, d] = [month(b), num(a, 31)];
      else if (month(a)) [mo, d] = [month(a), num(b, 31)];
      else if (!dayFirst && num(a, 12)) [mo, d] = [num(a, 12), num(b, 31)]; // read as month first
      else [mo, d] = [num(b, 12), num(a, 31)]; // day first; also where the first part is no month
    }
  }
  const pad = (v: number, n: number) => String(v).padStart(n, "0");
  return y && mo && d ? `${pad(y, 4)}-${pad(mo, 2)}-${pad(d, 2)}T${time}` : null;
}

// ---- the pipeline ----------------------------------------------------------
export interface Recommendation {
  grid: Grid; // the records, as rows, without the header
  names: string[];
  titles: string[]; // the names, with the unit of the column
  units: string[];
  columns: string[][];
  roles: string[];
  pRoles: number[][];
  orientation: string;
  pOrientation: number[];
  header: string;
  pHeader: number[];
  di: number | null; // the dimension column
  si: number | null; // the colour column
  f1: number | null; // the facet columns
  f2: number | null;
  measures: number[];
  groups: number[][]; // the measures by axis
  together: number[]; // the largest group: the one that a single chart colours
  totals: number[]; // measures that are the sum of others
  scatterMeasures: number[];
  dayFirst: boolean[];
  inputs: number[];
  probs: number[];
  tokens: Record<string, string>;
  mark: string;
  channel: string;
  type: string;
  aggregate: string;
  bin: string;
  form: string; // plain, or a drawing of its own: range, density, map
  zero: string; // the measure axis starts at zero, or is free
  binMax: number; // how many bins a histogram may have
  timeUnit: string; // none, or month: dates counted by the month
  points: string; // yes: a mark on every point of a line
  place: [number, number] | null; // the columns of latitude and longitude
  width: number; // the columns of the table, without one that was added to count
  color: string;
  facet1: string;
  facet2: string;
  sort: string;
  size: string;
  colorScale: string;
  measureScale: string;
  measureFacet: string;
  stack: string;
  altScores: Record<string, number>;
  source: Grid; // the table as it came, for another placement of its columns
  candidates: Record<string, number | null>; // the column each other placement would move
  spread: boolean; // one measure drawn as its spread in each group
  rough: number;
  input: InputInfo | null;
}

/** Runs both networks on a clean rectangle of text. `info` is what the
 *  input network decided, if it cleaned the table: the units it took off
 *  the numbers go into the names of their columns. */
/** A wide cross table as a long one: the name of the row, the title of the column, the value.
 *  Returns the new rectangle and what the input network would have said of it. */
function lengthen(grid: Grid, rd: typeNet.Reading, info: InputInfo | null, k: number): [Grid, InputInfo] {
  const n = grid[0].length;
  const di = argmax(rd.dim);
  const across = [...Array(n).keys()].filter((c) => rd.measureW[c] > 0.5);
  const name = grid[0][di];
  const long = [[name || "row", name || "column", "value"]];
  for (const row of grid.slice(1)) for (const c of across) long.push([row[di], grid[0][c], row[c]]);
  const units = (k === 1 ? info?.rowUnits : info?.columnUnits) ?? [];
  const shared = new Set(across.map((c) => units[c] ?? ""));
  return [
    long,
    { ...(info ?? ({} as InputInfo)), columnUnits: ["", "", shared.size === 1 ? [...shared][0] : ""], rowUnits: [], lengthened: [grid.length - 1, across.length] },
  ];
}

export function recommend(input: Grid, info: InputInfo | null = null, placement: typeNet.Placement = null): Recommendation {
  if (!input.length || !input[0].length) throw new NoChart("the input has no cells");
  // One forward pass. The type network reads the table both as it lies and
  // turned; the chart network runs on each reading, and the two answers
  // are mixed by the orientation probabilities.
  const { pOrientation, readings } = typeNet.forward(input, placement);
  let probs: number[] = [];
  let weight = 0;
  readings.forEach((reading, k) => {
    if (!reading) return;
    const p = chartNet.forward(reading.inputs);
    probs = p.map((v, i) => (probs[i] ?? 0) + pOrientation[k] * v);
    weight += pOrientation[k];
  });
  probs = probs.map((v) => v / weight);
  if (isWatching()) {
    // For the network view: the chart network once more, on the reading that weighs most, and the mixed answer.
    const main = readings.reduce((best, reading, k) => (reading && (best < 0 || pOrientation[k] > pOrientation[best]) ? k : best), -1);
    forget("chart");
    chartNet.forward(readings[main]!.inputs);
    show("chart.probabilities", probs);
  }
  const tokens = chartNet.decode(probs);
  // The score of each alternative is the probability of yes in its head.
  const altScores = Object.fromEntries(
    chartNet.ALTERNATIVES.map((a) => [a, chartNet.probability(probs, `alt.${a}`, "yes")]),
  );

  // From here on, plumbing: make the table the networks decided on, so
  // that the spec writer has concrete rows and columns to take data from.
  const k = argmax(pOrientation);
  const rd = readings[k]!;
  let grid = k === 1 ? input[0].map((_, c) => input.map((row) => row[c])) : input;
  if (rd.across > 0.5 && placement === null) {
    // A cross table written wide. The type network has seen that the titles of the measures are the
    // names of the rows; the table is written out as a row for each pair and read again.
    const [long, said] = lengthen(grid, rd, info, k);
    return recommend(long, said);
  }
  const hasHeader = rd.pHeader[0] > 0.5;
  const names = grid[0].map((t, i) => (hasHeader && t ? t : `column ${i + 1}`));
  // A unit that the input network took off the numbers goes into the title of its column.
  const lineUnits = (k === 1 ? info?.rowUnits : info?.columnUnits) ?? [];
  const units = names.map((_, i) => lineUnits[i] ?? "");
  const titles = names.map((name, i) =>
    units[i] && !name.toLowerCase().includes(units[i].toLowerCase()) ? `${name} (${units[i]})` : name,
  );
  if (hasHeader) grid = grid.slice(1);
  grid = oneSpelling(grid);
  const n = names.length;
  const pointed = (attention: number[]) => (argmax(attention) < n ? argmax(attention) : null);
  let groups = rd.groups.map((g) => [...Array(n).keys()].filter((c) => g[c] > 0.5));
  let measures = [...Array(n).keys()].filter((c) => rd.measureW[c] > 0.5);
  let shownUnits = units.slice(0, n);
  let shownNames = names;
  let shownTitles = titles;
  if (!measures.length) {
    // No measure: the chart network has decided to count the rows. The
    // spec writer gets a column to count, one cell per row.
    grid = grid.map((row) => [...row, "1"]);
    shownNames = [...names, COUNTED];
    shownTitles = [...titles, COUNTED];
    shownUnits = [...shownUnits, ""];
    measures = [n];
    groups = [[n]];
  }
  return {
    width: n,
    grid,
    names: shownNames,
    titles: shownTitles,
    units: shownUnits,
    columns: shownNames.map((_, c) => grid.map((row) => row[c])),
    // The role of a column as it is used: a number that is drawn as a measure
    // is a measure, and a code that was set aside is a dimension.
    roles: rd.pRoles.map((p, c) => {
      const role = typeNet.ROLES[argmax(p)];
      if (role === "dimension" && rd.measured[c] > 0.5) return "measure";
      if (role === "measure" && rd.aside[c] > 0.5) return "dimension";
      return role;
    }),
    pRoles: rd.pRoles,
    orientation: typeNet.ORIENTATION[k],
    pOrientation,
    header: hasHeader ? "header" : "no header",
    pHeader: rd.pHeader,
    di: pointed(rd.dim),
    si: pointed(rd.colour),
    f1: pointed(rd.facet1),
    f2: pointed(rd.facet2),
    measures,
    groups,
    together: groups.reduce((a, g) => (g.length > a.length ? g : a), [] as number[]),
    totals: [...Array(n).keys()].filter((c) => rd.total[c] > 0.5),
    scatterMeasures: rd.measureSlots.map(pointed).filter((i): i is number => i !== null),
    dayFirst: rd.dateOrder.map((p) => p[1] > 0.5),
    inputs: rd.inputs,
    probs,
    tokens,
    mark: tokens["mark"],
    channel: tokens["dimension.channel"],
    type: tokens["dimension.type"],
    aggregate: tokens["measure.aggregate"],
    color: tokens["color"],
    facet1: tokens["facet1"],
    facet2: tokens["facet2"],
    sort: tokens["sort"],
    size: tokens["size"],
    colorScale: tokens["color.scale"],
    measureScale: tokens["measure.scale"],
    measureFacet: tokens["measure.facet"],
    stack: tokens["stack"],
    bin: tokens["bin"],
    form: tokens["form"],
    zero: tokens["measure.zero"],
    binMax: +tokens["bin.max"],
    timeUnit: tokens["time.unit"],
    points: tokens["line.points"],
    place: rd.place,
    altScores,
    source: input,
    candidates: rd.candidates,
    spread: rd.spread,
    rough: rd.rough,
    input: info,
  };
}

const ROW_SORT = { op: "mean", order: "descending" }; // panels down the page: largest first

// Names as colours: a set of hues, or for names with an order, Vega's ramp of one hue.
/** The networks compare cells without regard to case or to runs of spaces:
 * North, north and NORTH are one value. Each is written here as the column
 * first spelled it, so that the chart has one mark for it. */
function oneSpelling(grid: string[][]): string[][] {
  const first: Map<string, string>[] = (grid[0] ?? []).map(() => new Map());
  const key = (s: string) => s.replace(/[A-Z]/g, (ch) => ch.toLowerCase());
  return grid.map((row) =>
    row.map((raw, c) => {
      const cell = raw.split(/\s+/).filter((part) => part).join(" ");
      const k = key(cell);
      if (!first[c].has(k)) first[c].set(k, cell);
      return first[c].get(k)!;
    }),
  );
}

const COLOUR_TYPE: Record<string, string> = { categorical: "nominal", ordinal: "ordinal", "two hues": "ordinal" };

/** The values of the colour field in the order of the table. Written into
 *  every spec, so that a value keeps its colour from chart to chart. */
function colourDomain(r: Recommendation): string[] | null {
  if (r.color === "measures" || r.si === null) return null;
  const si = r.si;
  return [...new Set(r.grid.map((row) => row[si]).filter(Boolean))];
}

/** The part of the spec that the chart network decides, and nothing else.
 *  It names no columns. With color = measures, the measure columns are
 *  folded into the pair (key, value); their names go into the empty fold
 *  list when the full spec is written. */
export function fragment(r: Recommendation): Spec {
  const m: Spec = r.aggregate !== "none" ? { aggregate: r.aggregate } : {};
  if (r.mark === "text") return { mark: "text", encoding: { text: { type: "quantitative", ...m } } };
  if (r.channel === "detail") {
    // names label the points; two measures are the axes
    const enc: Spec = {
      x: { type: "quantitative", ...m },
      y: { type: "quantitative", ...m },
      detail: { type: "nominal" },
    };
    if (r.size === "measure") enc.size = { type: "quantitative", ...m };
    if (r.color === "series") enc.color = { type: COLOUR_TYPE[r.colorScale] };
    return { mark: "point", encoding: enc };
  }
  const dim: Spec = { type: r.type };
  if (r.mark === "bar") dim.sort = { none: null, ascending: "ascending", "-measure": "-x" }[r.sort];
  const enc: Spec = { [r.channel]: dim };
  const spec: Spec = { mark: r.mark };
  if (r.color === "series") {
    enc.color = { type: COLOUR_TYPE[r.colorScale] };
  } else if (r.color === "measures") {
    spec.transform = [{ fold: [] }];
    m.field = "value";
    enc.color = { field: "key", type: COLOUR_TYPE[r.colorScale] };
  }
  if (Object.keys(m).length) enc[r.channel === "y" ? "x" : "y"] = m;
  if (r.size === "measure") enc.size = { type: "quantitative", ...("aggregate" in m ? { aggregate: m.aggregate } : {}) };
  if (r.facet1 === "row" || r.facet1 === "nested row") enc.row = { type: "nominal", sort: { ...ROW_SORT } };
  else if (r.facet1 === "column") enc.column = { type: "nominal" };
  if (r.facet2 === "column") {
    enc.column = { type: "nominal" };
    // With panels both down and across, Vega-Lite orders the labels of sorted rows
    // differently from the rows themselves. The rows keep their plain order there.
    if (enc.row) delete enc.row.sort;
  }
  spec.encoding = enc;
  if (r.facet1 === "nested row") spec.resolve = { scale: { [r.channel]: "independent" } }; // each parent shows only its own children
  return spec;
}

/** Which column feeds which extra field of the data: field -> [channel, column]. */
function extraFields(r: Recommendation, label: number | null = null, points = false): [string, string, number][] {
  const extra: [string, string, number][] = [];
  if (label !== null) extra.push(["label", "detail", label]);
  if (r.color === "series") extra.push(["series", "color", r.si!]);
  const facets: [string, number | null, string][] = [
    [r.facet1, r.f1, "facet1"],
    [r.facet2, r.f2, "facet2"],
  ];
  for (const [token, index, field] of facets)
    // a parent level groups points as it groups bars: points of one parent share a colour
    if (points && token === "nested row" && r.color !== "series") extra.push(["series", "color", index!]);
    else if (token !== "none") extra.push([field, token.includes("row") ? "row" : "column", index!]);
  return extra;
}

/** In a stack of measure columns, a column that is the total of the others
 *  would count everything twice: it is left out of the stack. */
function withoutTotals(r: Recommendation, spec: Spec): void {
  const enc = spec.encoding;
  if (r.color !== "measures" || !("color" in enc)) return;
  const shown = r.measureFacet !== "none" ? r.measures : r.together;
  const domain: string[] = enc.color.scale.domain;
  const totals = domain.filter((_, k) => r.totals.includes(shown[k]));
  if (totals.length && totals.length < domain.length) {
    (spec.transform ??= []).push({ filter: { not: { field: "key", oneOf: totals } } });
    enc.color.legend = { values: domain.filter((key) => !totals.includes(key)) };
  }
}

/** Bars of several colours stand next to each other, unless the numbers
 *  show that they add up: then they are stacked. */
function sideBySide(r: Recommendation, spec: Spec): void {
  const enc = spec.encoding;
  if (r.stack === "stacked") withoutTotals(r, spec);
  else if ("color" in enc) {
    const along = enc.y?.field === "dim" ? "y" : "x";
    enc[along + "Offset"] = { field: enc.color.field, sort: enc.color.scale.domain };
  }
}

/** The measure columns that the chart shows. */
export function drawn(r: Recommendation): number[] {
  if (r.measureFacet !== "none") return r.measures;
  return r.color === "measures" ? r.together : r.measures.slice(0, 1);
}

/** True if a value stands between two gaps of its line, where a line has nothing to draw. */
function lonePoints(values: Spec[], fields: string[]): boolean {
  const lines = new Map<string, boolean[]>();
  for (const v of values) {
    const key = JSON.stringify(fields.map((f) => v[f] ?? null));
    if (!lines.has(key)) lines.set(key, []);
    lines.get(key)!.push(v.value !== null);
  }
  return [...lines.values()].some((a) => a.some((here, i) => here && !a[i - 1] && !a[i + 1]) && !a.every(Boolean));
}

/** The fragment, plus data, field names and sizes, as a spec that renders.
 *  Data fields get safe names (dim, value, series, facet1, facet2, or a
 *  cleaned header) with the column names as titles, so that a header such
 *  as "a.b" or "rate[%]" cannot be read as a path. */
/** The name of the measure where the rows are counted. */
const COUNTED = "number of rows";

/** The aggregate as the first words of a title: "mean of ". A count says it in its name. */
const saidOf = (r: Recommendation) => (r.aggregate === "mean" || r.aggregate === "median" ? `${r.aggregate} of ` : "");

/** The spec that renders, with a hover: every mark says its values. */
export function fullSpec(r: Recommendation): Spec {
  const spec = writtenSpec(r);
  // Labels on an axis of names or of dates as steps are left out where they would run into each other.
  spec.config = {
    ...spec.config,
    mark: { tooltip: true },
    axisDiscrete: { labelOverlap: "greedy" },
    axisQuantitative: { labelExpr: COMPACT },
  };
  paint(spec, r.colorScale === "two hues");
  dress(spec);
  return spec;
}

function writtenSpec(r: Recommendation): Spec {
  if (!r.measures.length) throw new NoChart("the network found no measure column, so there is nothing to draw");
  const names = r.titles;
  const first = r.measures[0];
  const sm = r.scatterMeasures;
  if (r.form === "table") return { ...SCHEMA, ...tableSpec(r) };
  if (r.form === "map") return { ...SCHEMA, ...mapSpec(r) };
  if (r.form === "areas") return { ...SCHEMA, ...areasSpec(r) };
  if (r.form === "range") return { ...SCHEMA, ...rangeSpec(r) };
  if (r.form === "density") return { ...SCHEMA, ...densitySpec(r) };
  if (r.form === "heatmap") return { ...SCHEMA, ...alternativeSpec(r, "heatmap") }; // days against the hours of the day: the grid of the lines
  if (r.mark === "rect") {
    // a cross table: the heatmap of its bars, both axes in the order of the table
    const spec = alternativeSpec(r, "heatmap");
    const enc = spec.encoding;
    enc.y.sort = null;
    if (new Set(r.columns[r.si!]).size > WEIGHTS.limits.MATRIX_LABELS) {
      // too many columns to write a value into each cell
      spec.width = { step: 18 };
      spec.height = { step: 18 };
      return { ...SCHEMA, ...spec };
    }
    // Each cell says its value; the colours are kept light enough to read it.
    const { color: colour, ...rest } = enc;
    spec.encoding = rest;
    if (!colour.scale?.range) colour.scale = { ...colour.scale, range: ["#f7fbff", "#6baed6"] };
    delete spec.mark;
    spec.layer = [
      { mark: "rect", encoding: { color: colour } },
      { transform: [{ calculate: CELL_TEXT, as: "said" }], mark: { type: "text", fontSize: 10 }, encoding: { text: { field: "said", type: "nominal" } } },
    ];
    spec.width = { step: 48 };
    spec.height = { step: 26 };
    return { ...SCHEMA, ...spec };
  }
  if (r.form === "pairs") return { ...SCHEMA, ...pairsSpec(r) };
  if (r.mark === "point" && r.channel === "detail")
    return { ...SCHEMA, ...scatterSpec(r, sm[0], sm[1], r.size === "measure" ? sm[2] ?? null : null, r.di) };
  if (r.mark === "point" && r.size === "measure") return { ...SCHEMA, ...scatterSpec(r, r.di!, sm[0], sm[1] ?? null) };
  const spec = fragment(r);

  if (r.mark === "text") {
    const values = r.columns[first]
      .map(parseNumber)
      .filter((v) => v !== null)
      .map((value) => ({ value }));
    Object.assign(spec.encoding.text, { field: "value", format: ",.4~g" });
    return {
      ...SCHEMA,
      data: { values },
      title: names[first],
      config: { text: { fontSize: 44 }, view: { stroke: null } },
      ...spec,
    };
  }
  if (r.di === null) throw new NoChart("the network found no column to put the measure against");
  const di = r.di;

  const enc = spec.encoding;
  const panels = r.measureFacet !== "none"; // every measure, or every group of them, in a panel of its own
  const wide = r.color === "measures" && !panels;
  const said = saidOf(r);
  const label = new Map<number, string>();
  for (const g of r.groups)
    for (const i of g) label.set(i, said + (r.color === "measures" ? g.map((j) => names[j]).join(", ") : names[i]));
  for (const i of r.measures) if (!label.has(i)) label.set(i, said + names[i]); // a measure that no group took is a panel of its own name
  const extra = extraFields(r);

  const safe = new Map<number, string>();
  for (const i of r.together) {
    const name = r.names[i].replace(/[^\p{L}\p{N}_ ]/gu, "_");
    safe.set(i, ![...safe.values()].includes(name) && name !== "dim" ? name : `${name} (${i + 1})`);
  }
  const values: Spec[] = [];
  for (const row of r.grid) {
    let dv: string | number | null = row[di];
    if (r.type === "temporal") dv = toIso(row[di], r.dayFirst[di]);
    else if (r.roles[di] === "measure" || (parseNumber(row[di]) !== null && r.type !== "nominal")) dv = parseNumber(row[di]);
    if (dv === null || dv === "") continue;
    const v: Spec = { dim: dv };
    if (wide) for (const i of r.together) v[safe.get(i)!] = parseNumber(row[i]);
    for (const [field, , index] of extra) v[field] = row[index];
    if (!extra.every(([field]) => v[field])) continue;
    // A cell without a value stays in the data as null: a line breaks there.
    if (panels)
      for (const i of r.measures) values.push({ ...v, value: parseNumber(row[i]), key: names[i], panel: label.get(i) });
    else values.push(wide ? v : { ...v, value: parseNumber(row[first]) });
  }

  Object.assign(enc[r.channel], { field: "dim", title: names[di] });
  if (r.bin === "binned") enc[r.channel].bin = { maxbins: r.binMax }; // a histogram: the numbers in bins, as many as the rows allow
  if (r.timeUnit === "month") enc[r.channel].timeUnit = "yearmonth"; // a row for each event: counted by the month
  const measureChannel = r.channel === "y" ? "x" : "y";
  const m: Spec = (enc[measureChannel] ??= {});
  const shared = new Set(r.together.map((i) => r.units[i])); // measure columns in one unit: it goes on their axis
  const name = !wide ? names[first] : shared.size === 1 && !shared.has("") ? `value (${[...shared][0]})` : "value";
  Object.assign(m, { field: "value", type: "quantitative", title: saidOf(r) + name });
  if (r.zero === "free") m.scale = { zero: false }; // the values lie far from zero: the axis starts where they are
  if (r.mark === "line") {
    // a smooth function of a number is drawn as a curve through its points, a time series as it was measured
    const shape = { ...(r.points === "yes" ? { point: true } : {}), ...(r.type === "quantitative" ? { interpolate: "monotone" } : {}) };
    if (Object.keys(shape).length) spec.mark = { type: "line", ...shape };
  }
  if (wide) {
    spec.transform[0].fold = [...safe.values()];
    Object.assign(enc.color, { title: null, sort: null, scale: { domain: [...safe.values()] } });
  } else if (r.color === "measures") {
    delete spec.transform;
    Object.assign(enc.color, { title: null, sort: null, scale: { domain: r.measures.map((i) => names[i]) } });
  }
  for (const [field, channel, index] of extra) {
    Object.assign(enc[channel], { field, title: names[index] });
    if (channel === "color") Object.assign(enc[channel], { sort: null, scale: { domain: colourDomain(r) } });
    else if ("sort" in enc[channel]) enc[channel].sort.field = "value";
    if (channel === "row" && r.mark === "bar") {
      // One title for the nesting, not the dimension's name on every panel.
      enc[channel].title = `${names[index]} / ${names[di]}`;
      enc[r.channel].title = null;
    }
  }
  if (r.mark === "bar") sideBySide(r, spec);
  // An axis title that every panel would repeat is shown once, as a title
  // of the whole chart: the measure of lines in rows at the top left, the
  // measure of bars in columns under the panels.
  const once = { fontSize: 11, fontWeight: "bold", offset: 6 };
  if (panels) {
    // Each panel has its own measure axis, and says above it what it shows.
    enc[r.measureFacet] = {
      field: "panel",
      type: "nominal",
      title: null,
      sort: [...new Set(r.measures.map((i) => label.get(i)))],
      header: { labelOrient: "top", labelAnchor: "start", labelAngle: 0, labelFontWeight: "bold", labelPadding: 3 },
    };
    enc[measureChannel].title = null;
    ((spec.resolve ??= {}).scale ??= {})[measureChannel] = "independent";
  } else if (measureChannel === "y" && "row" in enc) {
    spec.title = { text: enc.y.title, anchor: "start", ...once };
    enc.y.title = null;
  } else if (measureChannel === "x" && "column" in enc) {
    spec.title = { text: enc.x.title, orient: "bottom", anchor: "middle", ...once };
    enc.x.title = null;
  }
  // Panel sizes: short panels, so that many fit on a screen.
  if ("row" in enc || "column" in enc) {
    spec.width = "column" in enc ? 180 : 360;
    spec.height = r.channel === "x" ? 90 : { step: 14 };
  }
  if (r.mark === "line" && r.points !== "yes" && !wide && lonePoints(values, ["key", ...extra.map(([field]) => field)]))
    spec.config = { line: { point: true } }; // a value between two gaps still shows
  return { ...SCHEMA, data: { values }, ...spec };
}

/** Points on two numeric columns, a third as size, a label column as detail. */
export function scatterSpec(
  r: Recommendation,
  xi: number,
  yi: number,
  zi: number | null = null,
  label: number | null = null,
): Spec {
  if (xi === undefined || yi === undefined || xi === null) throw new NoChart("a scatter needs two columns of numbers");
  const names = r.titles;
  const cols: [string, number][] = [
    ["x", xi],
    ["y", yi],
  ];
  if (zi !== null) cols.push(["size", zi]);
  const extra = extraFields(r, label, true);
  const values: Spec[] = [];
  const kept: string[][] = [];
  for (const row of r.grid) {
    const v: Spec = {};
    for (const [field, i] of cols) v[field] = parseNumber(row[i]);
    for (const [field, , i] of extra) v[field] = row[i];
    if (Object.values(v).every((x) => x !== null && x !== "")) {
      values.push(v);
      kept.push(row);
    }
  }
  const agg: Spec = r.aggregate !== "none" ? { aggregate: r.aggregate } : {};
  const enc: Spec = {};
  for (const [field, i] of cols) enc[field] = { field, type: "quantitative", title: names[i], ...agg };
  enc.x.scale = { zero: false };
  enc.y.scale = { zero: false };
  for (const [field, channel, i] of extra) {
    enc[channel] = { field, type: "nominal", title: names[i] };
    if (channel === "color")
      Object.assign(enc[channel], {
        type: COLOUR_TYPE[r.colorScale],
        sort: null,
        scale: { domain: [...new Set(r.grid.map((row) => row[i]).filter((x) => x))] },
      });
    if (channel === "row" && !extra.some(([, c]) => c === "column")) enc[channel].sort = { ...ROW_SORT, field: "y" }; // see fragment(): no sorted rows beside columns
  }
  if (label !== null) {
    const said = r.aggregate === "none" ? unshown(r, [...cols.map(([, i]) => i), label, ...extra.map(([, , i]) => i)]) : [];
    values.forEach((v, k) => said.forEach((c) => (v[`c${c}`] = kept[k][c])));
    enc.tooltip = [
      { field: "label", title: names[label] },
      ...cols.map(([f, i]) => ({ field: f, title: names[i], ...agg })),
      ...extra.filter(([, channel]) => channel !== "detail").map(([f, , i]) => ({ field: f, title: names[i] })),
      ...said.map((c) => ({ field: `c${c}`, title: names[c] })),
    ];
  }
  const faceted = "row" in enc || "column" in enc;
  return {
    data: { values },
    mark: { type: "point", filled: true, opacity: 0.7 },
    encoding: enc,
    width: faceted ? 180 : 300,
    height: faceted ? 120 : 220,
  };
}

/** The column that groups the marks by colour where a form has no panels. */
/** The columns of the table that a chart of points has no channel for: names, groups and
 *  texts beside those it draws. A point says them when it is asked; the measures it does not
 *  draw are left to the panels that do. */
function unshown(r: Recommendation, shown: (number | null)[]): number[] {
  const out: number[] = [];
  for (let c = 0; c < r.width; c++) if (!shown.includes(c) && !r.measures.includes(c)) out.push(c);
  return out;
}

/** The columns set against each other: every measure, and before them the axis of a scatter over a number. */
export function pairColumns(r: Recommendation): number[] {
  return [...(r.mark === "point" && r.type === "quantitative" ? [r.di as number] : []), ...r.measures];
}

type Panel = ((x: number, y: number, side: number, xNamed?: boolean, yNamed?: boolean) => Spec) & { shared?: (x: number, y: number) => Spec[] };

/** What the panels of pairs share: the rows, with a field for each column, and a function that
 * writes one panel. The names label the points, and a parent level or the colour column colours them. */
function pairPanels(r: Recommendation): [Spec[], number, Panel] {
  const names = r.titles;
  const cols = pairColumns(r);
  const label = r.di !== null && !cols.includes(r.di) ? r.di : null;
  const parent = parentOf(r);
  const said = unshown(r, [...cols, label, parent]);
  const values: Spec[] = r.grid.map((row) => {
    const v: Spec = {};
    cols.forEach((c, k) => (v[`m${k}`] = parseNumber(row[c])));
    if (label !== null) v.label = row[label];
    if (parent !== null) v.series = row[parent];
    for (const c of said) v[`c${c}`] = row[c];
    return v;
  });
  const agg: Spec = r.aggregate !== "none" ? { aggregate: r.aggregate } : {};
  /** The rows that have a number in both columns: the points of their panel. */
  const shared = (x: number, y: number) => values.filter((v) => v[`m${x}`] !== null && v[`m${y}`] !== null);
  const panel: Panel = (x, y, side, xNamed = true, yNamed = true) => {
    const enc: Spec = {};
    const rows = shared(x, y);
    for (const [axis, k, named] of [["x", x, xNamed], ["y", y, yNamed]] as [string, number, boolean][]) {
      enc[axis] = { field: `m${k}`, type: "quantitative", title: names[cols[k]], scale: { zero: false }, ...agg };
      const seen = new Set(rows.map((v) => v[`m${k}`]));
      if (seen.size === 1) {
        // one value has no range: the axis gets one around it
        const only = [...seen][0] as number;
        const half = Math.abs(only) / 2 || 1;
        enc[axis].scale.domain = [only - half, only + half];
      }
      // the same axis is named once, at the edge of the grid, in the room of its own panel
      enc[axis].axis = named
        ? { titleLimit: side + 8, tickCount: side < 120 ? 3 : 5, labelOverlap: true }
        : { title: null, labels: false, ticks: false, tickCount: side < 120 ? 3 : 5 };
    }
    if (label !== null) enc.detail = { field: "label", type: "nominal", title: names[label] };
    if (parent !== null) enc.color = colourOf(r, parent);
    enc.tooltip = [
      ...(label !== null ? [{ field: "label", title: names[label] }] : []),
      ...[x, y].map((k) => ({ field: `m${k}`, title: names[cols[k]], ...agg })),
      ...(parent !== null ? [{ field: "series", title: names[parent] }] : []),
      ...said.map((c) => ({ field: `c${c}`, title: names[c] })),
    ];
    const points: Spec = { mark: { type: "point", filled: true, opacity: 0.7, size: side >= 120 ? 40 : 16 }, encoding: enc };
    if (rows.length) return { ...points, width: side, height: side };
    // no row has both numbers: the panel says so in a few words, and keeps its axes and their names
    const empty: Spec = { mark: { type: "text", text: "no shared rows", color: "#888", fontSize: 10 }, encoding: { x: { value: side / 2 }, y: { value: side / 2 } } };
    return { layer: [points, empty], width: side, height: side };
  };
  panel.shared = shared;
  return [values, cols.length, panel];
}

/** Every pair of the measures, a panel each, with no limit to their number: each column of
 * panels shares its measure along x, each row its measure along y, and each pair is drawn once.
 * The panels shrink as the measures grow in number, down to 70 points a side. */
function pairsSpec(r: Recommendation): Spec {
  const [values, n, panel] = pairPanels(r);
  const side = Math.max(70, Math.min(200, Math.floor(600 / (n - 1))));
  const rows: Spec[] = [];
  for (let y = 1; y < n; y++) {
    const across: Spec[] = [];
    for (let x = 0; x < y; x++) across.push(panel(x, y, side, y === n - 1, x === 0));
    rows.push({ hconcat: across, spacing: 8, bounds: "flush" }); // a grid by the size of the panels, whatever room an axis takes
  }
  return { data: { values }, vconcat: rows, spacing: 8 };
}

/** One measure along x in every panel, each of the other measures along y in a panel of its own. */
function againstSpec(r: Recommendation, base: number): Spec {
  const [values, n, panel] = pairPanels(r);
  const panels: Spec[] = [];
  let others = [...Array(n).keys()].filter((y) => y !== base);
  // a measure that never stands in a row beside the base has no panel, unless none has
  const beside = others.filter((y) => panel.shared!(base, y).length);
  if (beside.length) others = beside;
  // A level of the hierarchy that the colour does not show stays in the chart: a row of panels for each of its values
  const parent = parentOf(r);
  const group = r.facet1 !== "none" && r.f1 !== null && r.f1 !== parent ? r.f1 : null;
  if (group !== null) return againstInGroups(r, base, others, group, parent);
  for (const y of others) panels.push(panel(base, y, 180));
  return { data: { values }, columns: 3, concat: panels };
}

/** Against one measure where the names have a level of the hierarchy that is not the colour: a row
 *  of panels for each value of that level, a column for each other measure on a scale of its own,
 *  the base measure along x in all. Each panel holds the rows with a number in both of its measures. */
function againstInGroups(r: Recommendation, base: number, others: number[], group: number, parent: number | null): Spec {
  const names = r.titles;
  const cols = pairColumns(r);
  const label = r.di !== null && !cols.includes(r.di) ? r.di : null;
  const said = unshown(r, [...cols, label, parent, group]);
  const values: Spec[] = [];
  for (const row of r.grid) {
    const x = parseNumber(row[cols[base]]);
    if (x === null) continue;
    for (const k of others) {
      const y = parseNumber(row[cols[k]]);
      if (y === null) continue;
      const v: Spec = { x, y, key: names[cols[k]], group: row[group] };
      if (label !== null) v.label = row[label];
      if (parent !== null) v.series = row[parent];
      for (const c of said) v[`c${c}`] = row[c];
      values.push(v);
    }
  }
  const agg: Spec = r.aggregate !== "none" ? { aggregate: r.aggregate } : {};
  const enc: Spec = {
    x: { field: "x", type: "quantitative", title: names[cols[base]], scale: { zero: false }, axis: { tickCount: 3 }, ...agg },
    y: { field: "y", type: "quantitative", title: null, scale: { zero: false }, axis: { tickCount: 3 }, ...agg },
    column: { field: "key", type: "nominal", title: null, sort: others.map((k) => names[cols[k]]), header: { labelFontWeight: "bold" } },
    row: { field: "group", type: "nominal", title: names[group], sort: null },
  };
  if (label !== null) enc.detail = { field: "label", type: "nominal", title: names[label] };
  if (parent !== null) enc.color = colourOf(r, parent);
  enc.tooltip = [
    ...(label !== null ? [{ field: "label", title: names[label] }] : []),
    { field: "group", title: names[group] },
    { field: "x", title: names[cols[base]], ...agg },
    { field: "key", title: "measure" },
    { field: "y", title: "value", ...agg },
    ...(parent !== null ? [{ field: "series", title: names[parent] }] : []),
    ...said.map((c) => ({ field: `c${c}`, title: names[c] })),
  ];
  return {
    data: { values },
    mark: { type: "point", filled: true, opacity: 0.7, size: 30 },
    encoding: enc,
    width: 160,
    height: 120,
    resolve: { scale: { y: "independent" } },
  };
}

function parentOf(r: Recommendation): number | null {
  if (r.color === "series") return r.si;
  return r.facet1 !== "none" ? r.f1 : null;
}

const BLUES: [string, string] = ["#08306b", "#6baed6"];
const ORANGES: [string, string] = ["#fdae6b", "#7f2704"];
const RAMP = ["#deebf7", "#08306b"];

/** The colour a share t of the way from a to b. */
function blend(a: string, b: string, t: number): string {
  const parts = (c: string) => [1, 3, 5].map((i) => parseInt(c.slice(i, i + 2), 16));
  const [x, y] = [parts(a), parts(b)];
  return "#" + x.map((v, i) => Math.floor(v + (y[i] - v) * t + 0.5).toString(16).padStart(2, "0")).join("");
}

/** n colours for values in an order, more than can be told apart as hues:
 * the first half as steps of blue from dark to light, the second as steps
 * of orange from light to dark. */
function twoHues(n: number): string[] {
  const first = Math.floor((n + 1) / 2);
  const steps = (ends: [string, string], k: number) =>
    Array.from({ length: k }, (_, i) => blend(ends[0], ends[1], i / Math.max(k - 1, 1)));
  return [...steps(BLUES, first), ...steps(ORANGES, n - first)];
}

/** The colours of every chart, in one place: two hues with a gradient each
 * for more than ten values in an order, one hue from light to dark for an
 * amount, unless the chart chose a scale with two ends of its own. */
function paint(spec: any, two = false): void {
  if (Array.isArray(spec)) return spec.forEach((part) => paint(part, two));
  if (!spec || typeof spec !== "object") return;
  const colour = spec.encoding?.color;
  if (colour && typeof colour === "object") {
    const scale = colour.scale ?? {};
    if (two && colour.type === "ordinal" && scale.domain?.length)
      colour.scale = { ...scale, range: twoHues(scale.domain.length) };
    else if (colour.type === "quantitative" && !("range" in scale) && !("scheme" in scale))
      colour.scale = { ...scale, range: RAMP };
  }
  for (const key of ["layer", "vconcat", "hconcat", "concat", "spec"]) if (key in spec) paint(spec[key], two);
}

// Large numbers on an axis are written short: 1.2M, not 1,200,000.
// The number in a cell of a matrix: three digits, and thousands written short (9.21k, not 9.21e+3).
const CELL_TEXT = "datum.value === null ? '' : abs(datum.value) >= 1000 ? format(datum.value, '.3~s') : format(datum.value, '.3~g')";
const COMPACT = "abs(datum.value) >= 10000 ? format(datum.value, '~s') : datum.label";
const DRAWN_AS_ONE = ["arc", "rect", "geoshape", "text", "area", "boxplot"]; // marks that a legend does not dim

/** What Vega-Lite can do for any chart with a colour for names, added in one
 * place: a click on an entry of the legend dims the other series; points of
 * up to six colours also differ by shape; a long legend is set in two
 * columns; and the names of panels down the page are written level. */
function dress(spec: any): void {
  const enc = spec.encoding;
  const mark = spec.mark;
  const kind = mark && typeof mark === "object" ? mark.type : mark;
  if (!enc || typeof enc !== "object" || kind == null) return;
  if (enc.row && typeof enc.row === "object" && !("header" in enc.row)) enc.row.header = { labelAngle: 0, labelAlign: "left" };
  const colour = enc.color;
  if (!colour || typeof colour !== "object" || !["nominal", "ordinal"].includes(colour.type) || !("field" in colour) || colour.legend === null) return;
  const domain: unknown[] = colour.scale?.domain ?? [];
  if (domain.length > WEIGHTS.limits.LONG_LEGEND) colour.legend = { ...colour.legend, columns: 2, symbolLimit: 0 };
  if ((kind === "point" || kind === "circle") && domain.length >= 2 && domain.length <= WEIGHTS.limits.MAX_SHAPES && colour.type === "nominal" && !("shape" in enc)) {
    enc.shape = Object.fromEntries(Object.entries(colour).filter(([k]) => ["field", "type", "title", "sort", "scale", "legend"].includes(k)));
    enc.shape.scale = { domain };
  }
  // (Vega-Lite cannot bind a selection where panels have scales of their own.)
  if (!DRAWN_AS_ONE.includes(kind) && !("opacity" in enc) && !("params" in spec) && !("resolve" in spec)) {
    spec.params = [{ name: "picked", select: { type: "point", fields: [colour.field] }, bind: "legend" }];
    const shown = mark && typeof mark === "object" && "opacity" in mark ? mark.opacity : 1;
    enc.opacity = { condition: { param: "picked", value: shown }, value: 0.12 };
  }
}

/** Takes off what dress() added, where a spec is made into another chart. */
function undress(spec: any): void {
  delete spec.params;
  const enc = spec.encoding ?? {};
  if (enc.opacity && "condition" in enc.opacity) delete enc.opacity;
  delete enc.shape;
}

function colourOf(r: Recommendation, i: number): Spec {
  return {
    field: "series",
    type: COLOUR_TYPE[r.colorScale],
    title: r.titles[i],
    sort: null,
    scale: { domain: [...new Set(r.grid.map((row) => row[i]).filter((v) => v))] },
  };
}

const complete = (v: Spec): boolean => Object.values(v).every((x) => x !== null && x !== "");

/** A bar for each name from the first measure to the second, in the order of the starts. */
function rangeSpec(r: Recommendation): Spec {
  const names = r.titles;
  const di = r.di!;
  const [a, b] = r.measures;
  const group = parentOf(r);
  const values: Spec[] = [];
  for (const row of r.grid) {
    const v: Spec = { dim: row[di], start: parseNumber(row[a]), end: parseNumber(row[b]) };
    if (group !== null) v.series = row[group];
    if (complete(v)) values.push(v);
  }
  const enc: Spec = {
    y: { field: "dim", type: "nominal", title: names[di], sort: { field: "start", order: "ascending" } },
    x: { field: "start", type: "quantitative", title: `${names[a]} to ${names[b]}`, scale: { zero: false } },
    x2: { field: "end" },
    tooltip: [
      { field: "dim", title: names[di] },
      { field: "start", title: names[a] },
      { field: "end", title: names[b] },
    ],
  };
  if (group !== null) enc.color = colourOf(r, group);
  return { data: { values }, mark: { type: "bar", cornerRadius: 2 }, encoding: enc, width: 300, height: { step: 14 } };
}


/** The plane of two numbers in bins, each coloured by the number of rows in it. */
function densitySpec(r: Recommendation): Spec {
  const names = r.titles;
  const [xi, yi] = r.channel === "detail" ? r.scatterMeasures : [r.di!, r.measures[0]];
  const values = r.grid.map((row) => ({ x: parseNumber(row[xi]), y: parseNumber(row[yi]) })).filter((v) => v.x !== null && v.y !== null);
  const axis = (field: string, i: number): Spec => ({ field, type: "quantitative", bin: { maxbins: WEIGHTS.limits.DENSITY_BINS }, title: names[i] });
  return {
    data: { values },
    mark: "rect",
    encoding: { x: axis("x", xi), y: axis("y", yi), color: { aggregate: "count", type: "quantitative", title: COUNTED } },
    width: 300,
    height: 220,
    config: { view: { stroke: null } },
  };
}

const MAP_WIDTH = 420;
const MAP_MIN_HEIGHT = 180;
const MAP_MAX_HEIGHT = 340;
const MAX_LATITUDE = 80;
const radians = (d: number): number => (d * Math.PI) / 180;
const mercator = (lat: number): number => Math.log(Math.tan(Math.PI / 4 + radians(Math.max(Math.min(lat, MAX_LATITUDE), -MAX_LATITUDE)) / 2));
const round = (v: number, digits: number): number => Math.round(v * 10 ** digits) / 10 ** digits;

const LAND = { type: "geoshape", fill: "#f6f6f6", stroke: "#cfcfcf", strokeWidth: 0.5, tooltip: null };
const AREA_RAMP = ["#c6dbef", "#08306b"]; // one hue, and its lightest step is still darker than the land without a value

/** A Mercator projection cut to a box in degrees, with a tenth of its extent
 *  as a margin on each side. Returns the projection and the height. */
function cutTo(west: number, east: number, southDeg: number, northDeg: number): [Spec, number] {
  const south = mercator(southDeg);
  const north = mercator(northDeg);
  const dLon = Math.max(radians(east - west), radians(1)) * 1.2;
  const dLat = Math.max(north - south, radians(1)) * 1.2;
  const height = Math.min(Math.max((MAP_WIDTH * dLat) / dLon, MAP_MIN_HEIGHT), MAP_MAX_HEIGHT);
  const scale = Math.min(MAP_WIDTH / dLon, height / dLat);
  const middle = ((2 * Math.atan(Math.exp((south + north) / 2)) - Math.PI / 2) * 180) / Math.PI;
  const h = Math.round(height);
  return [
    {
      type: "mercator",
      scale: round(scale, 1),
      center: [round((west + east) / 2, 3), round(middle, 3)],
      translate: [MAP_WIDTH / 2, h / 2],
      clipExtent: [
        [0, 0],
        [MAP_WIDTH, h],
      ],
    },
    h,
  ];
}

/** A name as the outlines know it: its letters, in lower case. */
const fold = (text: string): string => [...text.toLowerCase()].filter((ch) => /\p{L}/u.test(ch)).join("");

/** The places by name as areas on a map, each coloured by its value. The
 *  names are looked up among the countries and among the US states, and the
 *  map is the one that knows more of them. A place that the outlines do not
 *  hold is not drawn, and the map says how many are. */
function areasSpec(r: Recommendation): Spec {
  const names = r.titles;
  const di = r.di!;
  const shown = r.measures;
  const rows = r.grid
    .map((row): [string, (number | null)[]] => [row[di], shown.map((m) => parseNumber(row[m]))])
    .filter(([name, v]) => name !== "" && v.some((x) => x !== null));
  const found = (which: "world" | "us") => rows.filter(([name]) => fold(name) in OUTLINES[which].names).length;
  const which = found("us") > found("world") ? "us" : "world";
  const atlas = OUTLINES[which];
  const several = shown.length > 1;
  // with several measures the legend of each map is titled by its field, so the fields carry the column names
  const fields = several ? shown.map((m, k) => `${r.names[m].replace(/[^\p{L}\p{N}_ ]/gu, "_")} (${k + 1})`) : ["value"];
  const values = rows
    .filter(([name]) => fold(name) in atlas.names)
    .map(([name, v]) => ({ id: atlas.names[fold(name)], dim: name, ...Object.fromEntries(fields.map((f, k) => [f, v[k]])) }) as Spec);
  let projection: Spec = { type: "albersUsa" };
  let height = 260;
  if (which === "world") {
    const box = values.length ? values.map((v) => atlas.boxes[String(v.id)]) : [[-180, -60, 180, 80]];
    const south = Math.max(Math.min(...box.map((b) => b[1])), -60);
    const north = Math.min(Math.max(...box.map((b) => b[3])), MAX_LATITUDE);
    [projection, height] = cutTo(Math.min(...box.map((b) => b[0])), Math.max(...box.map((b) => b[2])), south, north);
  }
  const colour: Spec = { field: several ? { repeat: "row" } : "value", type: "quantitative", ...(several ? {} : { title: names[shown[0]] }) };
  if (several) colour.scale = { range: AREA_RAMP };
  else if (r.measureScale === "symlog")
    // a wide range with zero in it: equal steps for equal factors, down to zero
    colour.scale = { type: "symlog", ...(values.some((v) => (v.value || 0) < 0) ? { scheme: "redblue", domainMid: 0 } : { range: AREA_RAMP }) };
  else if (r.measureScale === "diverging") colour.scale = { scheme: "redblue", domainMid: 0 };
  else if (r.measureScale === "log" && values.every((v) => v.value !== null && v.value > 0)) colour.scale = { type: "log", range: AREA_RAMP };
  else colour.scale = { range: AREA_RAMP };
  const unit: Spec = {
    width: MAP_WIDTH,
    height,
    projection,
    data: { values: atlas.outlines, format: { type: "topojson", feature: atlas.feature } },
    layer: [
      { mark: LAND },
      {
        transform: [{ lookup: "id", from: { data: { values }, key: "id", fields: ["dim", ...fields] } }, { filter: "isValid(datum.dim)" }],
        mark: { type: "geoshape", stroke: "white", strokeWidth: 0.5 },
        encoding: {
          color: colour,
          tooltip: [{ field: "dim", title: names[di] }, ...fields.map((f, k) => ({ field: f, title: names[shown[k]] }))],
        },
      },
    ],
  };
  // the same map once for each measure
  const spec: Spec = several
    ? { repeat: { row: fields }, spec: unit, resolve: { scale: { color: "independent" } }, config: { view: { stroke: null } } }
    : { ...unit, config: { view: { stroke: null } } };
  if (values.length < rows.length)
    spec.title = { text: `${values.length} of ${rows.length} places are on this map`, orient: "bottom", fontSize: 10, fontWeight: "normal", color: "gray" };
  return spec;
}

/** A point for each row at its longitude and latitude, over the outlines of
 *  the countries, cut to the points. A measure that is no coordinate is the
 *  size, and a grouping column the colour. */
function mapSpec(r: Recommendation): Spec {
  const names = r.titles;
  const [lat, lon] = r.place!;
  let group = parentOf(r);
  if (group !== null && new Set(r.grid.map((row) => row[group!])).size > WEIGHTS.limits.MAX_COLOURS) group = null;
  const size = r.measures.find((m) => m !== lat && m !== lon && r.names[m] !== COUNTED) ?? null;
  const label = r.di !== null && r.di !== lat && r.di !== lon && (r.roles[r.di] === "dimension" || r.roles[r.di] === "geo") ? r.di : null;
  const values: Spec[] = [];
  for (const row of r.grid) {
    const v: Spec = { lat: parseNumber(row[lat]), lon: parseNumber(row[lon]) };
    if (size !== null) v.size = parseNumber(row[size]);
    if (group !== null) v.series = row[group];
    if (label !== null) v.label = row[label];
    if (complete(v)) values.push(v);
  }
  const lats = values.length ? values.map((v) => v.lat as number) : [0];
  const lons = values.length ? values.map((v) => v.lon as number) : [0];
  const [projection, h] = cutTo(Math.min(...lons), Math.max(...lons), Math.min(...lats), Math.max(...lats));
  const enc: Spec = { longitude: { field: "lon", type: "quantitative" }, latitude: { field: "lat", type: "quantitative" } };
  const tooltip: Spec[] = [
    { field: "lat", title: names[lat] },
    { field: "lon", title: names[lon] },
  ];
  if (size !== null) {
    enc.size = { field: "size", type: "quantitative", title: names[size], scale: { range: [8, 400] } };
    tooltip.unshift({ field: "size", title: names[size] });
  }
  if (group !== null) {
    enc.color = colourOf(r, group);
    tooltip.unshift({ field: "series", title: names[group] });
  }
  if (label !== null) tooltip.unshift({ field: "label", title: names[label] });
  enc.tooltip = tooltip;
  const small = values.length > 300 && size === null;
  return {
    width: MAP_WIDTH,
    height: h,
    projection,
    layer: [
      {
        data: { values: OUTLINES.world.outlines, format: { type: "topojson", feature: OUTLINES.world.feature } },
        mark: LAND,
      },
      { data: { values }, mark: { type: "circle", opacity: 0.6, ...(small ? { size: 12 } : {}) }, encoding: enc },
    ],
    config: { view: { stroke: null } },
  };
}

const TREEMAP_WIDTH = 420;
const TREEMAP_HEIGHT = 260;
type Box = [number, number, number, number];

/** The squarified treemap of Bruls, Huizing and van Wijk: items, from large
 *  to small, are laid in rows along the shorter side, and a row is closed
 *  when one more item would make its tiles less square. Code: a layout. */
function squarify<K>(all: [K, number][], x: number, y: number, w: number, h: number): Map<K, Box> {
  const out = new Map<K, Box>();
  let items = all.filter(([, v]) => v > 0);
  let total = items.reduce((s, [, v]) => s + v, 0);
  const worst = (row: number[], side: number, scale: number): number => {
    const area = row.reduce((s, v) => s + v, 0) * scale;
    return Math.max(...row.map((v) => Math.max((side * side * v * scale) / (area * area), (area * area) / (side * side * v * scale))));
  };
  while (items.length) {
    const scale = (w * h) / total; // pixels of area per unit, for what is left
    const side = Math.min(w, h);
    const sizes = items.map(([, v]) => v);
    let n = 1;
    while (n < items.length && worst(sizes.slice(0, n + 1), side, scale) <= worst(sizes.slice(0, n), side, scale)) n++;
    const row = items.slice(0, n);
    const sum = row.reduce((s, [, v]) => s + v, 0);
    const thick = (sum * scale) / side;
    let at = 0;
    for (const [k, v] of row) {
      const length = (v * scale) / thick;
      out.set(k, w >= h ? [x, y + at, thick, length] : [x + at, y, length, thick]);
      at += length;
    }
    if (w >= h) {
      x += thick;
      w -= thick;
    } else {
      y += thick;
      h -= thick;
    }
    total -= sum;
    items = items.slice(n);
  }
  return out;
}

/** The values as areas. With a parent level, the parents are laid out first
 *  and their children inside them, and a parent is a colour. */
function treemapSpec(r: Recommendation): Spec {
  const names = r.titles;
  const di = r.di!;
  const m = r.measures[0];
  const group = parentOf(r);
  const leaves: [string, string, number][] = [];
  for (const row of r.grid) {
    const v = parseNumber(row[m]);
    if (v !== null && v > 0 && row[di] !== "" && (group === null || row[group] !== "")) leaves.push([row[di], group !== null ? row[group] : "", v]);
  }
  const parents = new Map<string, number>();
  for (const [, p, v] of leaves) parents.set(p, (parents.get(p) ?? 0) + v);
  const bySize = <K,>(a: [K, number], b: [K, number]): number => b[1] - a[1];
  const order = [...parents.entries()].sort(bySize);
  const boxes = squarify(order, 0, 0, TREEMAP_WIDTH, TREEMAP_HEIGHT);
  const values: Spec[] = [];
  for (const [p] of order) {
    const inside = leaves.map((leaf, i): [number, number] => [i, leaf[2]]).filter(([i]) => leaves[i][1] === p).sort(bySize);
    const [bx, by, bw, bh] = boxes.get(p)!;
    for (const [i, [x, y, w, h]] of squarify(inside, bx, by, bw, bh)) {
      const [name, , v] = leaves[i];
      const fits = h >= 14 && name.length * 6.5 + 6 <= w;
      values.push({ dim: name, series: p, value: v, x: round(x, 2), x2: round(x + w, 2), y: round(y, 2), y2: round(y + h, 2), label: fits ? name : "" });
    }
  }
  const colour = group !== null ? colourOf(r, group) : { field: "dim", type: "nominal", legend: null, sort: null };
  const tooltip: Spec[] = [
    { field: "dim", title: names[di] },
    { field: "value", title: names[m] },
  ];
  if (group !== null) tooltip.unshift({ field: "series", title: names[group] });
  return {
    data: { values },
    width: TREEMAP_WIDTH,
    height: TREEMAP_HEIGHT,
    encoding: {
      x: { field: "x", type: "quantitative", axis: null, scale: { domain: [0, TREEMAP_WIDTH], nice: false } },
      x2: { field: "x2" },
      y: { field: "y", type: "quantitative", axis: null, scale: { domain: [0, TREEMAP_HEIGHT], nice: false, reverse: true } },
      y2: { field: "y2" },
    },
    layer: [
      { mark: { type: "rect", stroke: "white", strokeWidth: 1 }, encoding: { color: colour, tooltip } },
      {
        mark: { type: "text", align: "left", baseline: "top", dx: 3, dy: 3, fontSize: 10, tooltip: null },
        encoding: { text: { field: "label" } },
      },
    ],
    title: { text: names[m], fontSize: 11, anchor: "start" },
    config: { view: { stroke: null } },
  };
}

/** Every row of a table whose bars are means: as a point beside its group
 *  ("strip"), or the rows of each group as a box ("boxplot"). The groups,
 *  the colour and the panels are those of the bars. */
function rowsSpec(r: Recommendation, name: string): Spec {
  const names = r.titles;
  const di = r.di!;
  const ms = r.measures;
  const group = r.color === "series" ? r.si : null;
  const facet = r.facet1 !== "none" ? r.f1 : null;
  const several = ms.length > 1; // a panel for each measure, on a scale of its own
  const values: Spec[] = [];
  for (const row of r.grid) {
    for (const m of ms) {
      const v: Spec = { dim: row[di], value: parseNumber(row[m]) };
      if (several) v.key = names[m];
      if (group !== null) v.series = row[group];
      if (facet !== null) v.facet1 = row[facet];
      if (complete(v)) values.push(v);
    }
  }
  const byMean = r.sort === "-measure" && !several ? { field: "value", op: "mean", order: "descending" } : null;
  const enc: Spec = {
    y: { field: "dim", type: "nominal", title: names[di], sort: byMean },
    x: { field: "value", type: "quantitative", title: several ? null : names[ms[0]], scale: { zero: false } },
  };
  if (group !== null) {
    enc.color = colourOf(r, group);
    enc.yOffset = { field: "series", sort: null };
  }
  if (facet !== null) enc[r.facet1 === "column" ? "column" : "row"] = { field: "facet1", type: "nominal", title: names[facet], sort: null };
  if (several) enc[r.facet1 === "column" ? "row" : "column"] = { field: "key", type: "nominal", title: null, sort: null };
  const narrow = r.facet1 === "column" || ms.length > 2;
  const spec: Spec = {
    data: { values },
    encoding: enc,
    width: narrow ? 140 : !several ? 300 : 220,
    height: { step: group !== null ? 12 * Math.max(enc.color.scale.domain.length, 2) : 20 },
  };
  if (name === "errorbars") {
    // the mean of each group, and one standard deviation of its rows to either side
    const facets: Spec = {};
    for (const k of ["row", "column"]) {
      if (k in enc) {
        facets[k] = enc[k];
        delete enc[k];
      }
    }
    const inner: Spec = {
      layer: [
        { mark: { type: "errorbar", extent: "stdev", ticks: true } },
        { mark: { type: "point", filled: true, size: 40 }, encoding: { x: { field: "value", aggregate: "mean", type: "quantitative" } } },
      ],
      encoding: enc,
      width: spec.width,
      height: spec.height,
    };
    const out: Spec = {
      data: spec.data,
      title: { text: "mean and standard deviation", anchor: "start", fontSize: 11 },
      ...(Object.keys(facets).length ? { facet: facets, spec: inner } : inner),
    };
    const resolveE: Spec = {};
    if (r.facet1 === "nested row") resolveE.y = "independent";
    if (several) resolveE.x = "independent";
    if (Object.keys(resolveE).length) out.resolve = { scale: resolveE };
    return out;
  }
  if (name === "boxplot") {
    spec.mark = { type: "boxplot", extent: 1.5 };
    if (byMean) {
      // the boxes in the order of the bars and of the points: by their mean
      spec.transform = [{ joinaggregate: [{ op: "mean", field: "value", as: "mean" }], groupby: ["dim"] }];
      enc.y.sort = { field: "mean", op: "max", order: "descending" };
    }
  } else {
    spec.mark = { type: "point", filled: true, size: 18, opacity: 0.45 };
    enc.tooltip = [
      { field: "dim", title: names[di] },
      ...(several ? [{ field: "key", title: "measure" }] : []),
      { field: "value", title: several ? "value" : names[ms[0]] },
    ];
  }
  const resolve: Spec = {};
  if (r.facet1 === "nested row") resolve.y = "independent";
  if (several) resolve.x = "independent";
  if (Object.keys(resolve).length) spec.resolve = { scale: resolve };
  return spec;
}

/** A date on the axis and the hour of the day as the colour, drawn as what they are together: one
 *  line over the days and hours. The hour is added to its date, and the colour has nothing left to say. */
function momentSpec(r: Recommendation): Spec {
  const di = r.di!;
  const si = r.si!;
  const grid: Grid = [];
  for (const row of r.grid) {
    const day = toIso(row[di], r.dayFirst[di]);
    const hour = parseNumber(row[si]);
    if (day === null || hour === null) continue;
    const at = new Date(Date.parse(`${day}Z`) + hour * 3600e3).toISOString().slice(0, 19);
    grid.push(row.map((cell, c) => (c === di ? at : cell)));
  }
  const titles = r.titles.map((t, c) => (c === di ? `${t} and ${r.titles[si]}` : t));
  const one: Recommendation = {
    ...r,
    grid,
    titles,
    columns: r.titles.map((_, c) => grid.map((row) => row[c])),
    color: "none",
    si: null,
    colorScale: "categorical",
    points: "no",
    form: "plain",
  };
  const { $schema: _, ...spec } = fullSpec(one);
  undress(spec);
  return spec;
}

/** A line for each name across all its measures. Each measure has a scale
 *  of its own, from its lowest value to its highest. A parent level is the colour. */
function parallelSpec(r: Recommendation): Spec {
  const names = r.titles;
  const di = r.di!;
  let group = parentOf(r);
  if (group !== null && new Set(r.grid.map((row) => row[group!])).size > WEIGHTS.limits.MAX_COLOURS) group = null;
  const values: Spec[] = [];
  for (const row of r.grid)
    for (const m of r.measures) {
      const v: Spec = { dim: row[di], key: names[m], value: parseNumber(row[m]) };
      if (group !== null) v.series = row[group];
      if (complete(v)) values.push(v);
    }
  const enc: Spec = {
    x: { field: "key", type: "nominal", sort: null, title: null, axis: { labelAngle: -30, labelOverlap: false } },
    y: { field: "at", type: "quantitative", title: "from the lowest to the highest value of each", axis: { labels: false, ticks: false } },
    detail: { field: "dim" },
    tooltip: [
      { field: "dim", title: names[di] },
      { field: "key", title: "measure" },
      { field: "value", title: "value" },
    ],
  };
  if (group !== null) enc.color = colourOf(r, group);
  return {
    data: { values },
    transform: [
      {
        joinaggregate: [
          { op: "min", field: "value", as: "lo" },
          { op: "max", field: "value", as: "hi" },
        ],
        groupby: ["key"],
      },
      { calculate: "datum.hi > datum.lo ? (datum.value - datum.lo) / (datum.hi - datum.lo) : 0.5", as: "at" },
    ],
    mark: { type: "line", opacity: 0.5, point: r.grid.length <= 40 },
    encoding: enc,
    width: { step: 64 },
    height: 220,
  };
}


/** The table itself, as text marks: the first rows of what the networks read. */
export function tableSpec(r: Recommendation): Spec {
  const shown = r.grid.slice(0, WEIGHTS.limits.TABLE_ROWS);
  const values: Spec[] = shown.flatMap((row, i) => row.slice(0, r.width).map((text, column) => ({ row: i, column, text })));
  r.titles.slice(0, r.width).forEach((text, column) => values.push({ row: -1, column, text }));
  const spec: Spec = {
    data: { values },
    width: { step: 84 },
    height: { step: 16 },
    encoding: {
      x: { field: "column", type: "ordinal", axis: null },
      y: { field: "row", type: "ordinal", axis: null },
      text: { field: "text" },
    },
    layer: [
      { transform: [{ filter: "datum.row >= 0" }], mark: { type: "text", limit: 80 } },
      { transform: [{ filter: "datum.row < 0" }], mark: { type: "text", limit: 80, fontWeight: "bold" } },
    ],
    view: { stroke: null },
  };
  if (r.grid.length > WEIGHTS.limits.TABLE_ROWS)
    spec.title = {
      text: `first ${WEIGHTS.limits.TABLE_ROWS} of ${r.grid.length} rows`,
      orient: "bottom",
      fontSize: 10,
      fontWeight: "normal",
      color: "gray",
    };
  return spec;
}

/** The recommendation for another placement of the columns. */
export function placed(r: Recommendation, name: string): Recommendation {
  return recommend(r.source, r.input, name as typeNet.Placement);
}

/** What a placement changes, in words: "product on the axis". The column
 *  is the candidate that the type network named for it. */
export function placementLabel(r: Recommendation, name: string): string {
  const title = r.titles[r.candidates[name]!];
  if (name === "spread") return r.spread ? `the mean of ${title}` : `the spread of ${title}`;
  return name.startsWith("axis") ? `${title} on the axis` : `${title} as the colour`;
}

/** The curve of the distribution of one measure in each group: a row for each group on one axis,
 *  the colour of the bars as overlaid curves. */
const CURVE_FORMAT = ",.3~r"; // a place along a smooth curve, to three digits

function curvesSpec(r: Recommendation): Spec {
  const names = r.titles;
  const di = r.di!;
  const m = r.measures[0];
  const group = r.color === "series" ? r.si : null;
  const values: Spec[] = [];
  for (const row of r.grid) {
    const v: Spec = { dim: row[di], value: parseNumber(row[m]) };
    if (group !== null) v.series = row[group];
    if (complete(v)) values.push(v);
  }
  const enc: Spec = {
    x: { field: "value", type: "quantitative", title: names[m] },
    y: { field: "density", type: "quantitative", title: null, axis: null, stack: null },
    row: { field: "dim", type: "nominal", title: names[di], sort: null },
  };
  if (group !== null) enc.color = colourOf(r, group);
  // a point of the curve says whose it is and where along the axis; the height of a density has no reading
  enc.tooltip = [
    { field: "dim", title: names[di] },
    ...(group !== null ? [{ field: "series", title: names[group] }] : []),
    { field: "value", type: "quantitative", title: names[m], format: CURVE_FORMAT },
  ];
  return {
    data: { values },
    transform: [{ density: "value", groupby: ["dim", ...(group !== null ? ["series"] : [])], steps: 100 }],
    mark: { type: "area", line: true, opacity: 0.6 },
    encoding: enc,
    width: 300,
    height: 50,
  };
}

/** Two measures against each other, joined in the order of the axis: the path they take.
 *  The first and the last point say where it starts and ends. */
function pathSpec(r: Recommendation): Spec {
  const names = r.titles;
  const di = r.di!;
  const [a, b] = r.measures;
  const values: Spec[] = [];
  for (const row of r.grid) {
    const dv = r.type === "temporal" ? toIso(row[di], r.dayFirst[di]) : parseNumber(row[di]);
    const v: Spec = { dim: dv, label: row[di], a: parseNumber(row[a]), b: parseNumber(row[b]) };
    if (complete(v)) values.push(v);
  }
  const ends = (values.length > 1 ? [values[0], values[values.length - 1]] : values).map((v) => ({ ...v, end: v.label }));
  const kind = r.type === "temporal" ? "temporal" : "quantitative";
  return {
    data: { values },
    encoding: {
      x: { field: "a", type: "quantitative", title: names[a], scale: { zero: false } },
      y: { field: "b", type: "quantitative", title: names[b], scale: { zero: false } },
    },
    width: 300,
    height: 220,
    layer: [
      {
        mark: { type: "line", point: true, opacity: 0.8 },
        encoding: {
          order: { field: "dim", type: kind },
          tooltip: [
            { field: "label", title: names[di] },
            { field: "a", title: names[a] },
            { field: "b", title: names[b] },
          ],
        },
      },
      { data: { values: ends }, mark: { type: "text", dy: -9, fontSize: 10 }, encoding: { text: { field: "end" } } },
    ],
  };
}

/** A range as its two ends: a point for the start, a point for the end, and a rule between them. */
function dumbbellSpec(r: Recommendation): Spec {
  const names = r.titles;
  const [a, b] = r.measures;
  const spec = rangeSpec(r);
  const enc = spec.encoding;
  delete enc.x2;
  delete enc.color;
  const end = (field: string, name: string): Spec => ({
    mark: { type: "point", filled: true, size: 50 },
    encoding: {
      x: { field, type: "quantitative" },
      color: { datum: name, type: "nominal", title: null, scale: { domain: [names[a], names[b]] } },
    },
  });
  return {
    data: spec.data,
    encoding: enc,
    width: spec.width,
    height: spec.height,
    layer: [{ mark: { type: "rule", color: "#9aa5b1" }, encoding: { x2: { field: "end" } } }, end("start", names[a]), end("end", names[b])],
  };
}

/** A histogram as a smooth curve: the density of the numbers in place of their bins, in the same panels. */
function smoothSpec(r: Recommendation): Spec {
  const { $schema: _, ...spec } = fullSpec(r);
  undress(spec);
  const enc = spec.encoding;
  const d = r.channel;
  const m = d === "y" ? "x" : "y";
  const by = ["series", "facet1", "facet2"].filter((f) => Object.values(enc).some((e: any) => e && typeof e === "object" && e.field === f));
  spec.transform = [{ density: "dim", groupby: by, steps: 100, as: ["dim", "density"] }];
  delete enc[d].bin;
  enc[m] = { field: "density", type: "quantitative", title: null, axis: null, stack: null };
  for (const channel of ["row", "column"]) if (channel in enc) enc[channel].sort = null;
  const titled: Spec = {};
  for (const e of Object.values(enc) as any[]) if (e && typeof e === "object" && by.includes(e.field)) titled[e.field] = e.title;
  enc.tooltip = [...by.map((f) => ({ field: f, title: titled[f] })), { field: "dim", type: "quantitative", title: enc[d].title || r.titles[r.di!], format: CURVE_FORMAT }];
  spec.mark = { type: "area", line: true, opacity: 0.6 };
  delete spec.title;
  return spec;
}

/** The spec of one alternative. Each is the recommended spec with one thing
 *  changed, so that it shows the same columns in the same slots. */
export function alternativeSpec(r: Recommendation, name: string): Spec {
  if (name === "table") return tableSpec(r);
  if (chartNet.PLACEMENTS.includes(name)) {
    // the same table with the columns placed otherwise, decided anew
    const { $schema: _, ...spec } = fullSpec(placed(r, name));
    return spec;
  }
  if (name === "treemap") return treemapSpec(r);
  if (name === "areas") return areasSpec(r);
  if (name === "strip" || name === "boxplot" || name === "errorbars") return rowsSpec(r, name);
  if (name === "smooth") return r.bin === "binned" ? smoothSpec(r) : curvesSpec(r);
  if (name === "path") return pathSpec(r);
  if (name === "dumbbell") return dumbbellSpec(r);
  if (name === "parallel") return parallelSpec(r);
  if (name === "moment") return momentSpec(r);
  if (name === "pairs") return pairsSpec(r);
  if (name.startsWith("against:")) return againstSpec(r, Number(name.slice(8)));
  if (r.form !== "plain") r = { ...r, form: "plain" }; // every other alternative is drawn from the bars or points under the form
  if (name === "plain") {
    const { $schema: _, ...spec } = fullSpec(r);
    return spec;
  }
  if (name === "scatter" || name === "bubble") {
    // the measures against each other; the dimension labels the points
    const sm = r.scatterMeasures;
    return scatterSpec(r, sm[0], sm[1], name === "bubble" ? sm[2] ?? null : null, r.di);
  }
  if (r.mark === "rect") r = { ...r, mark: "bar" }; // a matrix is drawn from its bars, and so are its alternatives
  if (name === "stacked" || name === "grouped" || name === "share") r = { ...r, stack: name === "grouped" ? "grouped" : "stacked" }; // the bars on top of each other, or side by side
  if (name !== "dots") r = { ...r, zero: "zero" }; // bars, areas and colours are read from zero
  const { $schema: _, ...spec } = fullSpec(r);
  undress(spec); // dressed again as what it becomes
  if (name === "share") {
    // each bar as shares of its own total
    const m = r.channel === "y" ? "x" : "y";
    Object.assign(spec.encoding[m], { stack: "normalize", axis: { format: "%" }, title: "share of " + (spec.encoding[m].title || "the total") });
    return spec;
  }
  if (name === "bars" || name === "stacked" || name === "grouped") return spec;
  const enc = spec.encoding;
  const faceted = "row" in enc || "column" in enc;
  const asColumns = () => {
    Object.assign(enc.x, { type: "ordinal", sort: "ascending" });
    if (r.type === "temporal") enc.x.timeUnit = "yearmonthdate";
  };
  if (name === "dots") {
    spec.mark = { type: "point", filled: true, size: 40 };
  } else if (name === "columns") {
    // the line's points as upright bars, in order
    spec.mark = "bar";
    asColumns();
    spec.width = { step: faceted ? 8 : 14 };
    sideBySide(r, spec);
  } else if (name === "line") {
    // the bars in their order, joined up
    if (r.channel === "y") {
      [enc.x, enc.y] = [enc.y, enc.x]; // the order runs from left to right
      const scales = spec.resolve?.scale;
      if (scales) {
        const [x, y] = [scales.y, scales.x];
        delete scales.x;
        delete scales.y;
        if (x !== undefined) scales.x = x;
        if (y !== undefined) scales.y = y;
      }
      if (spec.title && typeof spec.title === "object") {
        const { orient: _o, ...title } = spec.title; // the measure's name stood under the panels
        spec.title = { ...title, anchor: "start" };
      }
    }
    if (enc.x.sort === "-x") enc.x.sort = null;
    delete enc.xOffset;
    delete enc.yOffset;
    spec.mark = { type: "line", point: true };
    if (faceted) spec.height = 90;
    else [spec.width, spec.height] = [300, 200];
  } else if (name === "area") {
    spec.mark = "area"; // the lines as stacked bands
    withoutTotals(r, spec);
  } else if (name === "heatmap" || name === "grid") {
    // colour moves to the other axis, the measure becomes the colour
    const d = r.channel;
    const m = d === "y" ? "x" : "y";
    const measure = enc[m];
    // without a colour, the panels are the other axis: 24 hours of 30 days are one grid
    const colour = enc.color ?? enc.row ?? enc.column;
    if (!enc.color) {
      delete enc.row;
      delete enc.column;
    }
    delete spec.resolve;
    enc[m] = { field: colour.field, type: "nominal", title: colour.title ?? null, sort: null };
    enc.color = { ...measure, type: "quantitative" };
    if (r.measureScale === "symlog") {
      // a wide range with zero in it: equal steps for equal factors, down to zero
      const below = spec.data.values.some((v: Spec) => (v.value || 0) < 0);
      enc.color.scale = { type: "symlog", ...(below ? { scheme: "redblue", domainMid: 0 } : {}) };
    } else if (r.measureScale === "diverging") enc.color.scale = { scheme: "redblue", domainMid: 0 }; // two hues that meet at zero
    else if (r.measureScale === "log") enc.color.scale = { type: "log" }; // equal steps for equal factors
    else if (r.measureScale === "ratio")
      enc.color.scale = { type: "log", domainMid: 1, range: ["#f1a340", "#f7f7f7", "#998ec3"] }; // two hues that meet at 1
    if (spec.title && typeof spec.title === "object") {
      enc.color.title = spec.title.text; // the measure's name had moved to the title
      delete spec.title;
    }
    if (d === "x") asColumns();
    else if (enc.y.sort === "-x") enc.y.sort = { field: "value", op: "sum", order: "descending" };
    delete enc.xOffset;
    delete enc.yOffset;
    spec.mark = "rect";
    spec.width = { step: 16 };
    spec.height = { step: 18 };
    if (name === "grid") {
      // the measure as the size of a bubble; the rows keep their colours
      enc.size = { ...enc.color, scale: { range: [0, 600] } };
      enc.color = { field: enc.y.field, type: "nominal", sort: enc.y.sort ?? null, legend: null };
      spec.mark = "circle";
      spec.width = { step: 44 };
      spec.height = { step: 30 };
    }
  } else if (name === "pie") {
    // the bars as slices, the names as colours
    const dim = enc.y;
    const measure = enc.x;
    delete enc.y;
    delete enc.x;
    enc.theta = { ...measure, stack: true };
    // slices with an order of their own (the file order is kept) get a ramp
    const ordered = r.type === "nominal" && r.sort === "none";
    enc.color = {
      field: dim.field,
      type: ordered ? "ordinal" : "nominal",
      sort: null,
      title: dim.title || r.titles[r.di!],
    };
    if (r.sort === "-measure") enc.order = { field: "value", type: "quantitative", sort: "descending" };
    spec.mark = { type: "arc", stroke: "white" };
    delete spec.resolve;
    spec.width = spec.height = faceted ? 80 : 150;
    spec.title ??= { text: measure.title || r.titles[r.measures[0]], fontSize: 11, anchor: "middle" };
  }
  return spec;
}

export interface Alternative {
  name: string;
  score: number;
  spec: Spec;
}

/** The workable alternatives, best first. Equal conditions give nearly
 *  equal scores; the network's own small bias per alternative then decides
 *  the order. */
export function alternatives(r: Recommendation, threshold = 0.5): Alternative[] {
  return Object.entries(r.altScores)
    .sort((a, b) => b[1] - a[1])
    .filter(([, p]) => p > threshold)
    // one measure against the others is written once for each measure: `against:0`, `against:1`, ...
    .flatMap(([name, score]): [string, number][] =>
      name === "against" ? pairColumns(r).map((_, k) => [`against:${k}`, score]) : [[name, score]],
    )
    .map(([name, score]) => {
      // The spec is written when it is first read: another placement runs
      // the networks again, and only for a chart that is looked at.
      let spec: Spec | undefined;
      return {
        name,
        score,
        get spec() {
          if (!spec) {
            spec = alternativeSpec(r, name);
            paint(spec, r.colorScale === "two hues"); // the same palette as the chart it stands beside
            dress(spec);
          }
          return spec;
        },
      };
    });
}
