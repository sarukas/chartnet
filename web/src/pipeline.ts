// Table -> type network -> chart network -> Vega-Lite spec. A port of
// python/pipeline.py. The two networks make every decision; the code here
// is plumbing: once the networks have decided, it writes their tokens
// into a spec with the data of the columns that the attention points at.
import * as chartNet from "./net/chartNet";
import type { InputInfo } from "./net/inputNet";
import { argmax } from "./net/layers";
import * as typeNet from "./net/typeNet";
import type { Grid } from "./net/typeNet";

export type { Grid, InputInfo };
export { cleanRecords, cleanText } from "./net/inputNet";
export type { Table } from "./net/inputNet";
export type Spec = Record<string, any>;

/** Raised where the networks leave nothing to draw. */
export class NoChart extends Error {}

const MONTHS = ["jan", "feb", "mar", "apr", "may", "jun", "jul", "aug", "sep", "oct", "nov", "dec"];
const SCHEMA = { $schema: "https://vega.github.io/schema/vega-lite/v5.json" };

// ---- formatting values for Vega (after the networks have decided) --------
const parseNumber = typeNet.numberValue; // the network's own reader: one reading of every number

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
  const hasHeader = rd.pHeader[0] > 0.5;
  const names = grid[0].map((t, i) => (hasHeader && t ? t : `column ${i + 1}`));
  // A unit that the input network took off the numbers goes into the title of its column.
  const lineUnits = (k === 1 ? info?.rowUnits : info?.columnUnits) ?? [];
  const units = names.map((_, i) => lineUnits[i] ?? "");
  const titles = names.map((name, i) =>
    units[i] && !name.toLowerCase().includes(units[i].toLowerCase()) ? `${name} (${units[i]})` : name,
  );
  if (hasHeader) grid = grid.slice(1);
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
const COLOUR_TYPE: Record<string, string> = { categorical: "nominal", ordinal: "ordinal" };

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
  if (r.facet2 === "column") enc.column = { type: "nominal" };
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
const saidOf = (r: Recommendation) => (r.aggregate === "mean" ? `${r.aggregate} of ` : "");

/** The spec that renders, with a hover: every mark says its values. */
export function fullSpec(r: Recommendation): Spec {
  const spec = writtenSpec(r);
  spec.config = { ...spec.config, mark: { tooltip: true } };
  return spec;
}

function writtenSpec(r: Recommendation): Spec {
  if (!r.measures.length) throw new NoChart("the network found no measure column, so there is nothing to draw");
  const names = r.titles;
  const first = r.measures[0];
  const sm = r.scatterMeasures;
  if (r.mark === "rect") {
    // a cross table: the heatmap of its bars, both axes in the order of the table
    const spec = alternativeSpec(r, "heatmap");
    const enc = spec.encoding;
    enc.y.sort = null;
    // Each cell says its value; the colours are kept light enough to read it.
    const { color: colour, ...rest } = enc;
    spec.encoding = rest;
    if (!colour.scale?.range) colour.scale = { ...colour.scale, range: ["#f7fbff", "#6baed6"] };
    delete spec.mark;
    spec.layer = [
      { mark: "rect", encoding: { color: colour } },
      { mark: { type: "text", fontSize: 10 }, encoding: { text: { field: "value", type: "quantitative", format: ".3~g" } } },
    ];
    spec.width = { step: 48 };
    spec.height = { step: 26 };
    return { ...SCHEMA, ...spec };
  }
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
  if (r.bin === "binned") enc[r.channel].bin = true; // a histogram: the numbers in bins
  const measureChannel = r.channel === "y" ? "x" : "y";
  const m: Spec = (enc[measureChannel] ??= {});
  const shared = new Set(r.together.map((i) => r.units[i])); // measure columns in one unit: it goes on their axis
  const name = !wide ? names[first] : shared.size === 1 && !shared.has("") ? `value (${[...shared][0]})` : "value";
  Object.assign(m, { field: "value", type: "quantitative", title: saidOf(r) + name });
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
  if (r.mark === "line" && !wide && lonePoints(values, ["key", ...extra.map(([field]) => field)]))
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
  for (const row of r.grid) {
    const v: Spec = {};
    for (const [field, i] of cols) v[field] = parseNumber(row[i]);
    for (const [field, , i] of extra) v[field] = row[i];
    if (Object.values(v).every((x) => x !== null && x !== "")) values.push(v);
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
    if (channel === "row") enc[channel].sort = { ...ROW_SORT, field: "y" };
  }
  if (label !== null)
    enc.tooltip = [{ field: "label", title: names[label] }, ...cols.map(([f, i]) => ({ field: f, title: names[i], ...agg }))];
  const faceted = "row" in enc || "column" in enc;
  return {
    data: { values },
    mark: { type: "point", filled: true, opacity: 0.7 },
    encoding: enc,
    width: faceted ? 180 : 300,
    height: faceted ? 120 : 220,
  };
}

const TABLE_ROWS = 15;

/** The table itself, as text marks: the first rows of what the networks read. */
export function tableSpec(r: Recommendation): Spec {
  const shown = r.grid.slice(0, TABLE_ROWS);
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
  if (r.grid.length > TABLE_ROWS)
    spec.title = {
      text: `first ${TABLE_ROWS} of ${r.grid.length} rows`,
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

/** The spec of one alternative. Each is the recommended spec with one thing
 *  changed, so that it shows the same columns in the same slots. */
export function alternativeSpec(r: Recommendation, name: string): Spec {
  if (name === "table") return tableSpec(r);
  if (chartNet.PLACEMENTS.includes(name)) {
    // the same table with the columns placed otherwise, decided anew
    const { $schema: _, ...spec } = fullSpec(placed(r, name));
    return spec;
  }
  if (name === "scatter" || name === "bubble") {
    // the measures against each other; the dimension labels the points
    const sm = r.scatterMeasures;
    return scatterSpec(r, sm[0], sm[1], name === "bubble" ? sm[2] ?? null : null, r.di);
  }
  if (r.mark === "rect") r = { ...r, mark: "bar" }; // a matrix is drawn from its bars, and so are its alternatives
  if (name === "stacked") r = { ...r, stack: "stacked" }; // the bars on top of each other
  const { $schema: _, ...spec } = fullSpec(r);
  if (name === "bars" || name === "stacked") return spec;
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
  } else if (name === "area") {
    spec.mark = "area"; // the lines as stacked bands
    withoutTotals(r, spec);
  } else if (name === "heatmap" || name === "grid") {
    // colour moves to the other axis, the measure becomes the colour
    const d = r.channel;
    const m = d === "y" ? "x" : "y";
    const measure = enc[m];
    const colour = enc.color;
    enc[m] = { field: colour.field, type: "nominal", title: colour.title ?? null, sort: null };
    enc.color = { ...measure, type: "quantitative" };
    if (r.measureScale === "diverging") enc.color.scale = { scheme: "redblue", domainMid: 0 }; // two hues that meet at zero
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
    .map(([name, score]) => {
      // The spec is written when it is first read: another placement runs
      // the networks again, and only for a chart that is looked at.
      let spec: Spec | undefined;
      return {
        name,
        score,
        get spec() {
          return (spec ??= alternativeSpec(r, name));
        },
      };
    });
}
