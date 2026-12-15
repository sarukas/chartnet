// The type network: from the raw text of a table to the inputs of the
// chart network, in one forward pass. A line-by-line port of
// python/type_net.py, which explains every unit; the weights come from
// weights.json. Nothing here parses a date or a number.
import { Layer, WEIGHTS, argmax, dot, linear, relu, softmax } from "./layers";

const T = WEIGHTS.type;
const L = T.layers;
const K = T.const;
export const CELL_OUT = T.cellOut;
export const ROLES = T.roles;
export const ORIENTATION = T.orientation;
export const DATE_ORDER = T.dateOrder;

const CH = Object.fromEntries(T.channels.map((c, i) => [c, i]));
const OUT = Object.fromEntries(CELL_OUT.map((c, i) => [c, i]));
const FP_DIM = K.FP_DIM;

export type Grid = string[][];
type Vec = number[];
interface Cell {
  out: Vec; // the values of CELL_OUT
  fp: Vec; // the fingerprint of the text
}

// ---- cell encoder ---------------------------------------------------------
function codePoints(text: string): number[] {
  return Array.from(text, (c) => c.codePointAt(0)!);
}

function fingerprint(points: number[], fold: boolean): Vec {
  const fp = new Array(FP_DIM).fill(0);
  points.forEach((o, t) => {
    const code = o < 128 ? o : 128 + (o % 128);
    const ch = T.fpChar[fold ? T.fold[code] : code];
    const pos = T.fpPos[t % K.FP_POSITIONS];
    for (let d = 0; d < FP_DIM; d++) fp[d] += ch[d] * pos[d];
  });
  return fp;
}

/** Attention to the place memory: 1 for a known place, 0 for any other text. */
function placeBit(points: number[]): number {
  // Names are met whatever their case; codes as written, in capitals: "OK" is Oklahoma, "ok" is a word.
  let sum = 0;
  for (const [memory, fp] of [[T.placeMemory, fingerprint(points, true)], [T.codeMemory, fingerprint(points, false)]] as const) {
    for (const place of memory) {
      let d2 = 0;
      for (let d = 0; d < FP_DIM; d++) d2 += (place[d] - fp[d]) ** 2;
      sum += Math.max(1 - d2, 0);
    }
  }
  return sum;
}

const ZERO = new Array(T.channels.length).fill(0);
const cellCache = new Map<string, Cell>();

/** Runs the cell encoder on one cell: embedding, convolution, pooling, MLP. */
export function encodeCell(raw: string): Cell {
  const text = raw.trim();
  const known = cellCache.get(text);
  if (known) return known;
  const points = codePoints(text);
  const n = points.length;
  // zero padding: 1 before, 10 after
  const x = (k: number) => (k >= 1 && k <= n ? T.charEmb[points[k - 1] < 128 ? points[k - 1] : 0] : ZERO);
  const counts = new Array(10).fill(0);
  for (let k = 1; k <= n; k++) for (let c = 0; c < 10; c++) counts[c] += x(k)[c];
  const conv = T.filters.map((taps, f) => {
    let sum = 0;
    for (let t = 0; t < n; t++) {
      let z = T.filterBias[f];
      for (const [pos, ch, w] of taps) z += w * x(t + pos)[ch];
      sum += Math.max(z, 0);
    }
    return sum;
  });
  const pooled = [...counts, ...linear(T.convPool, conv), placeBit(points)];
  const out = linear(T.C4, relu(L.C3, relu(L.C2, relu(L.C1, pooled))));
  // The fingerprint for comparing cells does not see case or runs of spaces: North, north and NORTH are one value.
  const cell = { out, fp: fingerprint(codePoints(text.split(/\s+/).filter((part) => part).join(" ")), true) };
  if (cellCache.size > 200000) cellCache.clear();
  cellCache.set(text, cell);
  return cell;
}

/** Weighted mean of the cell vectors of a line. Returns the total weight
 *  and the fractions of the cell outputs after `nonempty`. */
function pool(cells: Vec[], weights?: Vec): [number, Vec] {
  const f = new Array(CELL_OUT.length - 1).fill(0);
  let total = 0;
  cells.forEach((cell, i) => {
    const w = cell[0] * (weights ? weights[i] : 1);
    total += w;
    for (let k = 0; k < f.length; k++) f[k] += w * cell[k + 1];
  });
  const by = Math.max(total, 1);
  return [total, f.map((v) => v / by)];
}

// ---- distinct values: equality attention ---------------------------------
/** Every cell attends to the cells before it with relu(1 - squared distance):
 *  1 for the same text, 0 for any other. The weighted sum of the cells that
 *  find no earlier match is the number of distinct values. */
export function countDistinct(fpAll: Vec[], weightsAll: Vec): number {
  const n = Math.min(fpAll.length, K.MAX_ROWS);
  const dims = n ? fpAll[0].length : 0;
  const sq = new Array(n);
  const length = new Array(n);
  for (let i = 0; i < n; i++) {
    sq[i] = dot(fpAll[i], fpAll[i]);
    length[i] = Math.sqrt(sq[i]);
  }
  let count = 0;
  for (let i = 0; i < n; i++) {
    if (weightsAll[i] === 0) continue;
    const a = fpAll[i];
    let seen = 0;
    for (let j = 0; j < i; j++) {
      if (weightsAll[j] === 0) continue;
      // Two fingerprints whose lengths differ by 1 or more are at least that far apart: no match, and no need to work it out.
      const apart = length[i] - length[j];
      if (apart >= 1 || apart <= -1) continue;
      const b = fpAll[j];
      let ab = 0;
      for (let d = 0; d < dims; d++) ab += a[d] * b[d];
      const match = 1 - (sq[i] + sq[j] - 2 * ab);
      if (match > 0) seen += match * weightsAll[j];
    }
    count += weightsAll[i] * Math.max(1 - seen, 0);
  }
  return count;
}

// ---- number reader --------------------------------------------------------
/** A gated recurrent cell that reads a number one character at a time. */
function readNumber(raw: string): number {
  let whole = 0;
  let fraction = 0;
  let after = 0;
  let worth = 1;
  for (const o of codePoints(raw.trim())) {
    const e = T.charEmb[o < 128 ? o : 0];
    const value = e[CH.value];
    const digit = e[CH.digit];
    whole = whole * (1 + 9 * digit * (1 - after)) + value * (1 - after);
    worth = worth * (1 - 0.9 * digit * after);
    fraction = fraction + value * after * worth;
    after = Math.max(after, e[CH.dot]);
  }
  return whole + fraction;
}

/** The value of one cell, or null if the cell encoder does not call it a
 *  number. The spec writer takes its numbers from here. */
export function numberValue(text: string): number | null {
  const { out } = encodeCell(text);
  if (out[OUT.number] < 0.5) return null;
  return readNumber(text) * (1 - 2 * Math.round(out[OUT.negative]));
}

/** Seconds since 1970 if the cell encoder calls the cell a timestamp, else
 *  null. The number reader reads the digits; the cell encoder says whether
 *  they count seconds, or thousandths, millionths or billionths. */
export function epochSeconds(text: string): number | null {
  const { out } = encodeCell(text);
  const units = [out[OUT.epoch_s], out[OUT.epoch_ms] * 1e-3, out[OUT.epoch_us] * 1e-6, out[OUT.epoch_ns] * 1e-9];
  const found = out[OUT.epoch_s] + out[OUT.epoch_ms] + out[OUT.epoch_us] + out[OUT.epoch_ns];
  return found > 0.5 ? readNumber(text) * units.reduce((a, b) => a + b, 0) : null;
}

// ---- neighbour attention: spacing and smoothness ---------------------------
function layerNorm(v: Vec, w: Vec): Vec {
  let total = 0;
  let mean = 0;
  for (let i = 0; i < v.length; i++) {
    total += w[i];
    mean += w[i] * v[i];
  }
  const n = Math.max(total, 1);
  mean /= n;
  let spread = 0;
  for (let i = 0; i < v.length; i++) spread += w[i] * (v[i] - mean) ** 2;
  const by = Math.sqrt(Math.max(spread / n, 1e-12));
  return v.map((x) => (x - mean) / by);
}

/** Every row that counts attends to the row with the next larger value.
 *  Returns, per row, what the attention reads from `read`, or null where
 *  there is no larger value. */
function attendNext(zx: Vec, w: Vec, read: Vec): (number | null)[] {
  const n = zx.length;
  const out: (number | null)[] = new Array(n).fill(null);
  for (let i = 0; i < n; i++) {
    let nearest = Infinity;
    for (let j = 0; j < n; j++) {
      const gap = zx[j] - zx[i];
      if (gap > 1e-9 && w[j] > 0.5 && gap < nearest) nearest = gap;
    }
    if (nearest === Infinity) continue;
    let sum = 0;
    let got = 0;
    for (let j = 0; j < n; j++) {
      const gap = zx[j] - zx[i];
      if (gap > 1e-9 && w[j] > 0.5) {
        const a = Math.exp(-K.NEXT_SHARP * (gap - nearest));
        sum += a;
        got += a * read[j];
      }
    }
    out[i] = got / sum;
  }
  return out;
}

/** How far y jumps between neighbouring values of x: the mean jump. Many
 *  rows per value of x are read as their mean. */
function roughness(xAll: Vec, yAll: Vec, wAll: Vec): number {
  const x = xAll.slice(0, K.MAX_ROWS);
  const y = yAll.slice(0, K.MAX_ROWS);
  const w = wAll.slice(0, K.MAX_ROWS);
  if (w.reduce((a, b) => a + b, 0) < 3) return 0;
  const zx = layerNorm(x, w);
  // rows with the same x attend to each other and take the mean of their y
  const sums = new Map<number, [number, number]>();
  zx.forEach((v, i) => {
    const s = sums.get(v) ?? [0, 0];
    s[0] += w[i] * y[i];
    s[1] += w[i];
    sums.set(v, s);
  });
  const zy = layerNorm(
    zx.map((v) => sums.get(v)![0] / Math.max(sums.get(v)![1], 1)),
    w,
  );
  const next = attendNext(zx, w, zy);
  let jumps = 0;
  let counted = 0;
  next.forEach((v, i) => {
    if (v === null) return;
    counted += w[i];
    jumps += w[i] * Math.abs(zy[i] - v);
  });
  return jumps / Math.max(counted, 1);
}

/** How evenly the values of a column are spaced: the share of steps that
 *  equal the smallest step. */
function evenSpacing(xAll: Vec, wAll: Vec): number {
  const x = xAll.slice(0, K.MAX_ROWS);
  const w = wAll.slice(0, K.MAX_ROWS);
  if (w.reduce((a, b) => a + b, 0) < 2) return 0;
  const zx = layerNorm(x, w);
  const next = attendNext(zx, w, zx);
  let counted = 0;
  let smallest = Infinity;
  const steps: [number, number][] = [];
  next.forEach((v, i) => {
    if (v === null) return;
    counted += w[i];
    const step = v - zx[i];
    steps.push([w[i], step]);
    if (w[i] > 0.5 && step < smallest) smallest = step;
  });
  if (counted < 1) return 0;
  let even = 0;
  for (const [weight, step] of steps) even += weight * Math.max(1 - K.EVEN_K * Math.abs(step / smallest - 1), 0);
  return even / counted;
}

// ---- orientation and header ------------------------------------------------
type Cells = Vec[][]; // [rows][columns] of cell outputs
type Prints = Vec[][]; // [rows][columns] of fingerprints

const column = <X>(m: X[][], c: number, from = 0): X[] => m.slice(from).map((row) => row[c]);
const turn = <X>(m: X[][]): X[][] => (m.length ? m[0].map((_, c) => m.map((row) => row[c])) : []);

function purity(cells: Cells, skip: number): number {
  const n = cells[0].length;
  let sum = 0;
  for (let c = 0; c < n; c++) {
    const [count, f] = pool(column(cells, c, skip));
    sum += relu(L.PURE, relu(L.PURITY, [count, f[0], f[1]]))[0];
  }
  return n ? sum / n : 0;
}

function dateAxis(cells: Cells): number {
  const [, f] = pool(column(cells, 0, 1));
  return f[1] + f[2];
}

function orientation(cells: Cells, turned: Cells): number[] {
  const z =
    K.W_BODY * (purity(cells, 1) - purity(turned, 1)) +
    K.W_WHOLE * (purity(cells, 0) - purity(turned, 0)) +
    K.W_DATES * (dateAxis(cells) - dateAxis(turned)) +
    K.B_TALL;
  return softmax([z, -z]);
}

function header(cells: Cells): number[] {
  let against = 0;
  for (let c = 0; c < cells[0].length; c++) {
    const [, f] = pool(column(cells, c, 1));
    const first = cells[0][c];
    against = Math.max(against, relu(L.HEAD2, relu(L.HEAD1, [first[1], first[2], first[3], f[0], f[1], f[2]]))[0]);
  }
  const rows2 = relu(L.ROWS2, [cells.length]);
  const z = K.G * (rows2[0] - rows2[1] - against) - K.G / 2;
  return softmax([z, -z]);
}

// ---- column roles ------------------------------------------------------------
type Acts = Record<string, number>;
const named = (layer: Layer, values: Vec): Acts => Object.fromEntries(layer.names.map((name, i) => [name, values[i]]));

function columnRole(cells: Vec[], fp: Vec[], weights: Vec, grid: number) {
  const [rows, f] = pool(cells, weights);
  const distinct = countDistinct(
    fp,
    cells.map((cell, i) => cell[0] * weights[i]),
  );
  // years by the column: candidate years that lie on an even grid are a time axis
  const oldDates = relu(L.YEARS2, relu(L.YEARS1, [f[1] + f[2] + f[OUT.old - 1], grid]))[0];
  const h = relu(L.R2, relu(L.R1, [f[0], f[1], f[2], f[3], distinct, grid, oldDates, f[OUT.length - 1]]));
  return {
    p: softmax(linear(T.roleW, h)),
    acts: named(L.R2, h),
    rows,
    distinct,
    ordered: f[4] + f[5],
    negative: f[6],
    dateOrder: softmax(linear(T.orderW, relu(L.ORDER1, [f[7], f[8], f[9]]), T.orderB)),
  };
}

// ---- relations and slots -------------------------------------------------------
const attend = (scores: Vec, none: number): Vec => softmax([...scores, none].map((s) => K.SHARP * s));

// A position is read from the header, as a place is read from a lexicon.
const LATITUDE = ["lat", "latitude"];
const LONGITUDE = ["lon", "long", "lng", "longitude"];
/** 1 if the letters of a header end in one of the words. */
/** The share of the rows that lie on land: each row looks its cell up in the grid. */
function onLand(lat: Vec, lon: Vec, w: Vec): number {
  let on = 0;
  let all = 0;
  lat.forEach((y, i) => {
    const row = Math.min(Math.max(Math.floor((y + 90) / K.LAND_STEP), 0), T.land.length - 1);
    const cell = Math.min(Math.max(Math.floor((lon[i] + 180) / K.LAND_STEP), 0), T.land[0].length - 1);
    on += w[i] * Number(T.land[row][cell]);
    all += w[i];
  });
  return on / Math.max(all, 1);
}

function coordinate(text: string, words: string[]): number {
  const letters = [...text.toLowerCase()].filter((ch) => /\p{L}/u.test(ch)).join("");
  return words.some((w) => letters.endsWith(w)) ? 1 : 0;
}

export interface Reading {
  pHeader: number[];
  pRoles: number[][];
  measureW: number[];
  measured: number[]; // the measures before a spread reading took them off: for the roles
  spread: boolean; // the measure is on the axis, in bins, a panel per group
  place: [number, number] | null; // the columns of latitude and longitude
  across: number; // 1 for a cross table written wide: the titles of the measures are the names of the rows
  groups: number[][]; // the measures in groups that share an axis each
  total: number[]; // 1 for a measure that is the sum of others
  aside: number[]; // 1 for a code: a number that is a key or an attribute, not a measure
  candidates: Record<string, number | null>; // the column each other placement would move
  inputs: number[];
  rough: number;
  dateOrder: number[][];
  measureSlots: number[][];
  dim: number[];
  colour: number[];
  facet1: number[];
  facet2: number[];
}

/** Reads the table as it lies: header, roles, relations, slots, and the
 *  inputs of the chart network. Nothing is cut: the header is a soft mask
 *  on row 0. */
/** The probability of the runner-up of a slot, from the two scores: a
 *  softmax over the pair at a low sharpness. It is at most 50%. */
const tie = (margin: number): number => 1 / (1 + Math.exp(K.TIE * Math.max(margin, 0)));

export const AXIS_PLACEMENTS = ["axis", "axis2", "axis3"];
export const COLOUR_PLACEMENTS = ["colour", "colour2"];
export type Placement = string | null;

/** What a column explains of a measure: the share of its variance that
 *  lies between the values of the column. Equality attention gives every
 *  row the mean of the rows with the same value; the share is adjusted for
 *  the number of values. */
function explains(fpAll: Vec[], vAll: Vec, wAll: Vec, distinct: number): number {
  const m = Math.min(fpAll.length, K.MAX_ROWS);
  const rows: number[] = [];
  for (let i = 0; i < m; i++) if (wAll[i] !== 0) rows.push(i);
  const total = rows.reduce((a, i) => a + wAll[i], 0);
  if (total < 3) return 0;
  const centre = rows.reduce((a, i) => a + wAll[i] * vAll[i], 0) / total;
  const spread = rows.reduce((a, i) => a + wAll[i] * (vAll[i] - centre) ** 2, 0);
  if (spread <= 1e-12) return 0;
  const sq = rows.map((i) => fpAll[i].reduce((a, x) => a + x * x, 0));
  let within = 0;
  rows.forEach((i, a) => {
    let sum = 0;
    let weight = 0;
    const fi = fpAll[i];
    rows.forEach((j, b) => {
      const fj = fpAll[j];
      let dot = 0;
      for (let d = 0; d < FP_DIM; d++) dot += fi[d] * fj[d];
      const same = 1 - (sq[a] + sq[b] - 2 * dot);
      if (same > 0) {
        sum += same * wAll[j] * vAll[j];
        weight += same * wAll[j];
      }
    });
    within += wAll[i] * (vAll[i] - sum / Math.max(weight, 1e-9)) ** 2;
  });
  return Math.max(1 - ((within / spread) * (total - 1)) / Math.max(total - distinct, 1), 0);
}

function read(grid: Grid, cells: Cells, fp: Prints, placement: Placement = null): Reading {
  const nRows = cells.length;
  const n = cells[0].length;
  const cols = [...Array(n).keys()];
  const rowsI = [...Array(nRows).keys()];
  const pHeader = header(cells);
  const weights = new Array(nRows).fill(1);
  weights[0] = 1 - pHeader[0];
  const rowsTotal = weights.reduce((a, b) => a + b, 0);
  const here = cells.map((row, i) => row.map((cell) => cell[0] * weights[i]));
  const isNumber = cells.map((row) => row.map((cell) => cell[OUT.number]));
  const values = grid.map((row, i) =>
    row.map((t, c) => readNumber(t) * cells[i][c][OUT.number] * (1 - 2 * cells[i][c][OUT.negative])),
  );

  const col = cols.map((c) => {
    const spacing = evenSpacing(
      column(values, c),
      rowsI.map((i) => weights[i] * isNumber[i][c]),
    );
    return columnRole(column(cells, c), column(fp, c), weights, spacing);
  });
  const rows = col.map((x) => x.rows);
  const distinct = col.map((x) => x.distinct);
  const ordered = col.map((x) => x.ordered);
  const acts = col.map((x) => x.acts);
  const categorical = acts.map((a) => a.text + a.geo);
  // What can stand to the dimension as names do: text, places, dates of a few values.
  const label = acts.map((a) => a.text + a.geo + a.date_label - a.prose);
  // A code: whole numbers, each value at least twice. See how it lies to the dimension below.
  const code = cols.map((c) => {
    let whole = 0;
    for (const i of rowsI) whole += weights[i] * cells[i][c][OUT.whole];
    return relu(L.CODE2, relu(L.CODE1, [acts[c].number, whole / Math.max(rows[c], 1), distinct[c], rows[c]]))[0];
  });
  // Numbers with a zero in front are codes: not a measure.
  const led = cols.map((c) => {
    let some = 0;
    for (const i of rowsI) some += weights[i] * isNumber[i][c] * cells[i][c][OUT.led];
    return relu(L.LED2, relu(L.LED1, [acts[c].number, some / Math.max(rows[c], 1)]))[0];
  });
  const position = cols.map((c) => (K.POSITION * c) / Math.max(n, 1));
  /** What an attention over the columns reads from a value per column. */
  const over = (attention: Vec, perColumn: Vec) => cols.reduce((s, c) => s + attention[c] * perColumn[c], 0);
  /** The fingerprint that an attention gathers for each row. */
  const gather = (attention: Vec): Vec[] =>
    fp.map((row) => {
      const out = new Array(FP_DIM).fill(0);
      for (let c = 0; c < n; c++) {
        if (attention[c] === 0) continue;
        for (let d = 0; d < FP_DIM; d++) out[d] += row[c][d] * attention[c];
      }
      return out;
    });
  const present = (attention: Vec): Vec => rowsI.map((i) => over(attention, here[i]) + attention[n] * weights[i]);

  // Is a scale a running number? The first other number is read along it:
  // if it jumps, and a column of names says what each row is, the scale is
  // an identifier, and neither the dimension nor a measure.
  // A column that has a name for most rows, namesBeside several numbers, names
  // the rows: it is the dimension, whatever else the table holds.
  const numbers = acts.reduce((s, a) => s + a.number, 0);
  const m = relu(L.MULTI, [numbers]);
  const multi = m[0] - m[1];
  const names = cols.map((c) => relu(L.NAMED, relu(L.NAMES, [acts[c].text + acts[c].geo - acts[c].prose, distinct[c], rows[c], multi]))[0]);
  const rowsNamed = Math.max(0, ...names);
  // the same without asking for a second number: a crowded key is one also where it is the only number
  const namesBeside = Math.max(0, ...cols.map((c) => relu(L.NAMED, relu(L.NAMES, [acts[c].text + acts[c].geo - acts[c].prose, distinct[c], rows[c], 1]))[0]));
  const jumpsAt = (rough: number): number => {
    const j = relu(L.CLOUD1, [rough]);
    return j[0] - j[1];
  };
  const identifier = cols.map((c) => {
    if (acts[c].number * namesBeside < 0.5) return 0; // for speed: the gates below would be shut
    const u = relu(L.UNIQUE, [distinct[c], rows[c]]);
    // A number handed out: whole, one of its own in every row, though so many in so narrow a range should have met.
    let low = Infinity;
    let high = -Infinity;
    let wholeShare = 0;
    for (const i of rowsI) {
      wholeShare += weights[i] * cells[i][c][OUT.whole];
      if (weights[i] * isNumber[i][c] <= 0) continue;
      low = Math.min(low, values[i][c]);
      high = Math.max(high, values[i][c]);
    }
    const span = high >= low ? high - low + 1 : 1;
    const crowded = (followed: number): number =>
      relu(L.HANDED_OUT, relu(L.CROWDED, [acts[c].number, wholeShare / Math.max(rows[c], 1), u[0] - u[1], namesBeside, rows[c] ** 2 / (2 * span), followed]))[0];
    const other = cols.find((b) => b !== c && acts[b].number > 0.5);
    let handed = crowded(0);
    if (other === undefined) return handed;
    // A rank is unique and crowded too, but the other numbers follow it: an id says nothing about them.
    if (handed > 0.5)
      handed = crowded(
        1 -
          jumpsAt(
            roughness(
              values.map((row) => row[c]),
              values.map((row) => row[other]),
              rowsI.map((i) => weights[i] * isNumber[i][c] * isNumber[i][other]),
            ),
          ),
      );
    // A key: whole numbers, one of its own in every row, rising down the table.
    let steps = 0;
    let up = 0;
    let one = 0;
    let whole = 0;
    let first = 9;
    let seen = false;
    for (const i of rowsI) {
      whole += weights[i] * cells[i][c][OUT.whole];
      if (!seen && weights[i] * isNumber[i][c] > 0) {
        first = Math.abs(values[i][c]);
        seen = true;
      }
      if (i === 0) continue;
      const step = weights[i] * isNumber[i][c] * weights[i - 1] * isNumber[i - 1][c];
      steps += step;
      if (values[i][c] > values[i - 1][c]) up += step;
      if (values[i][c] - values[i - 1][c] === 1) one += step;
    }
    const rising = up / Math.max(steps, 1);
    // A row number: from 0 or 1, up by exactly 1 in every row.
    const counts = Math.max(handed, relu(L.ROW_NUMBER2, relu(L.ROW_NUMBER, [acts[c].number, one / Math.max(steps, 1), first, rowsNamed]))[0]);
    if (acts[c].scale < 0.5 && (u[0] - u[1]) * rising < 0.5) return counts;
    const jumps = jumpsAt(
      roughness(
        values.map((row) => row[c]),
        values.map((row) => row[other]),
        rowsI.map((i) => weights[i] * isNumber[i][c] * isNumber[i][other]),
      ),
    );
    const key = relu(L.KEY_NUMBER, relu(L.KEYED, [acts[c].number, whole / Math.max(rows[c], 1), u[0] - u[1], rising, rowsNamed, jumps]))[0];
    return Math.max(counts, key, relu(L.IDENT, [acts[c].scale, jumps, rowsNamed, u[0] - u[1]])[0]);
  });

  // A stamp: a date of which every name has one, though the name has several rows.
  const stamp = cols.map((d) => {
    let most = 0;
    for (const c of cols) {
      const names = label[c] - acts[c].date_label;
      if (c === d || acts[d].date * names < 0.5) continue;
      const pairs = countDistinct(
        rowsI.map((i) => [...fp[i][c], ...fp[i][d]]),
        rowsI.map((i) => Math.max(here[i][d] + here[i][c] - 1, 0)),
      );
      most = Math.max(most, relu(L.STAMP2, relu(L.STAMP1, [acts[d].date, names, rows[c], distinct[c], pairs, distinct[d]]))[0]);
    }
    return most;
  });

  // The dimension, and its runner-up: the same attention, pushed off the
  // column that won. Another placement puts the runner-up on the axis.
  const any = relu(L.ANY, [acts.reduce((s, a) => s + a.text + a.geo, 0)]);
  const labelled = any[0] - any[1];
  const dimScore = acts.map(
    (a, c) =>
      relu(L.SLOT1, [
        a.date,
        a.geo,
        a.text,
        a.number,
        a.scale,
        a.detail,
        multi,
        a.date_label,
        a.long_date,
        relu(L.LONE, [a.scale, a.wide, labelled, multi])[0], // a scale of many values, alone among names: it is measured
        a.prose, // sentences: a poor axis
        stamp[c], // a date that only describes the names
      ]).reduce((x, y) => x + y, 0) -
      position[c] +
      K.NAMES_GAIN * names[c],
  );
  const best = attend(dimScore, K.NONE_DIMENSION);
  const runners: number[][] = [];
  const taken = best.slice(0, n);
  for (let k = 0; k < K.RUNNERS; k++) {
    const runner = attend(
      dimScore.map((v, c) => v - 5 * taken[c]),
      K.NONE_DIMENSION,
    );
    runners.push(runner);
    cols.forEach((c) => (taken[c] += runner[c]));
  }
  let dim = placement !== null && AXIS_PLACEMENTS.includes(placement) ? runners[AXIS_PLACEMENTS.indexOf(placement)] : best;

  // How every column lies to the dimension: distinct pairs by equality
  // attention on the joined fingerprints, then the relation layers.
  const axisFp = gather(dim);
  const axisHere = rowsI.map((i) => over(dim, here[i]));
  const axisDistinct = over(dim, distinct);
  const axisCategorical = over(dim, label);
  const axisRows = over(dim, rows);
  const aside: number[] = [];
  const relations = cols.map((c) => {
    const both = rowsI.map((i) => Math.max(axisHere[i] + here[i][c] - 1, 0));
    const pairs = countDistinct(
      rowsI.map((i) => [...axisFp[i], ...fp[i][c]]),
      both,
    );
    // A code that is crossed with the dimension, or an attribute of it, is set aside: no measure.
    const full = pairs / Math.max(axisDistinct * distinct[c], 1);
    aside.push(Math.max(...relu(L.ASIDE2, relu(L.ASIDE1, [code[c], full, pairs, axisDistinct, axisRows, dim[c]])), led[c] * (1 - dim[c])));
    // A column that holds the very names of the dimension stands across it, as in a cross table:
    // like a column with an order it can be the colour beyond ten values, since it will be a second axis.
    let mirror = 0;
    if (Math.abs(distinct[c] - axisDistinct) < 0.5 && distinct[c] <= WEIGHTS.limits.MAX_FACET_ROWS && label[c] * axisCategorical > 0.5) {
      const union = countDistinct([...axisFp, ...column(fp, c)], [...axisHere, ...rowsI.map((i) => here[i][c])]);
      mirror = Math.min(relu(L.SQUARE, [union, axisDistinct, distinct[c]])[0], 1) * (1 - dim[c]);
    }
    const x = [pairs, axisDistinct, distinct[c], label[c] + aside[c], axisCategorical, dim[c], Math.min(ordered[c] + mirror, 1), full];
    return named(L.REL3, relu(L.REL3, relu(L.REL2, relu(L.REL1, x))));
  });
  const rel = (key: string) => relations.map((a) => a[key]);

  // Colour: the crossed column with the fewest values, 2 to 10.
  const colour1 = attend(
    cols.map((c) => 3 * relations[c].colour_crossed - 9 * relations[c].colour_size - position[c]),
    K.NONE_OTHER,
  );
  // First facet: the nearest parent level, else the crossed column with the most values.
  let facet1 = attend(
    cols.map(
      (c) =>
        5 * relations[c].facet_parent +
        3 * relations[c].facet_crossed +
        1.2 * relations[c].facet_size -
        5 * colour1[c] -
        position[c],
    ),
    K.NONE_OTHER,
  );
  // Second facet: another crossed column, of at most 4 values, for the columns.
  let facet2 = attend(
    cols.map((c) => 3 * relations[c].facet2 - 5 * colour1[c] - 5 * facet1[c] - position[c]),
    K.NONE_OTHER,
  );
  // Colour, if still free: a further parent level, such as the region of a city.
  const colour2 = attend(
    cols.map((c) => 3 * relations[c].colour_parent - 5 * facet1[c] - 5 * (1 - colour1[n]) - position[c]),
    K.NONE_OTHER,
  );
  let colour = colour1.map((v, i) => v + colour2[i]);
  colour[n] = colour1[n] + colour2[n] - 1;
  // A runner-up that has one value for each value of the dimension, and
  // the other way round, is the same axis under other labels: no candidate.
  const axisCandidates = runners.map((a) => ({
    column: a,
    margin: over(best, dimScore) - over(a, dimScore),
    open: (1 - best[n]) * (1 - a[n]) * (1 - over(a, rel("one_to_one"))),
  }));
  // How good a colour would a facet be? As good as the column that has the
  // colour, or as leaving the colour empty, is a tie.
  const asColour = [
    ...cols.map((c) => 3 * Math.max(relations[c].colour_crossed, relations[c].colour_parent) - 9 * relations[c].colour_size - position[c]),
    K.NONE_OTHER,
  ];
  const colourScore = colour.reduce((t, v, i) => t + v * asColour[i], 0);
  const colourCandidates = [facet1, facet2].map((f) => ({ column: f, margin: colourScore - over(f, asColour), open: 1 - f[n] }));
  if (placement === "colour") [colour, facet1] = [facet1, colour];
  if (placement === "colour2") [colour, facet2] = [facet2, colour];

  // A measure that repeats an earlier column cell for cell is not a second
  // measure: equality attention compares the two cells of every row.
  const same = cols.map((c) => {
    const total = Math.max(rowsI.reduce((a, i) => a + here[i][c], 0), 1);
    let best = 0;
    for (let b = 0; b < c; b++) {
      let sum = 0;
      for (const i of rowsI) {
        let d2 = 0;
        for (let d = 0; d < FP_DIM; d++) d2 += (fp[i][c][d] - fp[i][b][d]) ** 2;
        sum += here[i][c] * Math.max(1 - d2, 0);
      }
      best = Math.max(best, sum / total);
    }
    return best;
  });
  const measureRaw = cols.map((c) => Math.max(acts[c].number - dim[c] - identifier[c] - aside[c], 0));
  const onShow = cols.map((c) => Math.min(measureRaw[c] + same[c], 1)); // a measure, or a column that repeats one
  let measureW = cols.map((c) => relu(L.OWN, relu(L.COPY, [same[c], measureRaw[c]]))[0]);
  let measureTotal = measureW.reduce((a, b) => a + b, 0);
  const measured = measureW;

  // Mean or spread? One measure, a few groups and many rows in each: the
  // spread within each group is the other reading, and from 16 rows a group
  // it is the one the network gives. The placement "spread" asks for the other.
  let spreadTie = 0;
  let asSpread = false;
  let spreadColumn: number | null = null;
  let nested = cols.map((c) => relations[c].parent);
  if (placement === null || placement === "spread") {
    const firstMeasure = attend(
      cols.map((c) => measureW[c] - position[c]),
      0.5,
    );
    const groupsN = over(dim, distinct);
    const pSpread = relu(
      L.SPREAD2,
      relu(L.SPREAD1, [
        measureTotal,
        over(dim, label),
        groupsN,
        over(dim, rows) / Math.max(groupsN, 1),
        over(firstMeasure, distinct),
        3 - colour[n] - facet1[n] - facet2[n],
      ]),
    )[0];
    asSpread = pSpread > 0.5 !== (placement === "spread");
    spreadTie = pSpread > 0.5 ? Math.max(1 - pSpread, K.SECOND) : pSpread;
    spreadColumn = spreadTie >= 0.01 && argmax(firstMeasure) < n ? argmax(firstMeasure) : null;
    if (asSpread) {
      // The measure takes the axis, the groups become the panels, and the rows are counted.
      const none = [...cols.map(() => 0), 1];
      dim = firstMeasure;
      colour = none;
      facet1 = best;
      facet2 = none;
      measureW = cols.map(() => 0);
      measureTotal = 0;
      nested = cols.map(() => 0);
      for (const c of [...axisCandidates, ...colourCandidates]) c.open = 0;
    }
  }

  // Rows per mark: the slots gather the fingerprints of their columns for
  // each row, and the equality attention counts the distinct keys.
  const keys = [dim, colour, facet1, facet2];
  const keyParts = keys.map(gather);
  const keyHere = keys.map(present);
  const keyFp = rowsI.map((i) => keyParts.flatMap((part) => part[i]));
  const keyW = rowsI.map((i) => relu(L.KEY, keyHere.map((p) => p[i]))[0]);
  const keyRepeats = keyW.reduce((a, b) => a + b, 0) - countDistinct(keyFp, keyW);

  // Smoothness of the first measure along the dimension.
  const first = attend(
    cols.map((c) => measureW[c] - position[c]),
    0.5,
  );
  // The ties: how likely each runner-up is, against the column that won. A
  // candidate for the axis gains by what it explains of the first measure,
  // and loses by what the winner explains. A measure of the chart is no
  // candidate, and neither is one too far back to reach 5%.
  for (const c of axisCandidates) c.open *= (1 - over(c.column, onShow)) * (c.margin - K.EXPLAINS <= K.FAR ? 1 : 0);
  const firstValues = values.map((row) => over(first, row));
  const told = (a: Vec): number =>
    explains(
      gather(a),
      firstValues,
      rowsI.map((i) => weights[i] * over(first, isNumber[i]) * over(a, here[i])),
      over(a, distinct),
    );
  const toldBest = axisCandidates.some((c) => c.open > 0.5) ? told(best) : 0;
  const axisTies = axisCandidates.map((c) => (c.open > 0.5 ? c.open * tie(c.margin - K.EXPLAINS * (told(c.column) - toldBest)) : 0));
  const colourTies = colourCandidates.map((c) => c.open * tie(c.margin));
  const candidates: Record<string, number | null> = {};
  [...AXIS_PLACEMENTS, ...COLOUR_PLACEMENTS].forEach((name, k) => {
    const c = [...axisCandidates, ...colourCandidates][k];
    const t = [...axisTies, ...colourTies][k];
    candidates[name] = t >= 0.01 && argmax(c.column) < n ? argmax(c.column) : null;
  });
  candidates.spread = spreadColumn;
  const both = rowsI.map((i) => weights[i] * over(dim, isNumber[i]) * over(first, isNumber[i]));
  const rough = roughness(
    values.map((row) => over(dim, row)),
    values.map((row) => over(first, row)),
    both,
  );
  const repeats = cols.map((c) => rows[c] - distinct[c]);
  const cloud = jumpsAt(rough);

  // A cross table: the values of the dimension and the colour in one line
  // have as many distinct values as each column alone.
  const dimFp = gather(dim);
  const colourFp = gather(colour);
  const lineW = [...rowsI.map((i) => over(dim, here[i])), ...rowsI.map((i) => over(colour, here[i]))];
  const square =
    Math.min(relu(L.SQUARE, [countDistinct([...dimFp, ...colourFp], lineW), over(dim, distinct), over(colour, distinct)])[0], 1) *
    (1 - colour[n]);

  // The measures in groups that share an axis each. Min and max pooling give
  // the range of every column. The same layers run once per axis: an
  // attention head picks the first measure that has no axis yet, the
  // measures near it join (all ranges divided by its largest value), and
  // they leave the pool.
  const range = cols.map((c) => {
    let lo = Infinity;
    let hi = -Infinity;
    for (const i of rowsI)
      if (weights[i] * isNumber[i][c] > 0.5) {
        lo = Math.min(lo, values[i][c]);
        hi = Math.max(hi, values[i][c]);
      }
    return lo === Infinity ? [0, 0] : [lo, hi];
  });
  const groups: number[][] = [];
  let free = [...measureW];
  while (Math.max(0, ...free) > 0.5) {
    const lead = attend(
      cols.map((c) => Math.min(Math.max((free[c] - 0.5) * 1e6, 0), 1) - position[c]), // the first column that is more a measure than not
      0.5,
    );
    const lo1 = over(lead, range.map((x) => x[0]));
    const hi1 = over(lead, range.map((x) => x[1]));
    const size = Math.max(Math.abs(lo1), Math.abs(hi1), 1e-12);
    const joins = cols.map(
      (c) =>
        relu(
          L.TOGETHER2,
          relu(L.TOGETHER1, [
            (hi1 - range[c][0]) / size,
            (range[c][1] - lo1) / size,
            Math.max(Math.abs(range[c][0]), Math.abs(range[c][1])) / size,
            free[c],
          ]),
        )[0],
    );
    for (const c of cols) joins[c] = Math.max(joins[c], lead[c]); // the lead is on its own axis
    groups.push(joins);
    free = cols.map((c) => Math.max(free[c] - joins[c] - lead[c], 0));
  }
  const together = Math.max(0, ...groups.map((g) => g.reduce((a, b) => a + b, 0)));
  // How many powers of ten the values span that one colour scale would show,
  // if all of them are above zero: the first measure, or without a colour
  // column the measures that share its place, which are then the colours.
  const groupSizes = groups.map((g) => g.reduce((a, b) => a + b, 0));
  const shown = colour[n] > 0.5 && groups.length ? groups[groupSizes.indexOf(Math.max(...groupSizes))] : first;
  const span: number[] = [];
  for (const i of rowsI) for (const c of cols) if (weights[i] * isNumber[i][c] * shown[c] > 0.5) span.push(values[i][c]);
  const lowest = span.reduce((a, b) => Math.min(a, b), Infinity);
  const highest = span.reduce((a, b) => Math.max(a, b), -Infinity);
  const orders = span.length && lowest > 0 ? Math.log10(highest / lowest) : 0;
  const floor = span.length && lowest > 0 ? lowest / highest : 0;
  // The same span where some value is not above zero: how far the magnitudes of the values lie apart, zeros left out.
  // The largest is set against the size that one value in ten lies below, not against the smallest.
  const magnitudes = span
    .filter((v) => v !== 0)
    .map(Math.abs)
    .sort((a, b) => a - b);
  const reach =
    span.length && lowest <= 0 && magnitudes.length
      ? Math.log10(magnitudes[magnitudes.length - 1] / magnitudes[Math.floor((magnitudes.length - 1) / 10)])
      : 0;
  // How lopsided the first measure is: the mean of its cubed, layer-normalised values.
  const loneW = rowsI.map((i) => (weights[i] * over(first, isNumber[i]) > 0.5 ? weights[i] : 0));
  const loneN = loneW.reduce((a, b) => a + b, 0);
  const loneZ = layerNorm(
    values.map((row) => over(first, row)),
    loneW,
  );
  const skew = loneN >= 8 ? Math.abs(loneZ.reduce((s, z, i) => s + loneW[i] * z ** 3, 0)) / loneN : 0;

  // Do the values add up, or are they ratios? Answered from the numbers.
  const flat = (spread: number) => relu(L.FLAT, [spread])[0];
  const clamp = (v: number) => Math.min(Math.max(v, 0), 1);
  const counted = (i: number, c: number) => weights[i] * isNumber[i][c];
  const whole =
    over(
      measureW,
      cols.map((c) => {
        let a = 0;
        let b = 0;
        for (const i of rowsI) {
          a += weights[i] * cells[i][c][OUT.whole];
          b += counted(i, c);
        }
        return a / Math.max(b, 1);
      }),
    ) / Math.max(measureTotal, 1);
  // Which measures are the total of others: the sum of two other measures,
  // or of all the others, in every row.
  const some = cols.filter((c) => measureW[c] > 0.5).slice(0, K.MAX_SUMS);
  const total = cols.map(() => 0);
  for (const c of some) {
    const others = some.filter((a) => a !== c);
    const tries: number[][] = [];
    others.forEach((a, k) => others.slice(k + 1).forEach((b) => tries.push([a, b])));
    if (others.length > 2) tries.push(others);
    for (const parts of tries) {
      let count = 0;
      let rest = 0;
      let size = 0;
      for (const i of rowsI) {
        if (Math.min(counted(i, c), ...parts.map((p) => counted(i, p))) <= 0.5) continue;
        count++;
        rest = Math.max(rest, Math.abs(parts.reduce((sum, p) => sum + values[i][p], 0) - values[i][c]));
        size = Math.max(size, Math.abs(values[i][c]));
      }
      if (count >= 3) total[c] = Math.max(total[c], flat(rest / Math.max(size, 1e-12)));
    }
  }
  // Shares: the values of every dimension value, or of every row of measure
  // columns, add up to the same total. Equality attention sums the rows of
  // one dimension value.
  const rowsM = rowsI.slice(0, K.MAX_ROWS);
  const match = (a: Vec, b: Vec) => {
    let d2 = 0;
    for (let d = 0; d < FP_DIM; d++) d2 += (a[d] - b[d]) ** 2;
    return Math.max(1 - d2, 0);
  };
  const spread = (t: Vec, w: Vec) => {
    const kept = t.filter((_, i) => w[i] > 0.5);
    if (!kept.length) return 1;
    const lo = kept.reduce((a, b) => Math.min(a, b), Infinity);
    const hi = kept.reduce((a, b) => Math.max(a, b), -Infinity);
    return (hi - lo) / Math.max(Math.abs(lo), Math.abs(hi), 1e-12);
  };
  const v1 = rowsM.map((i) => over(first, values[i]));
  const w1 = rowsM.map((i) => weights[i] * over(first, isNumber[i]) * over(dim, here[i]));
  const perValue = rowsM.map((i) => {
    let sum = 0;
    for (const j of rowsM) if (w1[j] !== 0) sum += match(dimFp[i], dimFp[j]) * w1[j] * v1[j];
    return sum;
  });
  const sizes = groups.map((g) => g.reduce((a, b) => a + b, 0));
  const largest = (groups[sizes.indexOf(Math.max(...sizes))] ?? cols.map(() => 0)).map((g, c) => g * (1 - total[c]));
  const inRow = rowsI.map((i) => Math.min(1, ...cols.filter((c) => largest[c] > 0.5).map((c) => counted(i, c))) * weights[i]);
  const shares = Math.max(
    relu(L.ALL, [flat(spread(perValue, w1)), 1 - colour[n], clamp(over(dim, distinct) - 1)])[0],
    relu(L.ALL, [
      flat(spread(rowsI.map((i) => over(largest, values[i])), inRow)),
      colour[n],
      clamp(largest.reduce((a, b) => a + b, 0) - 1),
    ])[0] * clamp(inRow.reduce((a, b) => a + b, 0) - 1),
  );
  // Ratios: in a cross table, each row finds the row that runs the other
  // way, and the product of the two values is 1.
  const w2 = rowsM.map((i) => w1[i] * over(colour, here[i]));
  let pairs = 0;
  let ones = 0;
  if (square > 0)
    for (const i of rowsM) {
      if (w2[i] === 0) continue;
      let has = 0;
      let partner = 0;
      for (const j of rowsM) {
        if (w2[j] === 0) continue;
        const swapped = match(dimFp[i], colourFp[j]) * match(colourFp[i], dimFp[j]);
        has += swapped * w2[j];
        partner += swapped * w2[j] * v1[j];
      }
      const paired = Math.min(has, 1) * w2[i];
      pairs += paired;
      ones += paired * relu(L.ONE, relu(L.INVERSE, [v1[i] * partner]))[0];
    }
  const reciprocal = (square * ones) / Math.max(pairs, 1);

  const headerLabels = cols.map((c) => Math.min(cells[0][c][OUT.digit] + cells[0][c][OUT.word], 1));
  const beside = (a: Vec): number[] => groups.find((g) => over(a, g) > 0.5) ?? cols.map(() => 0);
  const b1 = beside(first);
  const second = attend(
    cols.map((c) => measureW[c] - 5 * first[c] - K.BESIDE * b1[c] - position[c]),
    0.5,
  );
  const b2 = beside(second);
  const third = attend(
    cols.map((c) => measureW[c] - 5 * first[c] - 5 * second[c] - K.BESIDE * (b1[c] + b2[c]) - position[c]),
    0.5,
  );
  // A span, read on the first two measures in the order of the columns.
  const pair = cols.filter((c) => measureW[c] > 0.5).slice(0, 2);
  let isSpan = 0;
  if (pair.length === 2) {
    let w = 0;
    let notAbove = 0;
    let below = 0;
    for (const i of rowsI) {
      const wi = weights[i] * isNumber[i][pair[0]] * isNumber[i][pair[1]];
      w += wi;
      if (values[i][pair[0]] <= values[i][pair[1]]) notAbove += wi;
      if (values[i][pair[0]] < values[i][pair[1]]) below += wi;
    }
    isSpan = relu(L.SPAN2, relu(L.SPAN1, [measureTotal, notAbove / Math.max(w, 1), below / Math.max(w, 1)]))[0];
  }
  // A position, from the header and the range of the numbers.
  const inside = (c: number, limit: number): number =>
    rowsI.some((i) => weights[i] * isNumber[i][c] > 0 && Math.abs(values[i][c]) > limit) ? 0 : 1;
  const lat = cols.map((c) => pHeader[0] * acts[c].number * coordinate(grid[0][c], LATITUDE) * inside(c, 90));
  const lon = cols.map((c) => pHeader[0] * acts[c].number * coordinate(grid[0][c], LONGITUDE) * inside(c, 180) * (1 - lat[c]));
  let isPlace = relu(L.PLACE, [Math.max(0, ...lat), Math.max(0, ...lon)])[0];
  let place: [number, number] | null = isPlace > 0.5 ? [argmax(lat), argmax(lon)] : null;
  if (place === null) {
    // Or from the numbers alone: two columns side by side, tried both ways round.
    const fine = cols.map((c) => {
      let some = 0;
      let all = 0;
      for (const i of rowsI) {
        const w = weights[i] * isNumber[i][c];
        all += w;
        some += w * cells[i][c][OUT.fine];
      }
      return some / Math.max(all, 1);
    });
    let top = 0;
    for (let a = 0; a + 1 < n; a++) {
      if (Math.min(fine[a], fine[a + 1]) < 0.5) continue; // for speed: the gate below would be shut
      const w = rowsI.map((i) => weights[i] * isNumber[i][a] * isNumber[i][a + 1]);
      [
        [a, a + 1],
        [a + 1, a],
      ].forEach(([la, lo], k) => {
        const land = onLand(column(values, la), column(values, lo), w);
        const found = relu(
          L.PLACED2,
          relu(L.PLACED1, [
            fine[la],
            fine[lo],
            inside(la, 90) * inside(lo, 180),
            land,
            acts[la].number * acts[lo].number,
            fine.filter((f) => f >= 0.5).length,
            over(dim, acts.map((x) => x.date)),
          ]),
        )[0];
        const score = found * (land + K.LAT_FIRST * (1 - k));
        if (score > top) {
          top = score;
          isPlace = found;
          place = found > 0.5 ? [la, lo] : null;
        }
      });
    }
  }

  // An hour of the day in the colour, beside a date on the axis: the two are one moment.
  const hourly = cols.map((c) => {
    let whole = 0;
    let below = 0;
    for (const i of rowsI) {
      whole += weights[i] * cells[i][c][OUT.whole];
      if (weights[i] * isNumber[i][c] > 0 && values[i][c] < 0) below = 1;
    }
    return relu(L.HOUR2, relu(L.HOUR1, [acts[c].number, whole / Math.max(rows[c], 1), inside(c, 24) * (1 - below), distinct[c]]))[0];
  });
  const hours = over(dim, acts.map((a) => a.date)) * over(colour, hourly);

  // A cross table written wide: the titles of the measures are values of the dimension.
  const wide = cols.filter((c) => measureW[c] > 0.5);
  const rowNames = gather(dim).slice(0, K.MAX_ROWS);
  const nameW = rowsI.slice(0, K.MAX_ROWS).map((i) => over(dim, here[i]));
  const titled = wide.reduce((sum, c) => {
    const a = fp[0][c];
    const aa = dot(a, a);
    let found = 0;
    rowNames.forEach((b, i) => {
      if (nameW[i] > 0) found += Math.max(1 - (aa + dot(b, b) - 2 * dot(a, b)), 0) * nameW[i];
    });
    return sum + Math.min(found, 1);
  }, 0);
  const across = relu(L.ACROSS2, relu(L.ACROSS1, [wide.length, titled, over(dim, label), 1 - colour[n], pHeader[0]]))[0];

  const inputs = [
    over(dim, acts.map((a) => a.date)),
    over(dim, acts.map((a) => a.number)),
    over(dim, categorical),
    over(dim, distinct) + dim[n], // no dimension: one group
    over(dim, repeats) + dim[n] * (rowsTotal - 1),
    over(dim, rows) + dim[n] * rowsTotal,
    1 - colour[n],
    over(colour, distinct),
    keyRepeats,
    measureTotal,
    1 - facet1[n],
    over(facet1, distinct),
    over(facet1, nested),
    1 - facet2[n],
    over(dim, ordered),
    over(measureW, col.map((x) => x.negative)), // share of negative cells, over the measures
    over(colour, ordered),
    (pHeader[0] * over(measureW, headerLabels)) / Math.max(measureTotal, 1),
    cloud,
    together, // the most measures that share one axis
    groups.length, // the axes the measures need
    square, // the dimension and the colour hold the same values
    orders, // powers of ten between the smallest and largest value
    whole, // share of the measure cells that are whole numbers
    Math.max(0, ...total), // a measure is the sum of others
    shares, // the values add up to the same total everywhere
    reciprocal, // a cross table of ratios: there times back is 1
    ...axisTies, // how likely each runner-up for the dimension is
    ...colourTies, // how likely the first and the second facet are as the colour
    spreadTie, // how likely the other of mean and spread is
    isSpan, // two measures, the first never above the second
    isPlace, // a latitude and a longitude
    over(dim, acts.map((a) => a.geo)), // the dimension is a place by its name
    floor, // the smallest value of the first measure over its largest
    hours, // the colour is the hour of the day of a date on the axis
    skew, // how lopsided the first measure is
    reach, // powers of ten between the sizes of the values, where some are not above zero
  ];

  // The measures for the axes and the size of a scatter: each attention is
  // pushed off the columns the ones before it took, and leans away from
  // the measures that share an axis with them, which say much the same.
  return {
    pHeader,
    pRoles: col.map((x) => x.p),
    measureW,
    measured,
    spread: asSpread,
    place,
    across,
    candidates,
    groups,
    total,
    aside,
    inputs,
    rough,
    dateOrder: col.map((x) => x.dateOrder),
    measureSlots: [first, second, third],
    dim,
    colour,
    facet1,
    facet2,
  };
}

/** The whole type network. Returns the orientation probabilities and the
 *  two readings of the table: as it lies (tall) and turned (wide). A
 *  reading that would weigh less than 1% in the mixture is not made. */
export function forward(grid: Grid, placement: Placement = null): { pOrientation: number[]; readings: (Reading | null)[] } {
  const encoded = grid.map((row) => row.map(encodeCell));
  const cells = encoded.map((row) => row.map((c) => c.out));
  const fp = encoded.map((row) => row.map((c) => c.fp));
  const turnedCells = turn(cells);
  const p = orientation(cells, turnedCells);
  return {
    pOrientation: p,
    readings: [
      p[0] >= 0.01 ? read(grid, cells, fp, placement) : null,
      p[1] >= 0.01 ? read(turn(grid), turnedCells, turn(fp), placement) : null,
    ],
  };
}

export { argmax };
