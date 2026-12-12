// The input network: from text as it was pasted to a clean table. A port
// of python/input_net.py, which explains every unit; the weights come from
// weights.json. The network decides the format, the delimiter, the decimal
// sign, which cells stand for "no value", and which labels on numbers are
// units; one cleanup function then rewrites every cell from those decisions.
import { Layer, WEIGHTS, argmax, dot, linear, relu, softmax } from "./layers";
import { countDistinct } from "./typeNet";

interface InputWeights {
  layers: Record<string, Layer>;
  charEmb: number[][];
  sameAs: Record<string, number>;
  filters: [number, number, number][][];
  filterBias: number[];
  convPool: number[][];
  nullMemory: number[][];
  currencyMemory: number[][];
  multiplierMemory: number[][];
  multiplierPower: number[];
  multiplierSure: number[];
  keep: number[][];
  asPoint: number[][];
  formatW: number[][];
  formatB: number[];
  delimiters: string[];
  delimiterNames: string[];
  delimiterBias: number[];
  channels: string[];
  cellOut: string[];
  decimal: string[];
  const: Record<string, number>;
}

const N = (WEIGHTS as unknown as { input: InputWeights }).input;
const L = N.layers;
const K = N.const;
const T = WEIGHTS.type; // the fingerprint tables are shared with the type network
const OUT = Object.fromEntries(N.cellOut.map((c, i) => [c, i]));
const CLASS = Object.fromEntries(N.channels.map((c, i) => [c, i]));
const ZERO = new Array(N.channels.length).fill(0);
const DOLLAR = "$".codePointAt(0)!;

/** What the input network decided about a table. */
export interface InputInfo {
  format: string; // json, or the name of the delimiter
  pFormat: number[];
  decimal: string;
  pDecimal: number[];
  nulls: number;
  numbers: number;
  quoted: number;
  columnUnits: string[];
  rowUnits: string[];
  lengthened?: [number, number]; // a cross table written wide was read as a row for each pair: its rows and columns
}

export interface Table {
  grid: string[][];
  info: InputInfo;
}

// ---- characters -------------------------------------------------------------
/** The row of the embedding for a character. Code, not network. */
function charIndex(c: string): number {
  const o = c.codePointAt(0)!;
  if (o < 128) return o;
  if (c in N.sameAs) return N.sameAs[c];
  return /\p{Sc}/u.test(c) ? DOLLAR : 0;
}

// ---- format and delimiter heads -------------------------------------------------
const LINE_BREAK = /\r\n|[\n\r\v\f\x1c-\x1e\x85\u2028\u2029]/;

function textFormat(text: string): number[] {
  const lines = text
    .split(LINE_BREAK)
    .slice(0, K.MAX_LINES)
    .map((l) => l.trim())
    .filter(Boolean);
  const objects = lines.length
    ? lines.filter((l) => l[0] === "{" && l.replace(/,+$/, "").endsWith("}")).length / lines.length
    : 0;
  const whole = text.trim();
  const array = whole.startsWith("[") && whole.endsWith("]") ? 1 : 0;
  return softmax(linear(N.formatW, relu(L.FORMAT1, [objects, array]), N.formatB));
}

/** A gated recurrent cell over the characters: whether a quote is open,
 *  and one count per candidate for the current line. */
function countDelimiters(text: string): number[][] {
  const lines: number[][] = [];
  let counts = N.delimiters.map(() => 0);
  let open = 0;
  let blank = true;
  let cut = false;
  for (const c of text) {
    const quote = c === '"' ? 1 : 0;
    open = open + quote - 2 * open * quote;
    if ((c === "\r" || c === "\n") && open < 0.5) {
      if (!blank) {
        lines.push(counts);
        if (lines.length === K.MAX_LINES) {
          cut = true;
          break;
        }
      }
      counts = N.delimiters.map(() => 0);
      blank = true;
      continue;
    }
    counts = counts.map((v, d) => v + (c === N.delimiters[d] ? 1 - open : 0));
    blank = blank && /\s/.test(c);
  }
  if (!cut && !blank) lines.push(counts);
  return lines;
}

function delimiter(text: string): number[] {
  const counts = countDelimiters(text);
  if (!counts.length) return softmax(N.delimiterBias.map((b) => K.G * b));
  const z = N.delimiters.map((_, d) => {
    const mean = [0, 0];
    for (const line of counts) {
      const h = relu(L.SAME2, relu(L.SAME1, [line[d], counts[Math.min(1, counts.length - 1)][d]]));
      mean[0] += h[0] / counts.length;
      mean[1] += h[1] / counts.length;
    }
    return relu(L.FITS, mean)[0]; // mean pooling over the lines
  });
  return softmax(z.map((v, d) => K.G * (v + N.delimiterBias[d])));
}

// ---- cell encoder -------------------------------------------------------------
interface Cell {
  out: number[];
  label: number[]; // the fingerprint of the cell's label
  power: number; // the power of ten of a multiplier after the number
}

/** The fingerprint of the kept characters of a text, without case. */
function fingerprint(chars: string[], keep: boolean[]): number[] {
  const fp = new Array(T.const.FP_DIM).fill(0);
  let t = 0;
  chars.forEach((c, i) => {
    if (!keep[i]) return;
    const o = c.codePointAt(0)!;
    const ch = T.fpChar[T.fold[o < 128 ? o : 128 + (o % 128)]];
    const pos = T.fpPos[t++ % T.const.FP_POSITIONS];
    for (let d = 0; d < fp.length; d++) fp[d] += ch[d] * pos[d];
  });
  return fp;
}

/** The equality score of a fingerprint against each entry of a memory. */
function attend(memory: number[][], fp: number[]): number[] {
  return memory.map((m) => {
    let d2 = 0;
    for (let d = 0; d < fp.length; d++) d2 += (m[d] - fp[d]) ** 2;
    return Math.max(1 - d2, 0);
  });
}

/** Attention to a memory: 1 for a text that is in it, 0 for any other. */
function recall(memory: number[][], fp: number[]): number {
  return attend(memory, fp).reduce((a, b) => a + b, 0);
}

/** Per character: has a digit come before it? A one-bit state, set by the first digit. */
function afterDigit(emb: number[][]): boolean[] {
  let seen = false;
  return emb.map((e) => {
    const was = seen;
    seen = seen || classOf(e) === "digit";
    return was;
  });
}

const classOf = (emb: number[]) => N.channels[argmax(emb)];
const isLabel = (emb: number[]) => classOf(emb) === "letter" || classOf(emb) === "other";

function encodeCell(text: string): Cell {
  const chars = Array.from(text);
  const emb = chars.map((c) => N.charEmb[charIndex(c)]);
  const n = chars.length;
  const x = (k: number) => (k >= 1 && k <= n ? emb[k - 1] : ZERO);
  const counts = new Array(N.channels.length).fill(0);
  for (const e of emb) for (let c = 0; c < counts.length; c++) counts[c] += e[c];
  const conv = N.filters.map((taps, f) => {
    let sum = 0;
    for (let t = 0; t < n; t++) {
      let z = N.filterBias[f];
      for (const [pos, ch, w] of taps) z += w * x(t + pos)[ch];
      sum += Math.max(z, 0);
    }
    return sum;
  });
  const label = fingerprint(chars, emb.map(isLabel));
  const whole = fingerprint(
    chars,
    emb.map((e) => classOf(e) !== "quote"),
  );
  // The label in two parts: what stands before the number may be a currency, what stands after it a multiplier.
  const late = afterDigit(emb);
  const front = fingerprint(chars, emb.map((e, i) => isLabel(e) && !late[i]));
  const back = attend(N.multiplierMemory, fingerprint(chars, emb.map((e, i) => isLabel(e) && late[i])));
  const pooled = [
    ...counts,
    ...linear(N.convPool, conv),
    recall(N.nullMemory, whole),
    recall(N.currencyMemory, front),
    back.reduce((a, b) => a + b, 0),
    dot(N.multiplierSure, back),
  ];
  return { out: relu(L.I3, relu(L.I2, relu(L.I1, pooled))), label, power: dot(N.multiplierPower, back) };
}

// ---- decimal sign and units ------------------------------------------------------
function decimalSign(cells: Cell[][], pSemicolon: number): number[] {
  let point = 0;
  let comma = 0;
  for (const row of cells)
    for (const cell of row) {
      point += cell.out[OUT.only_point];
      comma += cell.out[OUT.only_comma];
    }
  const h = relu(L.SIGN1, [point, comma]);
  const z = K.W_EVIDENCE * (h[0] - h[1] - 0.5) + K.W_SEMICOLON * (pSemicolon - 0.5);
  return softmax([-z, z]);
}

/** One line of cells: does it agree on one label? The first cell may be
 *  the name of the line and is left out. */
function lineAgrees(value: number[], number: number[], labelled: number[], labelFp: number[][]): number {
  const w = value.map((_, i) => (i === 0 && value.length > 1 ? 0 : 1));
  const cells = dot(w, value);
  const share = dot(w, number) / Math.max(cells, 1);
  const labels = countDistinct(
    labelFp,
    w.map((v, i) => v * labelled[i]),
  );
  return relu(L.LINE2, relu(L.LINE1, [share, labels, cells]))[0];
}

/** One line of cells: are its numbers written with multipliers that must be
 *  worked out? Returns [mixed, beside plain numbers]. */
function lineScales(value: number[], number: number[], labelled: number[], labelFp: number[][], tail: number[], mult: number[], sure: number[], bare: number[]): number[] {
  const w = value.map((_, i) => (i === 0 && value.length > 1 ? 0 : 1));
  const cells = dot(w, value);
  const labels = countDistinct(
    labelFp,
    w.map((v, i) => v * labelled[i]),
  );
  return relu(L.SCALE2, relu(L.SCALE1, [dot(w, number) / Math.max(cells, 1), cells, labels, dot(w, tail), dot(w, mult), dot(w, sure), dot(w, bare)]));
}

/** Moves the decimal point of a clean number to the right: 3.5 by 6 is 3500000. */
function shiftPoint(number: string, power: number): string {
  const minus = number.startsWith("-");
  const [first, rest = ""] = number.replace(/^-+/, "").split(".");
  const fraction = rest.padEnd(power, "0");
  const whole = (first + fraction.slice(0, power)).replace(/^0+/, "") || "0";
  return (minus ? "-" : "") + whole + (fraction.length > power ? "." + fraction.slice(power) : "");
}

// ---- the cleanup --------------------------------------------------------------------
function rewriteNumber(text: string, sign: number, minus: number): string {
  let out = minus > 0.5 ? "-" : "";
  for (const c of text) {
    const e = N.charEmb[charIndex(c)];
    out += dot(e, N.keep[sign]) > 0.5 ? c : dot(e, N.asPoint[sign]) > 0.5 ? "." : "";
  }
  return out;
}

/** The label on a number; with frontOnly, what stands before the number: the currency of a scaled value. */
function labelOf(text: string, frontOnly = false): string {
  const chars = Array.from(text);
  const late = afterDigit(chars.map((c) => N.charEmb[charIndex(c)]));
  return chars
    .filter((c, i) => !(frontOnly && late[i]) && ["letter", "other", "space"].includes(classOf(N.charEmb[charIndex(c)])))
    .join("")
    .trim();
}

/** Runs the cell encoder, the decimal head and the unit attention on a
 *  rectangle of text, and rewrites every cell. */
export function cleanGrid(rows: string[][], pSemicolon = 0): Table {
  const width = Math.max(0, ...rows.map((row) => row.length));
  const raw = rows.map((row) => Array.from({ length: width }, (_, c) => (row[c] ?? "").trim()));
  const info: InputInfo = {
    format: "",
    pFormat: [],
    decimal: "point",
    pDecimal: [1, 0],
    nulls: 0,
    numbers: 0,
    quoted: 0,
    columnUnits: new Array(width).fill(""),
    rowUnits: new Array(raw.length).fill(""),
  };
  if (!raw.length || !width) return { grid: [], info };
  const done = new Map<string, Cell>();
  const cells = raw.map((row) =>
    row.map((t) => {
      if (!done.has(t)) done.set(t, encodeCell(t));
      return done.get(t)!;
    }),
  );
  const pDecimal = decimalSign(cells, pSemicolon);
  const sign = argmax(pDecimal);
  const pick = (name: string) => cells.map((row) => row.map((cell) => cell.out[OUT[name]]));
  const bare = pick(`bare_${N.decimal[sign]}`);
  const labelled = pick(`labelled_${N.decimal[sign]}`);
  const value = pick("value");
  const number = bare.map((row, i) => row.map((v, c) => v + labelled[i][c]));
  const col = <X>(m: X[][], c: number) => m.map((row) => row[c]);
  const fps = cells.map((row) => row.map((cell) => cell.label));
  const columns = [...Array(width).keys()].map((c) => lineAgrees(col(value, c), col(number, c), col(labelled, c), col(fps, c)));
  const lines = raw.map((_, i) => lineAgrees(value[i], number[i], labelled[i], fps[i]));
  const [tail, mult, sure] = ["tail", "mult", "sure"].map((name) => pick(name).map((row, i) => row.map((v, c) => v * labelled[i][c])));
  const scaledColumns = [...Array(width).keys()].map((c) =>
    lineScales(col(value, c), col(number, c), col(labelled, c), col(fps, c), col(tail, c), col(mult, c), col(sure, c), col(bare, c)),
  );
  const scaledLines = raw.map((_, i) => lineScales(value[i], number[i], labelled[i], fps[i], tail[i], mult[i], sure[i], bare[i]));

  const out = raw.map((row, i) =>
    row.map((text, c) => {
      const cell = cells[i][c].out;
      const apply = relu(L.APPLY, [...scaledColumns[c], columns[c], ...scaledLines[i], lines[i]]);
      const byColumn = Math.min(apply[0] + apply[1], 1);
      const byRow = Math.min(apply[2] + apply[3], 1);
      const scaled = byColumn + byRow > 0.5;
      const take = relu(L.TAKE2, relu(L.TAKE1, [labelled[i][c], columns[c] + byColumn, lines[i] + byRow]))[0];
      if (cell[OUT.null] > 0.5) {
        info.nulls++;
        return "";
      }
      if (bare[i][c] > 0.5 || take > 0.5) {
        let fresh = rewriteNumber(text, sign, cell[OUT.minus]);
        if (scaled && mult[i][c] > 0.5) fresh = shiftPoint(fresh, Math.round(cells[i][c].power));
        if (fresh !== text) info.numbers++;
        if (take > 0.5) {
          if (columns[c] + byColumn > 0.5 && !info.columnUnits[c]) info.columnUnits[c] = labelOf(text, scaled);
          if (lines[i] + byRow > 0.5 && !info.rowUnits[i]) info.rowUnits[i] = labelOf(text, scaled);
        }
        return fresh;
      }
      if (cell[OUT.wrapped] > 0.5) {
        info.quoted++;
        return Array.from(text).slice(1, -1).join("").trim();
      }
      return text;
    }),
  );
  info.decimal = N.decimal[sign];
  info.pDecimal = pDecimal;
  // Drop the rows that are empty, and the columns that are empty below
  // their first cell: a name over nothing is not a column.
  const keepR = [...out.keys()].filter((i) => out[i].some(Boolean));
  const below = keepR.length > 1 ? 1 : 0;
  const keepC = [...Array(width).keys()].filter((c) => keepR.slice(below).some((i) => out[i][c]));
  info.rowUnits = keepR.map((i) => info.rowUnits[i]);
  info.columnUnits = keepC.map((c) => info.columnUnits[c]);
  return { grid: keepR.map((i) => keepC.map((c) => out[i][c])), info };
}

/** Cuts text into cells at the delimiter, with "..." around a cell that
 *  holds one. Code: the head has decided what the delimiter is. A header
 *  that is one name short gets an empty name in front. */
function split(s: string, delimiterChar: string): string[][] {
  const rows: string[][] = [];
  let row: string[] = [];
  let cell = "";
  let quoted = false;
  for (let i = 0; i < s.length; i++) {
    const ch = s[i];
    if (quoted) {
      if (ch === '"' && s[i + 1] === '"') {
        cell += '"';
        i++;
      } else if (ch === '"') quoted = false;
      else cell += ch;
    } else if (ch === '"' && cell === "") quoted = true;
    else if (ch === delimiterChar) {
      row.push(cell);
      cell = "";
    } else if (ch === "\n" || ch === "\r") {
      if (ch === "\r" && s[i + 1] === "\n") i++;
      row.push(cell);
      rows.push(row);
      row = [];
      cell = "";
    } else cell += ch;
  }
  if (cell !== "" || row.length) {
    row.push(cell);
    rows.push(row);
  }
  // A first line that is one cell short of every other line names the columns
  // after the first, as R writes a table with row names.
  const full = rows.filter((r) => r.length > 1 || r[0] !== "");
  if (full.length > 1 && full.slice(1).every((r) => r.length === full[0].length + 1)) full[0].unshift("");
  return rows;
}

// ---- JSON, and the result of a query ---------------------------------------------------
/** A number as digits with a point, never with an exponent. */
function numberText(v: number): string {
  const t = String(v);
  const m = /^(-?)(\d+)(?:\.(\d+))?e([+-]\d+)$/.exec(t);
  if (!m) return t;
  const [, minus, whole, fraction = "", exponent] = m;
  const digits = whole + fraction;
  const at = whole.length + parseInt(exponent, 10);
  if (at <= 0) return `${minus}0.${"0".repeat(-at)}${digits}`;
  return minus + (at >= digits.length ? digits + "0".repeat(at - digits.length) : `${digits.slice(0, at)}.${digits.slice(at)}`);
}

function cellText(v: unknown): string {
  if (v === null || v === undefined) return "";
  if (typeof v === "boolean") return v ? "true" : "false";
  if (typeof v === "number") return numberText(v);
  if (v instanceof Date) return v.toISOString();
  return typeof v === "string" ? v : JSON.stringify(v);
}

/** Objects with named values -> a rectangle of text: the names, then one
 *  row per object. */
function gridFromRecords(records: Record<string, unknown>[]): string[][] {
  const names = [...new Set(records.flatMap((rec) => Object.keys(rec)))];
  return [names, ...records.map((rec) => names.map((k) => cellText(rec[k])))];
}

function parseJson(text: string): Record<string, unknown>[] | null {
  let records: unknown[];
  try {
    const whole = JSON.parse(text);
    records = Array.isArray(whole) ? whole : [whole];
  } catch {
    try {
      records = text
        .split(LINE_BREAK)
        .filter((l) => l.trim())
        .map((l) => JSON.parse(l.trim().replace(/,+$/, "")));
    } catch {
      return null;
    }
  }
  const isObject = (rec: unknown) => typeof rec === "object" && rec !== null && !Array.isArray(rec);
  return records.length && records.every(isObject) ? (records as Record<string, unknown>[]) : null;
}

/** The result of a query -> a clean table. The networks read it like any
 *  other table: they type the columns themselves. */
export function cleanRecords(records: Record<string, unknown>[]): Table {
  const table = cleanGrid(gridFromRecords(records));
  table.info.format = "records";
  return table;
}

/** Text as pasted -> a clean table, and what was decided. */
export function cleanText(pasted: string): Table {
  const text = pasted.replace(/^\uFEFF+/, "");
  const pFormat = textFormat(text);
  const records = pFormat[1] > 0.5 ? parseJson(text) : null;
  if (records) {
    const table = cleanGrid(gridFromRecords(records));
    Object.assign(table.info, { format: "json", pFormat });
    return table;
  }
  const p = delimiter(text);
  const d = argmax(p);
  const table = cleanGrid(split(text, N.delimiters[d]), p[N.delimiters.indexOf(";")]);
  Object.assign(table.info, { format: N.delimiterNames[d], pFormat: p });
  return table;
}
