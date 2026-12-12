// Building blocks shared by the two hand-wired networks. The weights are
// not written here: python/export.py writes them to weights.json.
import raw from "./weights.json";

export interface Layer {
  W: number[][];
  b: number[];
  names: string[];
  lookup: Record<string, number>;
  inputs: string[]; // the name of each input, by position
  purpose: string; // what the layer is for, from the comment where it is built
  notes: Record<string, string>; // what a unit is for, by its name without + or -
}

export interface Weights {
  type: {
    layers: Record<string, Layer>;
    charEmb: number[][];
    filters: [number, number, number][][]; // per filter: [position, channel, weight]
    filterBias: number[];
    convPool: number[][];
    fpChar: number[][];
    fpPos: number[][];
    fold: number[];
    placeMemory: number[][];
    codeMemory: number[][];
    C4: number[][];
    roleW: number[][];
    orderW: number[][];
    orderB: number[];
    channels: string[];
    cellOut: string[];
    roles: string[];
    orientation: string[];
    dateOrder: string[];
    land: string[];
    const: Record<string, number>;
  };
  input: { layers: Record<string, Layer> };
  chart: {
    layers: Record<string, Layer>;
    wOut: number[][];
    bOut: number[];
    heads: [string, string[]][];
    alternatives: string[];
    placements: string[];
    inputs: string[];
  };
  limits: Record<string, number>;
}

export const WEIGHTS = raw as unknown as Weights;

export function dot(a: ArrayLike<number>, b: ArrayLike<number>): number {
  let s = 0;
  for (let i = 0; i < a.length; i++) s += a[i] * b[i];
  return s;
}

/** A linear layer: W x (+ b). */
export function linear(W: number[][], x: ArrayLike<number>, b?: number[]): number[] {
  return W.map((row, i) => dot(row, x) + (b ? b[i] : 0));
}

/** A ReLU layer. */
export function relu(layer: Layer, x: ArrayLike<number>): number[] {
  const out = layer.W.map((row, i) => Math.max(dot(row, x) + layer.b[i], 0));
  if (watching) watch(layer, out);
  return out;
}

// ---- what the units did, for the network view ---------------------------
// A layer runs once for the chart network and once per cell, column or pair
// of columns elsewhere. The view shows, per unit, in how many of the runs it
// was active and the highest value it reached.
export interface Seen {
  runs: number;
  active: number[]; // per unit: the runs in which it was above zero
  top: number[]; // per unit: its highest value
}

export interface Trace {
  layers: Record<string, Seen>; // by "type.C1", "chart.L3", "input.I1"
  values: Record<string, number[]>; // other vectors worth showing: the chart network's inputs and probabilities
}

const NAME_OF = new Map<Layer, string>();
for (const net of ["input", "type", "chart"] as const)
  for (const [name, layer] of Object.entries((raw as unknown as Record<string, { layers: Record<string, Layer> }>)[net].layers))
    NAME_OF.set(layer, `${net}.${name}`);

let watching: Trace | null = null;

function watch(layer: Layer, out: number[]): void {
  const name = NAME_OF.get(layer);
  if (!name) return;
  const seen = (watching!.layers[name] ??= { runs: 0, active: out.map(() => 0), top: out.map(() => 0) });
  seen.runs += 1;
  out.forEach((v, i) => {
    if (v > 1e-9) seen.active[i] += 1;
    if (v > seen.top[i]) seen.top[i] = v;
  });
}

/** Keeps a vector for the network view, if one is being recorded. */
export function show(name: string, values: number[]): void {
  if (watching) watching.values[name] = values;
}

/** Drops what was recorded for the layers of one network, to record it again. */
export function forget(net: string): void {
  if (watching) for (const name of Object.keys(watching.layers)) if (name.startsWith(net + ".")) delete watching.layers[name];
}

export const isWatching = (): boolean => watching !== null;

/** Runs a function and records what every layer did meanwhile. */
export function traced<T>(run: () => T): [T, Trace] {
  const before = watching;
  const trace: Trace = (watching = { layers: {}, values: {} });
  try {
    return [run(), trace];
  } finally {
    watching = before;
  }
}

export function softmax(z: number[]): number[] {
  const top = Math.max(...z);
  const e = z.map((v) => Math.exp(v - top));
  const sum = e.reduce((a, b) => a + b, 0);
  return e.map((v) => v / sum);
}

/** The position of the largest value; the first one if several are equal. */
export function argmax(v: ArrayLike<number>): number {
  let best = 0;
  for (let i = 1; i < v.length; i++) if (v[i] > v[best]) best = i;
  return best;
}
