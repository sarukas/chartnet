// Building blocks shared by the two hand-wired networks. The weights are
// not written here: python/export.py writes them to weights.json.
import raw from "./weights.json";

export interface Layer {
  W: number[][];
  b: number[];
  names: string[];
  lookup: Record<string, number>;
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
    const: Record<string, number>;
  };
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
  return layer.W.map((row, i) => Math.max(dot(row, x) + layer.b[i], 0));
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
