// The chart network: its inputs, three ReLU layers with skip connections,
// and a softmax per head. See python/chart_net.py for how each unit
// is chosen; this file only runs the exported weights.
import { WEIGHTS, argmax, linear, relu, show, softmax } from "./layers";

const { layers, wOut, bOut } = WEIGHTS.chart;
export const HEADS = WEIGHTS.chart.heads;
export const ALTERNATIVES = WEIGHTS.chart.alternatives;
export const PLACEMENTS: string[] = WEIGHTS.chart.placements;
export const INPUTS = WEIGHTS.chart.inputs;

/** The probabilities: a softmax within each head. */
export function forward(x: number[]): number[] {
  const a1 = relu(layers.L1, x);
  const a2 = relu(layers.L2, a1);
  const a3 = relu(layers.L3, [...a1, ...a2]);
  const z = linear(wOut, [...a1, ...a2, ...a3], bOut);
  const out: number[] = [];
  let i = 0;
  for (const [, tokens] of HEADS) {
    out.push(...softmax(z.slice(i, i + tokens.length)));
    i += tokens.length;
  }
  show("chart.inputs", x);
  show("chart.probabilities", out);
  return out;
}

/** The most probable token of each head, by head name. */
export function decode(p: number[]): Record<string, string> {
  const out: Record<string, string> = {};
  let i = 0;
  for (const [name, tokens] of HEADS) {
    out[name] = tokens[argmax(p.slice(i, i + tokens.length))];
    i += tokens.length;
  }
  return out;
}

/** The probability of one token of one head. */
export function probability(p: number[], head: string, token: string): number {
  let i = 0;
  for (const [name, tokens] of HEADS) {
    if (name === head) return p[i + tokens.indexOf(token)];
    i += tokens.length;
  }
  throw new Error(`no head ${head}`);
}
