// The port must decide and draw exactly what Python does. parity.json is
// written by python/export.py from the visual cases.
import { readFileSync } from "node:fs";
import { describe, expect, it } from "vitest";
import { alternatives, fullSpec, gridFromText, recommend } from "../src/pipeline";

interface Case {
  case: string;
  csv: string;
  orientation: string;
  header: string;
  roles: string[];
  names: string[];
  slots: (number | null)[];
  measures: number[];
  inputs: number[];
  probs: number[];
  tokens: string[];
  spec: unknown;
  alternatives: [string, number, unknown][];
}

const cases: Case[] = JSON.parse(readFileSync(new URL("./parity.json", import.meta.url), "utf-8"));

/** The first difference between two JSON values, or null. Numbers may differ
 *  by rounding; the order of keys does not count. */
function difference(a: any, b: any, path = "", tolerance = 1e-6): string | null {
  if (typeof a === "number" && typeof b === "number")
    return Math.abs(a - b) <= tolerance * Math.max(1, Math.abs(a), Math.abs(b)) ? null : `${path}: ${a} != ${b}`;
  if (a === null || b === null || typeof a !== "object" || typeof b !== "object")
    return a === b ? null : `${path}: ${JSON.stringify(a)} != ${JSON.stringify(b)}`;
  if (Array.isArray(a) !== Array.isArray(b)) return `${path}: array against object`;
  const keys = new Set([...Object.keys(a), ...Object.keys(b)]);
  if (Array.isArray(a) && a.length !== b.length) return `${path}: length ${a.length} != ${b.length}`;
  for (const k of keys) {
    if (!(k in a) || !(k in b)) return `${path}.${k}: only on one side`;
    const d = difference(a[k], b[k], `${path}.${k}`, tolerance);
    if (d) return d;
  }
  return null;
}

const plain = (v: unknown) => JSON.parse(JSON.stringify(v));

describe("parity with the Python networks", () => {
  for (const c of cases) {
    it(c.case, () => {
      const r = recommend(gridFromText(c.csv));
      expect(r.orientation).toBe(c.orientation);
      expect(r.header).toBe(c.header);
      expect(r.names).toEqual(c.names);
      expect(r.roles).toEqual(c.roles);
      expect([r.di, r.si, r.f1, r.f2]).toEqual(c.slots);
      expect(r.measures).toEqual(c.measures);
      expect(difference(r.inputs, c.inputs, "inputs", 1e-4)).toBeNull();
      expect(difference(r.probs, c.probs, "probs", 1e-4)).toBeNull();
      expect(Object.values(r.tokens)).toEqual(c.tokens);
      expect(difference(plain(fullSpec(r)), c.spec, "spec")).toBeNull();
      const alts = alternatives(r);
      expect(alts.map((a) => a.name)).toEqual(c.alternatives.map((a) => a[0]));
      alts.forEach((a, i) => {
        expect(difference(a.score, c.alternatives[i][1], `${a.name} score`, 1e-4)).toBeNull();
        expect(difference(plain(a.spec), c.alternatives[i][2], a.name)).toBeNull();
      });
    });
  }
});
