// The network view: every layer of the three networks, a square per unit,
// filled where the unit was active for the table on show. Pointing at a
// square, or pressing it, says what the unit is for, what it reads and how
// often it was active. The purposes are the comments of the Python source,
// written to weights.json by python/export.py.
import { useState } from "react";
import { HEADS, INPUTS } from "./net/chartNet";
import { Layer, Seen, Trace, WEIGHTS } from "./net/layers";

const NETWORKS: { key: "input" | "type" | "chart"; title: string; reads: string }[] = [
  { key: "input", title: "Input network", reads: "reads the pasted text: how it is separated, which cells are numbers, which have no value" },
  { key: "type", title: "Type network", reads: "reads the cells, then the columns, then how the columns relate; it runs on the table as it lies and turned" },
  { key: "chart", title: "Chart network", reads: "reads the summary of the table that the type network hands over and chooses the chart" },
];

const number = (v: number) => (Math.abs(v) >= 100 || Number.isInteger(v) ? v.toFixed(0) : Math.abs(v) >= 10 ? v.toFixed(1) : v.toFixed(2));

/** What a unit reads: its largest weights, by the names of its inputs. */
function reads(layer: Layer, i: number): string {
  const parts = layer.W[i]
    .map((w, j) => ({ w, name: layer.inputs[j] }))
    .filter((p) => Math.abs(p.w) > 1e-9)
    .sort((a, b) => Math.abs(b.w) - Math.abs(a.w));
  const said = parts.slice(0, 6).map((p) => `${p.w > 0 ? "+" : "−"}${number(Math.abs(p.w))} ${p.name}`);
  if (parts.length > 6) said.push(`${parts.length - 6} more`);
  return `${said.join(", ")}; bias ${number(layer.b[i]).replace("-", "−")}`;
}

/** The label of a unit: its names, its purpose, what it reads and what it did. */
function describe(layer: Layer, i: number, seen: Seen | undefined): { name: string; lines: string[] } {
  const name = layer.names[i];
  const base = name.replace(/[+-]$/, "");
  const others = Object.keys(layer.lookup).filter((k) => layer.lookup[k] === i && k !== name);
  const lines: string[] = [];
  const purpose = layer.notes[base] ?? others.map((k) => layer.notes[k.replace(/[+-]$/, "")]).find((note) => note);
  if (purpose) lines.push(purpose);
  if (/[+-]$/.test(name)) lines.push(`${name.endsWith("+") ? "Lower" : "Upper"} half of a step: ${base}+ minus ${base}− goes from 0 to 1.`);
  if (others.length) lines.push(`Also serves as ${others.join(", ")}.`);
  lines.push(`Reads ${reads(layer, i)}.`);
  if (!seen) lines.push("Did not run for this table.");
  else if (seen.runs === 1) lines.push(seen.active[i] ? `Active: ${number(seen.top[i])}.` : "Not active.");
  else lines.push(`Active in ${seen.active[i].toLocaleString("en")} of ${seen.runs.toLocaleString("en")} runs${seen.active[i] ? `, highest ${number(seen.top[i])}` : ""}.`);
  return { name, lines };
}

function LayerRow({ id, layer, seen }: { id: string; layer: Layer; seen: Seen | undefined }) {
  const [chosen, setChosen] = useState<number | null>(null);
  const active = seen ? seen.active.filter((n) => n > 0).length : 0;
  const picked = chosen === null ? null : describe(layer, chosen, seen);
  return (
    <div className="layer">
      <div className="layer-head">
        <code>{id}</code>
        <span className="quiet">
          {seen ? `${active} of ${layer.names.length} active` : `${layer.names.length} units, not run`}
          {seen && seen.runs > 1 ? ` · ${seen.runs.toLocaleString("en")} runs` : ""}
        </span>
        {layer.purpose && <span className="layer-purpose">{layer.purpose}</span>}
      </div>
      <div className="units">
        {layer.names.map((name, i) => {
          const on = seen ? seen.active[i] > 0 : false;
          // how strongly: the value of a single run, or the share of the runs
          const strength = !seen || !on ? 0 : seen.runs === 1 ? Math.min(seen.top[i], 1) : seen.active[i] / seen.runs;
          const label = describe(layer, i, seen);
          return (
            <button
              key={name}
              className={`unit${on ? " on" : ""}${chosen === i ? " chosen" : ""}`}
              style={on ? { opacity: 0.35 + 0.65 * strength } : undefined}
              title={[label.name, ...label.lines].join("\n")}
              aria-label={label.name}
              onClick={() => setChosen(chosen === i ? null : i)}
            />
          );
        })}
      </div>
      {picked && (
        <p className="unit-label">
          <code>{picked.name}</code>
          {picked.lines.map((line, k) => (
            <span key={k}>{line}</span>
          ))}
        </p>
      )}
    </div>
  );
}

/** The inputs of the chart network, with their values. */
function ChartInputs({ values }: { values: number[] | undefined }) {
  if (!values) return null;
  return (
    <div className="layer">
      <div className="layer-head">
        <code>inputs</code>
        <span className="quiet">{values.filter((v) => Math.abs(v) >= 0.005).length} of {INPUTS.length} not zero</span>
        <span className="layer-purpose">the summary of the table, from the type network</span>
      </div>
      <div className="chips">
        {INPUTS.map((name, i) => (
          <span key={name} className={Math.abs(values[i]) >= 0.005 ? "chip on" : "chip"}>
            {name} <b>{number(values[i])}</b>
          </span>
        ))}
      </div>
    </div>
  );
}

/** The heads of the chart network: the chosen token of each, with every probability on hover. */
function ChartHeads({ probabilities }: { probabilities: number[] | undefined }) {
  if (!probabilities) return null;
  let at = 0;
  return (
    <div className="layer">
      <div className="layer-head">
        <code>heads</code>
        <span className="quiet">{HEADS.length} heads, a softmax in each</span>
        <span className="layer-purpose">the answer: one token per head; the alternatives are heads that say yes or no</span>
      </div>
      <div className="chips">
        {HEADS.map(([name, tokens]) => {
          const p = probabilities.slice(at, at + tokens.length);
          at += tokens.length;
          const best = p.indexOf(Math.max(...p));
          const offered = name.startsWith("alt.") ? tokens[best] === "yes" : tokens[best] !== "none" && tokens[best] !== "no";
          return (
            <span
              key={name}
              className={offered ? "chip on" : "chip"}
              title={tokens.map((token, k) => `${token} ${Math.round(p[k] * 100)}%`).join("\n")}
            >
              {name} <b>{tokens[best]}</b> {Math.round(p[best] * 100)}%
            </span>
          );
        })}
      </div>
    </div>
  );
}

export function Network({ trace }: { trace: Trace }) {
  return (
    <section className="network" aria-label="The networks and what was active for this table">
      <p className="quiet">
        A square is a unit; a filled square was active for this table, darker the more often or the more strongly. Point at a
        square or press it for what the unit is for.
      </p>
      {NETWORKS.map(({ key, title, reads }) => {
        const layers = Object.entries(WEIGHTS[key].layers);
        const units = layers.reduce((n, [, layer]) => n + layer.names.length, 0);
        return (
          <details key={key} open={key === "chart"}>
            <summary>
              <strong>{title}</strong>{" "}
              <span className="quiet">
                {layers.length} layers, {units} units · {reads}
              </span>
            </summary>
            {key === "chart" && <ChartInputs values={trace.values["chart.inputs"]} />}
            {layers.map(([name, layer]) => (
              <LayerRow key={name} id={name} layer={layer} seen={trace.layers[`${key}.${name}`]} />
            ))}
            {key === "chart" && <ChartHeads probabilities={trace.values["chart.probabilities"]} />}
          </details>
        );
      })}
    </section>
  );
}
