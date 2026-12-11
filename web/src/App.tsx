import { useEffect, useState } from "react";
import { Chart } from "./Chart";
import type { Recommendation } from "./pipeline";
import { SAMPLES } from "./samples";
import { useRecommendation, useTextGrid } from "./useRecommendation";

const percent = (p: number) => `${Math.round(p * 100)}%`;

export function App() {
  const [text, setText] = useState(SAMPLES[0][1]);
  const [open, setOpen] = useState(true);
  const [chosen, setChosen] = useState("recommended");
  const grid = useTextGrid(text);
  const result = useRecommendation(grid);

  const charts = result.status === "ok" ? result.charts : [];
  const found = charts.findIndex((c) => c.name === chosen);
  const index = found < 0 ? 0 : found; // a choice that no longer works falls back to the recommended chart
  const step = (by: number) => charts.length && setChosen(charts[(index + by + charts.length) % charts.length].name);

  // The arrow keys step through the charts, unless the cursor is in the data.
  useEffect(() => {
    const onKey = (e: KeyboardEvent) => {
      if ((e.target as HTMLElement).closest("textarea, select, input")) return;
      if (e.key === "ArrowLeft") step(-1);
      if (e.key === "ArrowRight") step(1);
    };
    window.addEventListener("keydown", onKey);
    return () => window.removeEventListener("keydown", onKey);
  });

  const size = grid.length ? `${grid.length} rows × ${grid[0].length} columns` : "empty";
  const chart = charts[index];
  return (
    <div className="page">
      <section className="input">
        <header>
          <button className="fold" onClick={() => setOpen(!open)} aria-expanded={open}>
            <span className="caret">{open ? "▾" : "▸"}</span> Data
          </button>
          <span className="quiet">{size}</span>
          <select
            value=""
            onChange={(e) => {
              setText(SAMPLES[+e.target.value][1]);
              setChosen("recommended");
            }}
            aria-label="Load a sample table"
          >
            <option value="" disabled>
              Load a sample…
            </option>
            {SAMPLES.map(([name], i) => (
              <option key={name} value={i}>
                {name}
              </option>
            ))}
          </select>
        </header>
        {open && (
          <textarea
            value={text}
            onChange={(e) => setText(e.target.value)}
            spellCheck={false}
            placeholder="Paste a table here: comma separated, or copied from a sheet"
            aria-label="Table data"
          />
        )}
      </section>

      <section className="output">
        {result.status === "empty" && <p className="note">Paste a table above and the chart appears here.</p>}
        {result.status === "none" && <p className="note">No chart: {result.message}.</p>}
        {chart && result.status === "ok" && (
          <>
            <nav className="toggle" aria-label="Chart alternatives">
              <button onClick={() => step(-1)} disabled={charts.length < 2} aria-label="Previous chart">
                ‹
              </button>
              <div className="which" aria-live="polite">
                <strong>{chart.label}</strong>
                <span className="quiet">
                  {chart.score === null ? "recommended" : `alternative, scores ${percent(chart.score)}`}
                  {" · "}
                  {index + 1} of {charts.length}
                </span>
              </div>
              <button onClick={() => step(1)} disabled={charts.length < 2} aria-label="Next chart">
                ›
              </button>
              <div className="dots">
                {charts.map((c, i) => (
                  <button
                    key={c.name}
                    className={i === index ? "dot on" : "dot"}
                    onClick={() => setChosen(c.name)}
                    title={c.score === null ? `${c.label} (recommended)` : `${c.label} ${percent(c.score)}`}
                    aria-label={c.label}
                  />
                ))}
              </div>
            </nav>
            <Chart spec={chart.spec} />
            <Reading r={result.recommendation} ms={result.ms} />
          </>
        )}
      </section>
    </div>
  );
}

/** What the networks decided, for a person to read. */
function Reading({ r, ms }: { r: Recommendation; ms: number }) {
  const pick = (i: number | null) => (i === null ? "none" : r.names[i]);
  const top = (p: number[]) => percent(Math.max(...p));
  return (
    <details className="reading">
      <summary>How the networks read this table</summary>
      <dl>
        <dt>Table</dt>
        <dd>
          {r.orientation === "tall" ? "records in rows" : "records in columns"} ({top(r.pOrientation)}), {r.header} (
          {top(r.pHeader)}), {r.grid.length} records
        </dd>
        <dt>Columns</dt>
        <dd>
          {r.names.map((name, i) => (
            <span key={i} className="column">
              {name}: {r.roles[i]} ({top(r.pRoles[i])})
            </span>
          ))}
        </dd>
        <dt>Slots</dt>
        <dd>
          dimension = {pick(r.di)}; colour = {pick(r.si)}; panels = {pick(r.f1)}, {pick(r.f2)}; measures ={" "}
          {r.measures.map((i) => r.names[i]).join(", ") || "none"}
        </dd>
        <dt>Not offered</dt>
        <dd>
          {Object.entries(r.altScores)
            .filter(([, p]) => p <= 0.5)
            .map(([a, p]) => `${a} (${percent(p)})`)
            .join(", ") || "nothing"}
        </dd>
        <dt>Time</dt>
        <dd>{ms.toFixed(0)} ms for both networks and every spec</dd>
      </dl>
    </details>
  );
}
