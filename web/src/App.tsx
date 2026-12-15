import { useEffect, useState } from "react";
import { Chart } from "./Chart";
import { Network } from "./Network";
import type { Recommendation } from "./pipeline";
import { drawn } from "./pipeline";
import { SAMPLES } from "./samples";
import { useCharts } from "./useRecommendation";

const percent = (p: number) => `${Math.round(p * 100)}%`;

export function App() {
  const [text, setText] = useState(SAMPLES[0].text);
  const [sample, setSample] = useState<number | null>(0); // the sample on show, until the text is edited
  const [open, setOpen] = useState(true);
  const [chosen, setChosen] = useState("recommended");
  const [info, setInfo] = useState(false);
  const [net, setNet] = useState(false);
  const { table, result, reading, beside } = useCharts(text);
  const grid = table?.grid ?? [];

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

  const size = reading ? "reading…" : grid.length ? `${grid.length} rows × ${grid[0].length} columns` : "empty";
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
            value={sample ?? ""}
            onChange={(e) => {
              setSample(+e.target.value);
              setText(SAMPLES[+e.target.value].text);
              setChosen("recommended");
            }}
            aria-label="Load a sample table"
          >
            <option value="" disabled>
              Load a sample ({SAMPLES.length})…
            </option>
            {SAMPLES.map(({ name }, i) => (
              <option key={name} value={i}>
                {i + 1}. {name}
              </option>
            ))}
          </select>
        </header>
        {sample !== null && <p className="why">{SAMPLES[sample].why}</p>}
        {open && (
          <textarea
            value={text}
            onChange={(e) => {
              setText(e.target.value);
              setSample(null);
            }}
            spellCheck={false}
            placeholder="Paste a table here: commas, semicolons or tabs, or JSON with one object per line"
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
                  {chart.score === null ? "recommended" : chart.name === "spread" ? `another reading, probability ${percent(chart.score)}` : /^(axis|colour)/.test(chart.name) ? `another placement, probability ${percent(chart.score)}` : `alternative, scores ${percent(chart.score)}`}
                  {" · "}
                  {index + 1} of {charts.length}
                </span>
              </div>
              <button onClick={() => step(1)} disabled={charts.length < 2} aria-label="Next chart">
                ›
              </button>
              <button
                className={info ? "info on" : "info"}
                onClick={() => setInfo(!info)}
                aria-expanded={info}
                aria-label="How the networks read this table"
                title="How the networks read this table"
              >
                i
              </button>
              <button
                className={net ? "info on" : "info"}
                onClick={() => setNet(!net)}
                aria-expanded={net}
                aria-label="The networks and which units were active"
                title="The networks and which units were active"
              >
                n
              </button>
            </nav>
            {info && <Reading r={result.recommendation} ms={result.ms} beside={beside} />}
            {net && <Network trace={result.trace} />}
            {chart.name === "table" || (chart.name === "recommended" && result.recommendation.form === "table") ? (
              <DataTable r={result.recommendation} />
            ) : chart.spec ? (
              <Chart spec={chart.spec} />
            ) : (
              <p className="note">Drawing…</p>
            )}
          </>
        )}
      </section>
    </div>
  );
}

const TABLE_ROWS = 2000; // rows of a table on the page; the rest are counted below it

/** The table itself: the titles stay in view while the rows scroll, and numbers stand to the right. */
function DataTable({ r }: { r: Recommendation }) {
  const titles = r.titles.slice(0, r.width);
  const number = titles.map((_, c) => r.measures.includes(c));
  const rows = r.grid.slice(0, TABLE_ROWS);
  return (
    <div className="card">
      <div className="table-scroll" tabIndex={0}>
        <table className="data">
          <thead>
            <tr>
              {titles.map((title, c) => (
                <th key={c} className={number[c] ? "num" : undefined} scope="col">
                  {title}
                </th>
              ))}
            </tr>
          </thead>
          <tbody>
            {rows.map((row, i) => (
              <tr key={i}>
                {titles.map((_, c) => (
                  <td key={c} className={number[c] ? "num" : undefined}>
                    {row[c]}
                  </td>
                ))}
              </tr>
            ))}
          </tbody>
        </table>
      </div>
      <p className="table-count">
        {r.grid.length > TABLE_ROWS ? `first ${TABLE_ROWS.toLocaleString("en")} of ${r.grid.length.toLocaleString("en")} rows` : `${r.grid.length.toLocaleString("en")} rows`}
        {" × "}
        {titles.length} columns
      </p>
    </div>
  );
}

/** What the networks decided, for a person to read. */
function Reading({ r, ms, beside }: { r: Recommendation; ms: number; beside: boolean }) {
  const pick = (i: number | null) => (i === null ? "none" : r.titles[i]);
  const top = (p: number[]) => percent(Math.max(...p));
  // Every measure is drawn unless no channel was free for its panels; further columns have no slot.
  const shown = new Set([r.di, r.si, r.f1, r.f2, ...drawn(r)]);
  const hidden = r.mark === "point" || r.mark === "text" ? [] : r.titles.filter((_, i) => !shown.has(i));
  return (
    <section className="reading" aria-label="How the networks read this table">
      <dl>
        {r.input && (
          <>
            <dt>Input</dt>
            <dd>
              {r.input.format === "json" ? "JSON" : `${r.input.format} separated`} ({top(r.input.pFormat)}), decimal{" "}
              {r.input.decimal} ({top(r.input.pDecimal)})
              {r.input.nulls > 0 && `, ${r.input.nulls} cells without a value`}
              {r.input.numbers > 0 && `, ${r.input.numbers} numbers respelled`}
              {r.input.quoted > 0 && `, ${r.input.quoted} quotes removed`}
              {r.input.lengthened && `, a cross table of ${r.input.lengthened[0]} rows × ${r.input.lengthened[1]} columns read as a row for each pair`}
            </dd>
          </>
        )}
        <dt>Table</dt>
        <dd>
          {r.orientation === "tall" ? "records in rows" : "records in columns"} ({top(r.pOrientation)}), {r.header} (
          {top(r.pHeader)}), {r.grid.length} records
        </dd>
        <dt>Columns</dt>
        <dd>
          {r.titles.map((name, i) => (
            <span key={i} className="column">
              {name}: {r.roles[i]} ({top(r.pRoles[i])})
            </span>
          ))}
        </dd>
        <dt>Slots</dt>
        <dd>
          dimension = {pick(r.di)}; colour = {pick(r.si)}; panels = {pick(r.f1)}, {pick(r.f2)}; measures ={" "}
          {r.measures.map((i) => r.titles[i]).join(", ") || "none"}
        </dd>
        {hidden.length > 0 && (
          <>
            <dt>Not shown</dt>
            <dd>{hidden.join(", ")}</dd>
          </>
        )}
        <dt>Not offered</dt>
        <dd>
          {Object.entries(r.altScores)
            .filter(([, p]) => p <= 0.5)
            .map(([a, p]) => `${a} (${percent(p)})`)
            .join(", ") || "nothing"}
        </dd>
        <dt>Time</dt>
        <dd>
          {ms.toFixed(0)} ms for the networks and the recommended chart, {beside ? "in a worker beside the page" : "on the page's own thread"}
        </dd>
      </dl>
    </section>
  );
}
