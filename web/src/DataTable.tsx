import { useEffect, useMemo, useRef, useState } from "react";
import type { Recommendation } from "./pipeline";
import { parseNumber } from "./pipeline";

const TABLE_ROWS = 2000; // rows of a table on the page; the rest are counted below it
const NARROWEST = 48; // a column is not dragged narrower than this

type Sort = { column: number; down: boolean } | null;
type Kept = { sort: Sort; widths: Record<number, number> };
const NOTHING: Kept = { sort: null, widths: {} };

/** Where the order and the widths of one table are kept: under the titles of its columns, so
 *  the same table finds them again, and another table has its own. */
function keyOf(titles: string[]): string {
  let h = 5381;
  for (const ch of titles.join("\u001f")) h = ((h << 5) + h + ch.charCodeAt(0)) | 0;
  return `chartnet.table.${titles.length}.${(h >>> 0).toString(36)}`;
}

// The browser's storage may be closed to the page (a sandboxed frame, private browsing):
// the choice then lasts as long as the page does.
const held = new Map<string, Kept>();
function read(key: string): Kept {
  try {
    const text = window.localStorage.getItem(key);
    if (text) return { ...NOTHING, ...JSON.parse(text) };
  } catch {}
  return held.get(key) ?? NOTHING;
}
function write(key: string, kept: Kept): void {
  held.set(key, kept);
  try {
    if (kept.sort === null && !Object.keys(kept.widths).length) window.localStorage.removeItem(key);
    else window.localStorage.setItem(key, JSON.stringify(kept));
  } catch {}
}

/** The table itself: the titles stay in view while the rows scroll, and numbers stand to the
 *  right. A click on a title sorts by its column: up, down, then the order of the file again.
 *  The right edge of a title drags its column wider or narrower; a double click gives it back
 *  its own width. Both are remembered in the browser for this table. */
export function DataTable({ r }: { r: Recommendation }) {
  const titles = useMemo(() => r.titles.slice(0, r.width), [r]);
  const key = useMemo(() => keyOf(titles), [titles]);
  const number = titles.map((_, c) => r.measures.includes(c));
  const [kept, setKept] = useState<Kept>(() => read(key));
  useEffect(() => setKept(read(key)), [key]);
  const keep = (next: Kept) => {
    setKept(next);
    write(key, next);
  };

  const { sort, widths } = kept;
  const rows = useMemo(() => {
    if (!sort || sort.column >= titles.length) return r.grid;
    const c = sort.column;
    const numeric = r.measures.includes(c);
    const order = r.grid.map((row, i) => ({ row, i, n: numeric ? parseNumber(row[c]) : null }));
    order.sort((a, b) => {
      let d: number;
      if (numeric) {
        // cells without a number stay at the end, whichever way the column is sorted
        if (a.n === null || b.n === null) return a.n === b.n ? a.i - b.i : a.n === null ? 1 : -1;
        d = a.n - b.n;
      } else {
        const [x, y] = [a.row[c] ?? "", b.row[c] ?? ""];
        if (!x || !y) return x === y ? a.i - b.i : !x ? 1 : -1;
        d = x.localeCompare(y, undefined, { numeric: true, sensitivity: "base" });
      }
      return (sort.down ? -d : d) || a.i - b.i;
    });
    return order.map((o) => o.row);
  }, [r, sort, titles.length]);

  const sortBy = (c: number) =>
    keep({ ...kept, sort: sort?.column !== c ? { column: c, down: false } : sort.down ? null : { column: c, down: true } });

  // dragging the edge of a title
  const head = useRef<HTMLTableRowElement>(null);
  const drag = (c: number) => (e: React.PointerEvent<HTMLSpanElement>) => {
    e.preventDefault();
    e.stopPropagation();
    const grip = e.currentTarget;
    // from the first drag on every column has a width in pixels, so the others stay as they are
    const start: Record<number, number> = {};
    [...head.current!.children].forEach((th, i) => (start[i] = Math.round(th.getBoundingClientRect().width)));
    const x0 = e.clientX;
    let last = start;
    grip.setPointerCapture(e.pointerId);
    const move = (m: PointerEvent) => {
      last = { ...start, [c]: Math.max(NARROWEST, start[c] + m.clientX - x0) };
      setKept((k) => ({ ...k, widths: last }));
    };
    const up = () => {
      grip.removeEventListener("pointermove", move);
      grip.removeEventListener("pointerup", up);
      grip.removeEventListener("pointercancel", up);
      setKept((k) => {
        const next = { ...k, widths: last };
        write(key, next);
        return next;
      });
    };
    grip.addEventListener("pointermove", move);
    grip.addEventListener("pointerup", up);
    grip.addEventListener("pointercancel", up);
  };
  const release = (c: number) => (e: React.MouseEvent) => {
    e.stopPropagation();
    const { [c]: _, ...others } = widths;
    keep({ ...kept, widths: others });
  };
  const nudge = (c: number) => (e: React.KeyboardEvent<HTMLSpanElement>) => {
    if (e.key !== "ArrowLeft" && e.key !== "ArrowRight") return;
    e.preventDefault();
    const now = widths[c] ?? Math.round(e.currentTarget.parentElement!.getBoundingClientRect().width);
    keep({ ...kept, widths: { ...widths, [c]: Math.max(NARROWEST, now + (e.key === "ArrowRight" ? 16 : -16)) } });
  };

  const sized = Object.keys(widths).length > 0;
  const total = sized ? titles.reduce((sum, _, c) => sum + (widths[c] ?? 120), 0) : undefined;
  const changed = sort !== null || sized;
  const shown = rows.slice(0, TABLE_ROWS);
  return (
    <div className="card">
      <div className="table-scroll" tabIndex={0}>
        <table className={sized ? "data sized" : "data"} style={total ? { width: total, minWidth: "100%" } : undefined}>
          {sized && (
            <colgroup>
              {titles.map((_, c) => (
                <col key={c} style={widths[c] ? { width: widths[c] } : undefined} />
              ))}
            </colgroup>
          )}
          <thead>
            <tr ref={head}>
              {titles.map((title, c) => {
                const mine = sort?.column === c;
                return (
                  <th key={c} className={number[c] ? "num" : undefined} scope="col" aria-sort={mine ? (sort!.down ? "descending" : "ascending") : "none"}>
                    <button className="sort" onClick={() => sortBy(c)} title={`Sort by ${title}`}>
                      <span className="title">{title}</span>
                      <span className="arrow" aria-hidden="true">
                        {mine ? (sort!.down ? "▼" : "▲") : ""}
                      </span>
                    </button>
                    <span
                      className="grip"
                      role="separator"
                      aria-orientation="vertical"
                      aria-label={`Width of ${title}`}
                      tabIndex={0}
                      onPointerDown={drag(c)}
                      onDoubleClick={release(c)}
                      onKeyDown={nudge(c)}
                    />
                  </th>
                );
              })}
            </tr>
          </thead>
          <tbody>
            {shown.map((row, i) => (
              <tr key={i}>
                {titles.map((_, c) => (
                  <td key={c} className={number[c] ? "num" : undefined} title={row[c]}>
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
        {sort && ` · sorted by ${titles[sort.column]}, ${sort.down ? "largest first" : "smallest first"}`}
        {changed && (
          <>
            {" · "}
            <button className="link" onClick={() => keep(NOTHING)}>
              as in the file
            </button>
          </>
        )}
      </p>
    </div>
  );
}
