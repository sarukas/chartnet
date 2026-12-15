// The hover of a chart. Vega shows a tooltip when the pointer is exactly on a mark: on the two
// pixels of a line, on a point. Here the pointer only has to be in the plot: the mark nearest
// to it answers, and a ring shows which one that is. A bar answers along its whole row or
// column, a cell or an area on a map where the pointer is inside it; such a mark is outlined.
// Code: how the page is used, with no decision about the data in it.
import { Handler } from "vega-tooltip";

type Item = any;
type Target = {
  item: Item;
  // in the coordinates of the whole drawing
  x: number;
  y: number;
  box: [number, number, number, number] | null; // x1, y1, x2, y2: a mark with an extent
  plot: [number, number, number, number]; // the panel the mark stands in
};

const LONGEST = 90; // characters of a value the hover shows; the rest is cut to an ellipsis
const KEY = 24; // characters of a name in the hover, cut in the middle so that its start and end stay
const MOST = 14; // rows the hover shows; the rest are counted
const BESIDE = 28; // pixels outside a panel at which its marks still answer
const POINTS = new Set(["symbol", "line", "area", "trail"]);

/** The text of the drawing under the pointer, if it was cut short with an ellipsis. */
export function cutText(target: EventTarget | null): string | null {
  const text = (target as Element | null)?.closest?.("text");
  const said = text?.textContent ?? "";
  return said.includes("…") ? said : null;
}

/** The hover's text, cut to fit: a long value ends in an ellipsis, and past MOST rows the rest are counted. */
function brief(tooltip: unknown): unknown {
  const cut = (v: unknown) => {
    const text = typeof v === "string" ? v : v !== null && typeof v === "object" ? JSON.stringify(v) : v;
    return typeof text === "string" && text.length > LONGEST ? text.slice(0, LONGEST - 1).trimEnd() + "…" : text;
  };
  if (tooltip === null || typeof tooltip !== "object" || Array.isArray(tooltip)) return cut(tooltip);
  const rows = Object.entries(tooltip as Record<string, unknown>);
  const out: Record<string, unknown> = {};
  for (const [key, value] of rows.slice(0, MOST)) {
    const name = key.length > KEY ? key.slice(0, Math.ceil((KEY - 1) / 2)) + "…" + key.slice(key.length - Math.floor((KEY - 1) / 2)) : key;
    out[name in out ? key : name] = cut(value); // two names alike once cut keep their whole names
  }
  if (rows.length > MOST) out["…"] = `${rows.length - MOST} more`;
  return out;
}

/** Every mark of the drawing that has something to say, with its place. */
function targets(view: any): Target[] {
  const out: Target[] = [];
  const walk = (mark: any, ox: number, oy: number, plot: Target["plot"]) => {
    if (!mark?.items) return;
    if (mark.marktype === "group") {
      for (const group of mark.items) {
        const gx = ox + (group.x ?? 0);
        const gy = oy + (group.y ?? 0);
        // a group with a size of its own is a panel; one without (a layer) stays in its parent's
        const inner: Target["plot"] = group.width && group.height ? [gx, gy, gx + group.width, gy + group.height] : plot;
        for (const child of group.items ?? []) walk(child, gx, gy, inner);
      }
      return;
    }
    if (mark.interactive === false || mark.marktype === "text") return; // the number in a cell leaves the answer to its cell
    for (const item of mark.items) {
      if (item.tooltip === undefined || item.tooltip === null) continue;
      if (item.opacity === 0 && item.fillOpacity === undefined) continue;
      const b = item.bounds;
      if (POINTS.has(mark.marktype) && typeof item.x === "number" && typeof item.y === "number") {
        if (item.defined === false || Number.isNaN(item.x) || Number.isNaN(item.y)) continue;
        out.push({ item, x: ox + item.x, y: oy + item.y, box: null, plot });
      } else if (b && Number.isFinite(b.x1) && b.x2 >= b.x1) {
        const box: Target["box"] = [ox + b.x1, oy + b.y1, ox + b.x2, oy + b.y2];
        out.push({ item, x: (box[0] + box[2]) / 2, y: (box[1] + box[3]) / 2, box, plot });
      }
    }
  };
  // the drawing stands in its frame behind the padding of the view and the room of its axes
  const [x0, y0] = view.origin();
  const padding = view.padding();
  walk(view.scenegraph().root, x0 + (padding.left ?? 0), y0 + (padding.top ?? 0), [-Infinity, -Infinity, Infinity, Infinity]);
  return out;
}

/** The mark that answers for a pointer at (x, y): one the pointer is inside, else a bar whose
 *  row or column the pointer is in, else the nearest in the same panel. */
function nearest(all: Target[], x: number, y: number): Target | null {
  let best: Target | null = null;
  let bestRank = Infinity;
  let bestDistance = Infinity;
  for (const t of all) {
    const [px1, py1, px2, py2] = t.plot;
    // between two panels, and just outside one, the nearest panel still answers
    const outside = Math.hypot(Math.max(px1 - x, 0, x - px2), Math.max(py1 - y, 0, y - py2));
    if (outside > BESIDE) continue;
    let rank = outside > 0 ? 12 : 2;
    let d: number;
    if (t.box) {
      const dx = Math.max(t.box[0] - x, 0, x - t.box[2]);
      const dy = Math.max(t.box[1] - y, 0, y - t.box[3]);
      d = Math.hypot(dx, dy);
      rank += d === 0 ? -2 : dx === 0 || dy === 0 ? -1 : 0;
      if (d === 0) d = (t.box[2] - t.box[0]) * (t.box[3] - t.box[1]); // the smallest mark the pointer is inside
    } else {
      d = Math.hypot(t.x - x, t.y - y);
    }
    if (rank < bestRank || (rank === bestRank && d < bestDistance)) [best, bestRank, bestDistance] = [t, rank, d];
  }
  return best;
}

/** Turns the hover on for a drawn chart, and returns what turns it off again. */
export function hover(view: any, container: HTMLElement): () => void {
  const handler = new Handler();
  let all: Target[] | null = null;
  let shown: Item = null;
  let outlined: Element | null = null;
  let frame = 0;
  // a bar, a cell, a slice or an area: the shape itself is outlined (the SVG renderer keeps its element on the item)
  const outline = (element: Element | null) => {
    if (outlined === element) return;
    outlined?.classList.remove("hovered");
    outlined = element;
    outlined?.classList.add("hovered");
  };
  const ring = document.createElement("div");
  ring.className = "hover-ring";
  ring.hidden = true;
  container.appendChild(ring);

  const hide = (event: Event) => {
    if (shown) handler.call(view, event as MouseEvent, shown, null);
    shown = null;
    ring.hidden = true;
    outline(null);
  };
  const move = (event: PointerEvent) => {
    if (cutText(event.target)) return hide(event); // a cut name says its whole name instead
    if (event.pointerType === "touch" && event.type === "pointermove") return; // a finger scrolls; its touch is a pointerdown
    cancelAnimationFrame(frame);
    frame = requestAnimationFrame(() => {
      const svg = container.querySelector("svg");
      if (!svg) return;
      all ??= targets(view);
      const frameOf = svg.getBoundingClientRect();
      const t = nearest(all, event.clientX - frameOf.left, event.clientY - frameOf.top);
      if (!t) return hide(event);
      shown = t.item;
      handler.call(view, event, t.item, brief(t.item.tooltip));
      const own = container.getBoundingClientRect();
      ring.hidden = t.box !== null;
      outline(t.box !== null ? (t.item._svg ?? null) : null);
      ring.style.left = `${frameOf.left - own.left + t.x}px`;
      ring.style.top = `${frameOf.top - own.top + t.y}px`;
    });
  };
  // the places of the marks change when the chart is drawn anew: a click on the legend, a new size
  const stale = () => (all = null);
  view.addResizeListener(stale);
  container.addEventListener("pointermove", move);
  container.addEventListener("pointerdown", move);
  container.addEventListener("pointerleave", hide);
  container.addEventListener("click", stale);
  return () => {
    cancelAnimationFrame(frame);
    container.removeEventListener("pointermove", move);
    container.removeEventListener("pointerdown", move);
    container.removeEventListener("pointerleave", hide);
    container.removeEventListener("click", stale);
    view.removeResizeListener(stale);
    outline(null);
    ring.remove();
    document.getElementById("vg-tooltip-element")?.classList.remove("visible");
  };
}
