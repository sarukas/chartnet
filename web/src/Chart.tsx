import { useEffect, useMemo, useRef, useState } from "react";
import embed from "vega-embed";
import { expressionInterpreter } from "vega-interpreter";
import { cutText, hover } from "./hover";
import type { Spec } from "./pipeline";

const NARROW = 560; // below this the legend goes under the chart
const TOOLTIP_STAYS = 4000; // milliseconds a hover stays open after a touch
const MIN_PANEL = 90; // panels side by side do not shrink below this; the card scrolls instead
const TALLEST = 460; // a chart that grows with the page does not grow taller than this
const TALLEST_PANEL = 320; // nor does one panel among several
const TALLEST_MAP = 620; // a map alone; one of several maps is as tall as a chart
const GUESS = 200;
const TITLE_CHAR = 7; // pixels a character of an axis title takes, at Vega's 11px bold, with a margin
const LEGEND_CHARS = 26; // characters of a legend's title or a panel header

/** A long name cut in the middle, so that its start and its end both stay: "input_price_per_1m_tokens" in
 *  12 characters is "input_…tokens". */
export function middle(text: string, most: number): string {
  most = Math.max(5, Math.floor(most));
  if (text.length <= most) return text;
  const head = Math.ceil((most - 1) / 2);
  return text.slice(0, head) + "…" + text.slice(text.length - (most - 1 - head));
}

const HEADER_CHAR = 6.5; // pixels a character of a panel header takes, at Vega's 11px bold
const LABEL_CHARS = 30; // characters of a name on an axis of names or in a legend

/** A number on an axis written with needless zeros, as on a scale of one value ("1.000000"), is written short. */
const TRIM = "indexof(datum.label, '.') >= 0 && length(datum.label) > 6 ? format(datum.value, '~r') : datum.label";

/** A Vega expression that cuts a label in the middle, as middle() does. */
const middleExpr = (most: number) => {
  most = Math.max(5, Math.floor(most));
  const head = Math.ceil((most - 1) / 2);
  return `length(datum.label) > ${most} ? substring(datum.label, 0, ${head}) + '…' + substring(datum.label, length(datum.label) - ${most - 1 - head}) : datum.label`;
};

/** Every title of an axis, a legend or a panel cut to the room it has: an axis the length of its side, a
 *  legend or a header a fixed number of characters. The hover keeps the whole names. */
function shortTitles(spec: Spec, width: number, height: number): void {
  const w = typeof spec.width === "number" ? spec.width : width;
  const h = typeof spec.height === "number" ? spec.height : height;
  const cut = (channel: Spec | undefined, most: number) => {
    if (!channel || typeof channel !== "object" || Array.isArray(channel)) return;
    if (typeof channel.title === "string") channel.title = middle(channel.title, most);
    else if (channel.title === undefined && typeof channel.field === "string" && channel.field.length > most) channel.title = middle(channel.field, most);
  };
  const enc = spec.encoding ?? {};
  cut(enc.x, w / TITLE_CHAR);
  cut(enc.y, h / TITLE_CHAR);
  for (const c of ["x2", "y2", "color", "fill", "stroke", "size", "shape", "opacity", "row", "column", "facet"]) cut(enc[c], LEGEND_CHARS);
  if (spec.facet) for (const c of ["row", "column"]) cut(spec.facet[c], LEGEND_CHARS);
  if (spec.facet?.field) cut(spec.facet, LEGEND_CHARS);
  for (const part of [...(spec.layer ?? []), ...(spec.concat ?? []), ...(spec.hconcat ?? []), ...(spec.vconcat ?? []), ...(spec.spec ? [spec.spec] : [])]) shortTitles(part, w, h);
} // the width a view is first drawn at, where the spec gives it none in pixels

const composed = (spec: Spec) => "concat" in spec || "hconcat" in spec || "vconcat" in spec || "repeat" in spec || "facet" in spec;
const distinct = (spec: Spec, data: Spec | undefined, field: string | undefined) =>
  field ? Math.max(1, new Set(((spec.data ?? data)?.values ?? []).map((v: Spec) => v[field])).size) : 1;

/** The views that carry a width: the spec itself, or the panels it is put together from. */
function views(spec: Spec): Spec[] {
  if (spec.vconcat || spec.hconcat || spec.concat) return (spec.vconcat ?? spec.hconcat ?? spec.concat).flatMap(views);
  if (spec.spec) return views(spec.spec);
  return [spec];
}

/** How many panels stand side by side. */
function panelsAcross(spec: Spec, data?: Spec): number {
  data = spec.data ?? data;
  if (spec.vconcat) return Math.max(...spec.vconcat.map((part: Spec) => panelsAcross(part, data)));
  if (spec.hconcat) return spec.hconcat.reduce((n: number, part: Spec) => n + panelsAcross(part, data), 0);
  if (spec.concat) return Math.min(spec.columns ?? spec.concat.length, spec.concat.length);
  if (spec.repeat) return Array.isArray(spec.repeat) ? Math.min(spec.columns ?? spec.repeat.length, spec.repeat.length) : (spec.repeat.column?.length ?? 1);
  if (spec.facet) {
    const wrapped = spec.facet.field ? Math.min(spec.columns ?? Infinity, distinct(spec, data, spec.facet.field)) : 1;
    return wrapped * distinct(spec, data, spec.facet.column?.field);
  }
  return distinct(spec, data, spec.encoding?.column?.field);
}

/** One view at a width in pixels. A map keeps its scale to the height it may take and shows
 *  more of its surroundings to either side; a square panel stays square while it is not too tall. */
function sized(view: Spec, width: number, alone: boolean): void {
  const before = typeof view.width === "number" ? view.width : null;
  if (view.projection && before && typeof view.height === "number" && view.projection.translate) {
    const f = Math.max(0.2, Math.min(width / before, (alone ? TALLEST_MAP : TALLEST) / view.height));
    const height = Math.round(view.height * f);
    view.projection = { ...view.projection, scale: view.projection.scale * f, translate: [width / 2, height / 2], clipExtent: [[0, 0], [width, height]] };
    view.height = height;
  } else if (before && view.height === before) {
    view.height = Math.round(Math.max(Math.min(before, width), Math.min(width, TALLEST_PANEL))); // panels stacked down the page keep their height
  }
  view.width = width;
  // the name of an axis has the room of its panel as the panel is drawn here
  for (const [axis, room] of [["x", width], ["y", view.height]] as [string, unknown][]) {
    const guide = view.encoding?.[axis]?.axis;
    if (guide?.titleLimit && typeof room === "number") guide.titleLimit = room + 8;
  }
}

/** The spec as it is drawn here. The networks decide what the chart is;
 *  this only fits it to the page: every chart takes the whole width of its
 *  container, and on a narrow page the legend moves below. A single view
 *  follows the container by itself (`panelWidth` null); the views of a
 *  chart in panels are given their width in pixels. */
function fitted(spec: Spec, narrow: boolean, panelWidth: number | null, room: number): Spec {
  // Axis labels that would touch are thinned out: 1,000 and 1,200 need a gap.
  const { data, ...rest } = spec;
  const out: Spec = { ...structuredClone(rest), ...(data ? { data } : {}) };
  out.config = { ...out.config, axis: { labelSeparation: 6, ...out.config?.axis } };
  // Long names on an axis of names, in a legend or over a panel are cut in the middle, to the room they have
  out.config.axisDiscrete = { labelExpr: middleExpr(LABEL_CHARS), ...out.config.axisDiscrete };
  out.config.legend = { labelExpr: middleExpr(LABEL_CHARS), ...out.config.legend };
  const numbers = out.config.axisQuantitative?.labelExpr as string | undefined;
  out.config.axisQuantitative = {
    ...out.config.axisQuantitative,
    // the label that the spec's own expression falls back to is the one trimmed
    labelExpr: numbers ? numbers.replace(/datum\.label(?![\s\S]*datum\.label)/, `(${TRIM})`) : TRIM,
  };
  out.config.header = { labelExpr: middleExpr((panelWidth ?? room) / HEADER_CHAR), ...out.config.header };
  if (narrow) out.config = { ...out.config, legend: { orient: "bottom", direction: "horizontal", columns: 3, ...out.config.legend } };
  if (narrow && out.concat && out.columns > 2) out.columns = 2; // panels that wrap stand two abreast on a phone
  if (panelWidth === null) {
    out.width = "container";
    // two numbers against each other, or a number along an axis, grow taller with the page
    const upright = out.height === undefined && [out, ...(out.layer ?? [])].some((v: Spec) => v.encoding?.y?.type === "quantitative");
    if (typeof out.height === "number" || upright) out.height = Math.round(Math.max(out.height ?? GUESS, Math.min(TALLEST, room * 0.42)));
    shortTitles(out, room, typeof out.height === "number" ? out.height : GUESS);
    return out;
  }
  const all = views(out);
  for (const view of all) sized(view, panelWidth, !composed(out));
  shortTitles(out, panelWidth, GUESS);
  return out;
}

/** Whether Vega-Lite can size the chart to its container by itself: one view, no panels, no map. */
const followsContainer = (spec: Spec) => !composed(spec) && !spec.projection && !("row" in (spec.encoding ?? {})) && !("column" in (spec.encoding ?? {}));

/** A note that stays in sight while the networks or the drawing are at work. */
export function Working({ text }: { text: string }) {
  return (
    <div className="working" role="status" aria-live="polite">
      <span>{text}</span>
    </div>
  );
}

/** Every text in a spec, its data included: the names that a cut label was cut from. */
function texts(spec: unknown, out = new Set<string>()): Set<string> {
  if (out.size > 50000) return out;
  if (typeof spec === "string") out.add(spec);
  else if (Array.isArray(spec)) for (const v of spec) texts(v, out);
  else if (spec && typeof spec === "object") for (const v of Object.values(spec)) texts(v, out);
  return out;
}

/** The whole name that a label cut with an ellipsis stands for: the text that begins and ends as it does. */
function wholeName(cut: string, all: Set<string>): string | null {
  const at = cut.indexOf("…");
  const head = cut.slice(0, at);
  const tail = cut.slice(at + 1);
  let found: string | null = null;
  for (const t of all)
    if (t.length > cut.length - 1 && t.startsWith(head) && t.endsWith(tail) && t !== cut) {
      if (found !== null && found !== t) return found.length <= t.length ? found : t; // several fit: the shortest
      found = t;
    }
  return found;
}

/** Draws a Vega-Lite spec across the width of the page, and draws again
 *  when the spec or the width changes. */
export function Chart({ spec }: { spec: Spec }) {
  const card = useRef<HTMLDivElement>(null);
  const target = useRef<HTMLDivElement>(null);
  const [width, setWidth] = useState(0);
  const [error, setError] = useState<string | null>(null);
  const [drawing, setDrawing] = useState(true);
  const [name, setName] = useState<{ text: string; x: number; y: number } | null>(null);
  const all = useMemo(() => texts(spec), [spec]);
  // A name cut short says its whole name under the pointer
  const pointed = (e: React.PointerEvent) => {
    const cut = cutText(e.target);
    const whole = cut ? wholeName(cut, all) : null;
    if (!whole) return name && setName(null);
    const box = card.current!.getBoundingClientRect();
    setName({ text: whole, x: e.clientX - box.left, y: e.clientY - box.top });
  };

  useEffect(() => {
    const observer = new ResizeObserver(() => setWidth(Math.round(target.current!.parentElement!.clientWidth)));
    observer.observe(card.current!);
    return () => observer.disconnect();
  }, []);

  // A finger never leaves a mark as a mouse does, so on a touch screen the
  // hover would stay open. Every touch closes it first; a touch on a mark
  // then opens the one of that mark. It also closes when the page scrolls,
  // and by itself after a few seconds.
  useEffect(() => {
    let timer = 0;
    const hide = () => document.getElementById("vg-tooltip-element")?.classList.remove("visible");
    const touched = () => {
      hide();
      window.clearTimeout(timer);
      timer = window.setTimeout(hide, TOOLTIP_STAYS);
    };
    document.addEventListener("touchstart", touched, { capture: true, passive: true });
    window.addEventListener("scroll", hide, { capture: true, passive: true });
    return () => {
      window.clearTimeout(timer);
      document.removeEventListener("touchstart", touched, { capture: true });
      window.removeEventListener("scroll", hide, { capture: true });
    };
  }, []);

  const faceted = !followsContainer(spec);
  const narrow = width > 0 && width < NARROW;
  // A single view follows its container by itself; panels are sized here.
  const drawnFor = faceted ? width : 0;

  useEffect(() => {
    if (!width) return;
    let done = false;
    let finalize = () => {};
    // The interpreter evaluates Vega's expressions without eval, so the page
    // also runs where a content security policy forbids it.
    const draw = (panelWidth: number | null) =>
      embed(target.current!, fitted(spec, narrow, panelWidth, width) as any, {
        actions: false,
        tooltip: () => {}, // the hover is our own: the nearest mark answers. A handler that does nothing keeps the browser's own title tooltip away
        renderer: "svg",
        ast: true,
        expr: expressionInterpreter,
      });
    setDrawing(true);
    // Vega draws on the page's thread: wait for the note to be painted before a long drawing starts
    const painted = () => new Promise<void>((go) => requestAnimationFrame(() => setTimeout(go, 0)));
    (async () => {
      await painted();
      if (done) return;
      const first = views(spec)[0].width;
      const start = typeof first === "number" ? first : GUESS;
      let result = await draw(faceted ? start : null);
      // Panels have no "container" width in Vega-Lite: draw, see how much
      // room is left over or missing, and share it among the panels. The
      // labels of an axis change with its width, so this is done up to
      // three times, until the chart is as wide as its card.
      const across = faceted ? panelsAcross(fitted(spec, narrow, start, width)) : 1;
      for (let at = start, pass = 0; faceted && !done && pass < 3; pass++) {
        const drawn = target.current!.querySelector("svg")!.getBoundingClientRect().width;
        const better = Math.max(Math.min(MIN_PANEL, start), Math.floor(at + (width - drawn) / across));
        if (Math.abs(better - at) <= 2) break;
        result.finalize();
        result = await draw((at = better));
      }
      if (done) result.finalize();
      else {
        const unhover = hover(result.view, target.current!);
        const drawing = result;
        finalize = () => {
          unhover();
          drawing.finalize();
        };
      }
      setError(null);
    })()
      .catch((e) => !done && setError(String(e.message ?? e)))
      .finally(() => !done && setDrawing(false));
    return () => {
      done = true;
      finalize();
    };
  }, [spec, narrow, drawnFor, width > 0]);

  return (
    <div className={drawing ? "card busy" : "card"} ref={card} onPointerMove={pointed} onPointerLeave={() => setName(null)}>
      {drawing && <Working text="Drawing…" />}
      <div className={drawing ? "fit stale" : "fit"}>
        <div ref={target} className="chart" />
      </div>
      {name && (
        <div className="whole-name" role="tooltip" style={{ left: name.x, top: name.y }}>
          {name.text}
        </div>
      )}
      {error && <p className="note">This chart could not be drawn: {error}</p>}
    </div>
  );
}
