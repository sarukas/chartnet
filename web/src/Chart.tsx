import { useEffect, useRef, useState } from "react";
import embed from "vega-embed";
import { expressionInterpreter } from "vega-interpreter";
import type { Spec } from "./pipeline";

const NARROW = 560; // below this the legend goes under the chart
const TOOLTIP_STAYS = 4000; // milliseconds a hover stays open after a touch
const MIN_PANEL = 90; // panels side by side do not shrink below this; the card scrolls instead

/** How many panels stand side by side. */
function panelsAcross(spec: Spec): number {
  const field = spec.encoding?.column?.field;
  if (!field) return 1;
  return Math.max(1, new Set((spec.data?.values ?? []).map((v: Spec) => v[field])).size);
}

/** The spec as it is drawn here. The networks decide what the chart is;
 *  this only fits it to the page: a single view takes the width of its
 *  container, and on a narrow page the legend moves below. */
function fitted(spec: Spec, narrow: boolean, panelWidth: number | null): Spec {
  // Axis labels that would touch are thinned out: 1,000 and 1,200 need a gap.
  const out: Spec = { ...spec, config: { ...spec.config, axis: { labelSeparation: 6, ...spec.config?.axis } } };
  if (narrow) out.config = { ...out.config, legend: { orient: "bottom", direction: "horizontal", columns: 3, ...spec.config?.legend } };
  if (spec.layer && spec.layer[0].mark !== "rect") return out; // the table keeps its column step; a matrix fills the width
  if (panelWidth !== null) out.width = panelWidth;
  else out.width = "container";
  return out;
}

/** Draws a Vega-Lite spec across the width of the page, and draws again
 *  when the spec or the width changes. */
export function Chart({ spec }: { spec: Spec }) {
  const card = useRef<HTMLDivElement>(null);
  const target = useRef<HTMLDivElement>(null);
  const [width, setWidth] = useState(0);
  const [error, setError] = useState<string | null>(null);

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

  const enc = spec.encoding ?? {};
  const faceted = !spec.layer && ("row" in enc || "column" in enc);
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
      embed(target.current!, fitted(spec, narrow, panelWidth) as any, {
        actions: false,
        renderer: "svg",
        ast: true,
        expr: expressionInterpreter,
      });
    (async () => {
      let result = await draw(faceted ? spec.width : null);
      if (faceted && !done) {
        // Panels have no "container" width in Vega-Lite: draw, see how much
        // room is left over or missing, and share it among the panels.
        const drawn = target.current!.querySelector("svg")!.getBoundingClientRect().width;
        const better = Math.max(MIN_PANEL, Math.floor(spec.width + (width - drawn) / panelsAcross(spec)));
        if (Math.abs(better - spec.width) > 4) {
          result.finalize();
          result = await draw(better);
        }
      }
      if (done) result.finalize();
      else finalize = result.finalize;
      setError(null);
    })().catch((e) => !done && setError(String(e.message ?? e)));
    return () => {
      done = true;
      finalize();
    };
  }, [spec, narrow, drawnFor, width > 0]);

  return (
    <div className="card" ref={card}>
      <div className="fit">
        <div ref={target} className="chart" />
      </div>
      {error && <p className="note">This chart could not be drawn: {error}</p>}
    </div>
  );
}
