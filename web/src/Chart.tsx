import { useEffect, useRef, useState } from "react";
import embed from "vega-embed";
import { expressionInterpreter } from "vega-interpreter";
import type { Spec } from "./pipeline";

/** Draws a Vega-Lite spec, and draws again when the spec changes. */
export function Chart({ spec }: { spec: Spec }) {
  const ref = useRef<HTMLDivElement>(null);
  const [error, setError] = useState<string | null>(null);
  useEffect(() => {
    let done = false;
    let finalize = () => {};
    // The interpreter evaluates Vega's expressions without eval, so the page
    // also runs where a content security policy forbids it.
    embed(ref.current!, spec as any, { actions: false, renderer: "svg", ast: true, expr: expressionInterpreter })
      .then((result) => {
        if (done) result.finalize();
        else finalize = result.finalize;
        setError(null);
      })
      .catch((e) => !done && setError(String(e.message ?? e)));
    return () => {
      done = true;
      finalize();
    };
  }, [spec]);
  return (
    <>
      <div ref={ref} className="chart" />
      {error && <p className="note">This chart could not be drawn: {error}</p>}
    </>
  );
}
