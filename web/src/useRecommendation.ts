// The reactive entry point: a text in, the table and its charts out. The
// networks run in a worker beside the page; where a worker cannot start,
// they run on the page's own thread as they did before.
import { useEffect, useRef, useState } from "react";
import { Result, readText, recommendCharts } from "./charts";
import type { Table } from "./pipeline";
import type { Answer, Ask } from "./worker";

export type { ChartOption, Result } from "./charts";

export interface Charts {
  table: Table | null; // the clean table of the text that was read last
  result: Result;
  reading: boolean; // the text has changed and its charts are not there yet
  beside: boolean; // the networks run in a worker, not on the page's thread
}

const START_UP = 4000; // ms a worker has to say that it is there
const TYPING_PAUSE = 250; // ms without a keystroke before the networks read the text again

/** The charts for the text in a field. The text is read when the typing
 *  pauses, and the answer to an older text is dropped when a newer one has
 *  been sent. */
export function useCharts(text: string): Charts {
  const [state, setState] = useState<{ id: number; table: Table | null; result: Result }>({ id: -1, table: null, result: { status: "empty" } });
  const [read, setRead] = useState<string | null>(null); // the text whose charts are on show
  const [beside, setBeside] = useState(typeof Worker !== "undefined");
  const worker = useRef<Worker | null>(null);
  const asked = useRef({ id: 0, text: "" });

  useEffect(() => {
    if (!beside) return;
    let w: Worker;
    try {
      w = new Worker(new URL("./worker.ts", import.meta.url), { type: "module" });
    } catch {
      setBeside(false);
      return;
    }
    w.onerror = () => setBeside(false); // it could not be loaded or it broke: back to the page's thread
    // A worker that never says it is ready was not let in by the frame the page runs in.
    let ready = false;
    const patience = window.setTimeout(() => !ready && setBeside(false), START_UP);
    w.onmessage = (e: MessageEvent<Answer>) => {
      const answer = e.data;
      if (answer.kind === "ready") {
        ready = true;
        return;
      }
      if (answer.id !== asked.current.id) return; // the answer to an older text
      if (answer.kind === "failed") setBeside(false);
      else if (answer.kind === "result") {
        setState({ id: answer.id, table: answer.table, result: answer.result });
        setRead(asked.current.text);
      }
      else
        setState((was) => {
          if (was.id !== answer.id || was.result.status !== "ok") return was;
          const charts = was.result.charts.map((c, i) => (i === answer.index ? { ...c, spec: answer.spec } : c));
          return { ...was, result: { ...was.result, charts } };
        });
    };
    worker.current = w;
    return () => {
      window.clearTimeout(patience);
      worker.current = null;
      w.terminate();
    };
  }, [beside]);

  useEffect(() => {
    const timer = window.setTimeout(() => {
      const id = asked.current.id + 1;
      asked.current = { id, text };
      if (beside && worker.current) worker.current.postMessage({ id, text } satisfies Ask);
      else {
        const table = readText(text);
        setState({ id, table, result: recommendCharts(table) });
        setRead(text);
      }
    }, state.id < 0 ? 0 : TYPING_PAUSE);
    return () => window.clearTimeout(timer);
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [text, beside]);

  return { table: state.table, result: state.result, reading: read !== text, beside };
}
