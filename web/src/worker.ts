// The networks beside the page: a worker reads the table, so that a long
// one does not hold up the typing, the scrolling or the chart on show.
// It answers in two steps. First what the networks decided and the
// recommended chart; then the spec of each alternative, one at a time.
// A newer text that arrives in between is read instead of the rest.
import { chartsLater, readText } from "./charts";
import type { Result } from "./charts";
import type { Spec, Table } from "./pipeline";

export type Ask = { id: number; text: string };
export type Answer =
  | { id: number; kind: "result"; table: Table; result: Result }
  | { id: number; kind: "spec"; index: number; spec: Spec }
  | { id: number; kind: "failed"; message: string }
  | { id: -1; kind: "ready" };

const post = (answer: Answer) => (self as unknown as { postMessage(a: Answer): void }).postMessage(answer);
let waiting: Ask | null = null;
let current = -1;

post({ id: -1, kind: "ready" });

self.onmessage = (e: MessageEvent<Ask>) => {
  if (waiting === null) setTimeout(read, 0);
  waiting = e.data;
};

function read(): void {
  const { id, text } = waiting!;
  waiting = null;
  current = id;
  try {
    const table = readText(text);
    const [result, write] = chartsLater(table);
    post({ id, kind: "result", table, result });
    if (result.status !== "ok") return;
    let index = 1;
    const next = () => {
      if (current !== id || waiting !== null || index >= result.charts.length) return; // a newer text has come
      try {
        post({ id, kind: "spec", index, spec: write(index) });
      } catch (error) {
        post({ id, kind: "spec", index, spec: {} });
      }
      index += 1;
      setTimeout(next, 0);
    };
    setTimeout(next, 0);
  } catch (error) {
    post({ id, kind: "failed", message: String(error) });
  }
}
