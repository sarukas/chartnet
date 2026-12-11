// Every case of the visual test suite, written by python/export.py from
// tests/visual/cases.tsv: a new case there is a new sample here. `why`
// says what the case is about, and so what to look for in the chart.
import samples from "./samples.json";

export interface Sample {
  name: string;
  why: string;
  text: string;
}

export const SAMPLES: Sample[] = samples;
