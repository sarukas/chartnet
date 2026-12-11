# chartnet

A neural network that reads the shape of a table and writes the part of a
Vega-Lite spec that depends on it. Nothing in it was trained: the
architecture, layers and every weight were chosen by hand, by an LLM acting
as designer, judge and tweaker.

This pass decides between two charts:

- a **line chart** for a series: a measure followed along time, or along
  another continuous dimension;
- a **bar chart**, with horizontal bars, for a snapshot: one result split by
  a dimension.

```
$ python3 python/pipeline.py tests/visual/cases/revenue_by_region.csv
{"mark": "bar", "encoding": {"y": {"type": "nominal"}}}

$ python3 python/pipeline.py tests/visual/cases/daily_readings.csv
{"mark": "line", "encoding": {"x": {"type": "temporal"}, "y": {"aggregate": "mean"}}}
```

![The test cases as rendered](tests/visual/out/contact.png)

## Terms

The **dimension** is the column that the measure is shown against: months,
regions, doses. The **measure** is the number that is shown. A line puts
the dimension on x. Horizontal bars put it on y, and the measure on x.

## The method

1. **Write the decision as a rule.**
   - Line if the dimension is temporal with at least 4 distinct values, or
     numeric with at least 12 distinct values. Otherwise bar.
   - The dimension goes on x under a line and on y under bars.
   - Its type is nominal for categories, temporal or quantitative under a
     line, and ordinal for dates or numbers under bars.
   - The measure is averaged if values of the dimension repeat.
2. **Compile the rule into a network.** Thresholds become ramp units,
   conjunctions become soft AND gates, and each spec value becomes a group
   of logits with one logit per allowed token. The crisp rule turns into a
   graded one: cases near a threshold get a confidence below 100%.
3. **Judge.** `python/prototype.py` runs the network against cases labelled
   by judgement (not by the rule) and against the rule on a grid, and prints
   every disagreement. `tests/visual/run.py` renders real CSV files, so the
   charts themselves can be looked at.
4. **Tweak the weights by hand** and repeat from 3.
5. **Port to Rust** once the Python version has settled.

Judging has changed the weights three times so far:

- Ramps centred exactly on a threshold tied at 50%, so the centres moved to
  sit between the last "bar" value and the first "line" value.
- "Price at 12 size steps for 2 brands" came out as bar, because a numeric
  dimension had to be nearly unique to count as a curve. That threshold was
  lowered from 0.5 to 0.15.
- Once the network could average the measure, and bars became horizontal,
  the rendered chart of spend by age (53 ages, 600 customers) was a wall of
  53 bars where the means form a plain curve. The uniqueness condition on
  curves was removed, with its two units.

## The network

5 inputs → 9 ReLU → 6 ReLU → 10 logits, 184 parameters, all in
[`python/prototype.py`](python/prototype.py).

| Input | Meaning |
| --- | --- |
| `temporal` | 1 if the dimension holds dates or times |
| `numeric` | 1 if the dimension holds numbers |
| `categorical` | 1 otherwise |
| `spread` | log2(distinct values) / 10, at most 1 |
| `uniqueness` | distinct values / rows |

- **Layer 1** makes threshold detectors. Two units `relu(k(v − t) + ½)` and
  `relu(k(v − t) − ½)` subtract to a ramp from 0 to 1 around `t`, of width
  `1/k`. There are three ramps: spread for temporal, spread for numeric, and
  one row per value. Three more units pass the type flags on.
- **Layer 2** has two AND gates of the form `relu(sum of n terms − (n − 1))`:
  *series* (temporal and enough points) and *curve* (numeric and enough
  points). It also carries forward the three types and the "one row per
  value" ramp.
- **Layer 3** writes the logits. They form four heads, each with its own
  softmax over the values that one place in the spec may take:

| Head | Tokens |
| --- | --- |
| `mark` | `bar`, `line` |
| dimension channel | `y`, `x` |
| dimension `type` | `nominal`, `ordinal`, `temporal`, `quantitative` |
| measure `aggregate` | `none`, `mean` |

The fragment is the most probable token of each head, written at its place
in the spec; `none` means the property is left out, and the measure takes
the channel that the dimension did not. The heads share the gates of
layer 2, so they cannot contradict each other: the mark is `line` exactly
when the dimension is on x with type `temporal` or `quantitative`.

Reading the CSV, describing the dimension column, and adding data and field
names to the fragment ([`python/pipeline.py`](python/pipeline.py)) is
ordinary code. Every threshold and decision is in the weights.

## Use

```
pip install numpy
python3 python/pipeline.py data.csv       # the fragment; dimension = first column, measure = second
python3 python/pipeline.py data.csv --dimension month --measure revenue
python3 python/pipeline.py data.csv --spec > chart.vl.json   # a complete spec with the data
```

## Test

```
python3 python/prototype.py        # judged cases and fidelity to the rule
pip install vl-convert-python
python3 tests/visual/run.py        # CSV -> network -> Vega-Lite -> PNG
```

The visual suite has twelve cases in [`tests/visual/cases.tsv`](tests/visual/cases.tsv):
two plain ones and ten chosen to mislead. For each it checks the four
tokens and renders `tests/visual/out/<case>.png`, plus the contact sheet
above. The PNG files are committed, so a change in a chart shows in a diff.

| Case | Trap |
| --- | --- |
| `dose_response_shuffled` | rows in random order; the line must follow the dose, not the file |
| `store_ids` | numbers that may be identifiers or a scale; the type is unclear, so a line is accepted |
| `year_totals` | years parse as numbers and as dates; three are a comparison, not a series |
| `ratings_raw` | numeric dimension with 5 values over 80 raw rows |
| `quarterly_signups` | "Q1 2024" is a date that Vega cannot parse unless it is normalised |
| `age_bands` | labels of digits and dashes, quoted `"1,204"`, a blank row, brackets in a header |
| `daily_readings` | 4 readings per day, D.M.YYYY dates, a dot in a header |
| `customer_ages` | 53 ages over 600 raw rows; only the means form a curve |
| `revenue_by_month_region_long` | a second dimension: 12 months × 4 regions, one row per pair (**known failure**) |
| `revenue_by_month_region_wide` | the same data with one column per region (**known failure**) |

The two last cases are marked `xfail`. The network sees one dimension
column and has no output for a second one, which the `series` column of
`cases.tsv` records. It still answers `line` on a temporal x, which is right
as far as it goes, but the four regions are lost:

- in the long format, 12 dates in 48 rows look like repeated measurements,
  so the regions are averaged into one line;
- in the wide format, only the first measure column is drawn.

## Rust port

`src/` holds a dependency-free Rust CLI of the **first** version of the
network, which only chose `bar` or `line`. It builds and its tests pass, but
it does not have the heads or the spec output yet. `tests/data/parity.tsv`
belongs to that version; do not regenerate it until the port catches up.

## Limits of this pass

- Only the dimension column is examined; the measure is assumed to be numeric.
- A second dimension is not seen: several series come out as one line.
- A numeric dimension with 12 or more values counts as a series, whether or
  not it is one. Identifiers that are numbers get a line.
- Dates are recognised by common spellings, not by a full parser. `3/5/2024`
  is read month first, `5.3.2024` day first.
- A single repeated value among more than 200 rows is not noticed, and the
  measure is then not aggregated.
- The aggregate is always the mean; whether a sum is meant cannot be seen
  from the shape.
- The judged cases and the visual cases were written by the same LLM that
  set the weights. They check the wiring; they are not independent evidence
  that the recommendations are right.
