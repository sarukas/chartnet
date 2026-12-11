# chartnet

A neural network that reads the shape of a table and writes the part of a
Vega-Lite spec that depends on it. Nothing in it was trained: the
architecture, layers and every weight were chosen by hand, by an LLM acting
as designer, judge and tweaker.

This pass decides between two charts, and whether to split them by colour:

- a **line chart** for a series: a measure followed along time, or along
  another continuous dimension;
- a **bar chart**, with horizontal bars, for a snapshot: one result split by
  a dimension;
- **colour** when the table holds a second dimension, such as one line per
  region.

```
$ python3 python/pipeline.py tests/visual/cases/revenue_by_region.csv
{"mark": "bar", "encoding": {"y": {"type": "nominal"}}}

$ python3 python/pipeline.py tests/visual/cases/daily_readings.csv
{"mark": "line", "encoding": {"x": {"type": "temporal"}, "y": {"aggregate": "mean"}}}

$ python3 python/pipeline.py tests/visual/cases/revenue_by_month_region_long.csv
{"mark": "line", "encoding": {"x": {"type": "temporal"}, "color": {"type": "nominal"}}}
```

![The test cases as rendered](tests/visual/out/contact.png)

## Terms

The **dimension** is the column that the measure is shown against: months,
regions, doses. The **measure** is the number that is shown. A line puts
the dimension on x. Horizontal bars put it on y, and the measure on x.

A second dimension arrives in one of two layouts. In a **long** table it is
a column of its own, the **series** column (`month, region, revenue`). In a
**wide** table it is spread over several measure columns
(`month, north, south, east`).

## The method

1. **Write the decision as a rule.**
   - Line if the dimension is temporal with at least 4 distinct values, or
     numeric with at least 12 distinct values. Otherwise bar.
   - The dimension goes on x under a line and on y under bars.
   - Its type is nominal for categories, temporal or quantitative under a
     line, and ordinal for dates or numbers under bars.
   - Colour is by the series column if it has 2 to 10 values and the
     values of the dimension repeat. Failing that, colour is by measure
     column if there are 2 to 10 of them. Otherwise there is no colour.
   - The measure is averaged if several rows fall on one mark: values of
     the dimension repeat, or under colour by series, pairs of dimension
     and series repeat.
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

Judging has changed the network four times so far:

- Ramps centred exactly on a threshold tied at 50%, so the centres moved to
  sit between the last "bar" value and the first "line" value.
- "Price at 12 size steps for 2 brands" came out as bar, because a numeric
  dimension had to be nearly unique to count as a curve. That threshold was
  lowered from 0.5 to 0.15.
- Once the network could average the measure, and bars became horizontal,
  the rendered chart of spend by age (53 ages, 600 customers) was a wall of
  53 bars where the means form a plain curve. The uniqueness condition on
  curves was removed, with its two units.
- A table of 12 months for 4 regions came out as one line: the average of
  the regions in the long layout, the first region alone in the wide one.
  The network could not see the other columns. It got four inputs that
  describe them and a head for colour.

## The network

9 inputs → 20 ReLU → 9 ReLU → 13 logits, 520 parameters, most of them
zero, all in [`python/prototype.py`](python/prototype.py).

| Input | Meaning |
| --- | --- |
| `temporal` | 1 if the dimension holds dates or times |
| `numeric` | 1 if the dimension holds numbers |
| `categorical` | 1 otherwise |
| `spread` | log2(distinct values of the dimension) / 10, at most 1 |
| `uniqueness` | distinct values of the dimension / rows |
| `series` | 1 if another column holds categories (the series candidate) |
| `series_spread` | log2(distinct values of the candidate) / 10 |
| `pair_unique` | distinct pairs of dimension and candidate / rows |
| `measures` | log2(number of measure columns) / 10 |

- **Layer 1** makes threshold detectors. Two units `relu(k(v − t) + ½)` and
  `relu(k(v − t) − ½)` subtract to a ramp from 0 to 1 around `t`, of width
  `1/k`. There are eight ramps: enough dates, enough numbers, one row per
  dimension value, one row per pair, and "several" and "too many" for both
  the series and the measure columns. Four more units pass flags on.
- **Layer 2** has five AND gates of the form `relu(sum of n terms − (n − 1))`:
  - *line over time*: temporal and enough points;
  - *curve*: numeric and enough points;
  - *series*: a candidate with several but not too many values, on a
    dimension whose values repeat;
  - *exact*: series, and one row per pair;
  - *wide*: several but not too many measure columns.

  It also carries forward the three types and the "one row per dimension
  value" ramp.
- **Layer 3** writes the logits. They form five heads, each with its own
  softmax over the values that one place in the spec may take:

| Head | Tokens |
| --- | --- |
| `mark` | `bar`, `line` |
| dimension channel | `y`, `x` |
| dimension `type` | `nominal`, `ordinal`, `temporal`, `quantitative` |
| measure `aggregate` | `none`, `mean` |
| `color` | `none`, `series`, `measures` |

The fragment is the most probable token of each head, written at its place
in the spec. `none` means the property is left out, and the measure takes
the channel that the dimension did not. `series` adds a nominal colour
channel for the series column. `measures` adds a `fold` transform, which
turns the measure columns into the pair (`key`, `value`), and colours by
`key`; the column names are put into the fold when the full spec is
written.

The heads share the gates of layer 2, so they cannot contradict each
other: the mark is `line` exactly when the dimension is on x with type
`temporal` or `quantitative`, and the measure is left unaggregated under
colour by series only if each pair has one row.

Reading the CSV, describing its columns, and adding data and field
names to the fragment ([`python/pipeline.py`](python/pipeline.py)) is
ordinary code. Every threshold and decision is in the weights.

## Use

```
pip install numpy
python3 python/pipeline.py data.csv       # the fragment; dimension = first column
python3 python/pipeline.py data.csv --dimension month --measure revenue --series region
python3 python/pipeline.py data.csv --spec > chart.vl.json   # a complete spec with the data
```

Unless they are named, the measures are the other numeric columns and the
series candidate is the first other column that holds categories.

## Test

```
python3 python/prototype.py        # judged cases and fidelity to the rule
pip install vl-convert-python
python3 tests/visual/run.py        # CSV -> network -> Vega-Lite -> PNG
```

The visual suite has seventeen cases in [`tests/visual/cases.tsv`](tests/visual/cases.tsv):
two plain ones and fifteen chosen to mislead. For each it checks the five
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
| `revenue_by_month_region_long` | 12 months × 4 regions, one row per pair: repeated dates that are not repeated measurements |
| `revenue_by_month_region_wide` | the same data with one column per region; must give the same chart |
| `invoices_by_month_region` | several invoices per month and region, shuffled: colour and average |
| `revenue_by_region_product` | a snapshot with a second dimension |
| `orders_log` | the text column is an identifier with one value per row, not a series |
| `monthly_with_quarter_label` | a label on unique dates; colouring by it would cut the line into pieces |
| `revenue_by_month_12_countries` | 12 series are too many colours; falls back to one averaged line |

All seventeen come out as expected.

## Rust port

`src/` holds a dependency-free Rust CLI of the **first** version of the
network, which only chose `bar` or `line`. It builds and its tests pass, but
it does not have the heads or the spec output yet. `tests/data/parity.tsv`
belongs to that version; do not regenerate it until the port catches up.

## Limits of this pass

- Only the dimension column is examined; the measure is assumed to be numeric.
- Bars with colour are stacked, which is Vega-Lite's default. That suits
  parts of a whole, and misleads for measures that do not add up.
- Colour by measure column assumes the columns share a unit. Revenue and
  margin % in one table would be drawn on one axis.
- With more than 10 series the network averages them into one line, which
  can hide everything of interest. Small multiples would be the better
  answer, and it has no token for them.
- The series candidate is the first column of categories. A column that is
  determined by the dimension (a weekday next to a date) is not detected.
- A numeric dimension with 12 or more values counts as a series, whether or
  not it is one. Identifiers that are numbers get a line.
- Dates are recognised by common spellings, not by a full parser. `3/5/2024`
  is read month first, `5.3.2024` day first.
- A single repeated value among more than 200 rows is not noticed, and the
  measure is then not aggregated.
- The aggregate is always the mean; whether a sum is meant cannot be seen
  from the shape.
- The 38 judged cases and the visual cases were written by the same LLM that
  set the weights. They check the wiring; they are not independent evidence
  that the recommendations are right.
