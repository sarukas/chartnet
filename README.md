# chartnet

A neural network that reads the shape of a table and writes the part of a
Vega-Lite spec that depends on it. Nothing in it was trained: the
architecture, layers and every weight were chosen by hand, by an LLM acting
as designer, judge and tweaker.

This pass decides between a **bar chart** and a **line chart**, and the two
spec values that the choice drags along:

```
$ python3 python/pipeline.py tests/visual/cases/daily_readings.csv
{"mark": "line", "encoding": {"x": {"type": "temporal"}, "y": {"aggregate": "mean"}}}
x = date: temporal, 30 distinct values in 120 rows; mark 100%, x.type 99%, y.aggregate 100%
```

![The ten test cases as rendered](tests/visual/out/contact.png)

## The method

1. **Write the decision as a rule.**
   - Line if the x column is temporal with at least 4 distinct values, or
     numeric with at least 12 distinct values and no more than about 5 y
     values per x. Otherwise bar.
   - The x type is nominal for categories, temporal or quantitative under a
     line, and ordinal for dates or numbers under bars.
   - y is averaged if x values repeat.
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

The first judging round changed two things. Ramps centred exactly on a
threshold tied at 50%, so the centres moved to sit between the last "bar"
value and the first "line" value. And the case "price at 12 size steps for
2 brands" came out as bar because the uniqueness threshold was 0.5; it was
lowered to 0.15, which keeps multi-series lines and still rejects raw
observations such as the ages of 10,000 customers.

## The network

5 inputs → 11 ReLU → 6 ReLU → 8 logits, 194 parameters, all in
[`python/prototype.py`](python/prototype.py).

| Input | Meaning |
| --- | --- |
| `temporal` | 1 if the x column holds dates or times |
| `numeric` | 1 if the x column holds numbers |
| `categorical` | 1 otherwise |
| `spread` | log2(distinct x values) / 10, at most 1 |
| `uniqueness` | distinct x values / rows |

- **Layer 1** makes threshold detectors. Two units `relu(k(v − t) + ½)` and
  `relu(k(v − t) − ½)` subtract to a ramp from 0 to 1 around `t`, of width
  `1/k`. There are four ramps: spread for temporal, spread for numeric,
  few series, and one y per x. Three more units pass the type flags on.
- **Layer 2** has two AND gates of the form `relu(sum of n terms − (n − 1))`:
  *trend* (temporal and enough points) and *curve* (numeric and enough
  points and few series). It also carries forward the three types and the
  "one y per x" ramp.
- **Layer 3** writes the logits. They form three heads, each with its own
  softmax over the values that one place in the spec may take:

| Head | Tokens |
| --- | --- |
| `mark` | `bar`, `line` |
| `encoding.x.type` | `nominal`, `ordinal`, `temporal`, `quantitative` |
| `encoding.y.aggregate` | `none`, `mean` |

The fragment is the most probable token of each head, written at its place
in the spec; `none` means the property is left out. The heads share the
gates of layer 2, so they cannot contradict each other: the mark is `line`
exactly when the x type is `temporal` or `quantitative`.

Reading the CSV, describing the x column, and adding data and field names
to the fragment ([`python/pipeline.py`](python/pipeline.py)) is ordinary
code. Every threshold and decision is in the weights.

## Use

```
pip install numpy
python3 python/pipeline.py data.csv                 # the fragment; x = first column, y = second
python3 python/pipeline.py data.csv --x month --y revenue
python3 python/pipeline.py data.csv --spec > chart.vl.json   # a complete spec with the data
```

## Test

```
python3 python/prototype.py        # judged cases and fidelity to the rule
pip install vl-convert-python
python3 tests/visual/run.py        # CSV -> network -> Vega-Lite -> PNG
```

The visual suite has ten cases in [`tests/visual/cases.tsv`](tests/visual/cases.tsv):
two plain ones and eight chosen to mislead. For each it checks the three
tokens and renders `tests/visual/out/<case>.png`, plus the contact sheet
above. The PNG files are committed, so a change in a chart shows in a diff.

| Case | Trap |
| --- | --- |
| `dose_response_shuffled` | rows in random order; the line must follow x, not the file |
| `store_ids` | identifiers that parse as numbers (**known failure**) |
| `year_totals` | years parse as numbers and as dates; three are a comparison, not a trend |
| `ratings_raw` | numeric x with 5 values over 80 raw rows |
| `quarterly_signups` | "Q1 2024" is a date that Vega cannot parse unless it is normalised |
| `age_bands` | labels of digits and dashes, quoted `"1,204"`, a blank row, brackets in a header |
| `daily_readings` | 4 readings per day, D.M.YYYY dates, a dot in a header |
| `customer_ages` | 53 distinct numeric values but 600 rows |

`store_ids` is marked `xfail`: fifteen unique store numbers have exactly the
shape of a curve, and the network draws a line through them. No input that
it has can tell them apart; that needs a look at the header or at the
values themselves.

## Rust port

`src/` holds a dependency-free Rust CLI of the **first** version of the
network, which only chose `bar` or `line`. It builds and its tests pass, but
it does not have the three heads or the spec output yet. `tests/data/parity.tsv`
belongs to that version; do not regenerate it until the port catches up.

## Limits of this pass

- Only the x column is examined; y is assumed to be numeric.
- Dates are recognised by common spellings, not by a full parser. `3/5/2024`
  is read month first, `5.3.2024` day first.
- A single repeated x value among more than 200 rows is not noticed, and y
  is then not aggregated.
- The aggregate is always the mean; whether a sum is meant cannot be seen
  from the shape.
- The judged cases and the visual cases were written by the same LLM that
  set the weights. They check the wiring; they are not independent evidence
  that the recommendations are right.
