# chartnet

Two neural networks that read a table as raw text and write the part of a
Vega-Lite spec that depends on it. Nothing in them was trained: the
architecture, layers and every weight were chosen by hand, by an LLM acting
as designer, judge and tweaker.

```
$ python3 python/pipeline.py tests/visual/cases/pivot_regions_by_month.csv
table      wide (100%), header (100%), 12 rows
column     region: date (99%)
column     North: measure (99%)
...
slots      dimension = region; series = none; measures = North, South, East, West, Central
chart      mark = line (100%); dimension.channel = x (100%); dimension.type = temporal (99%); ...
{"mark": "line", "transform": [{"fold": []}], "encoding": {"x": {"type": "temporal"}, "color": {"field": "key", "type": "nominal"}, "y": {"field": "value"}}}
```

The **type network** works out what the table is: which way it lies,
whether it has a header, what each column holds, and which columns to
chart. The **chart network** then decides between three displays, and
whether to split by colour:

- a **line chart** for a series: a measure followed along time, or along
  another continuous dimension;
- a **bar chart**, with horizontal bars, for a snapshot: one result split by
  a dimension;
- **text** for a single value, with nothing to split it by;
- **colour** when the table holds a second dimension, such as one line per
  region.

![The test cases as rendered](tests/visual/out/contact.png)

## Terms

- The **dimension** is the column that the measure is shown against: months,
  regions, doses. The **measure** is the number that is shown. A line puts
  the dimension on x. Horizontal bars put it on y, and the measure on x.
- A table is **tall** if its records are rows, and **wide** if its records
  are columns.
- A second dimension is either a **series** column (`month, region, revenue`)
  or it is spread over several measure columns (`month, north, south, east`).

## The method

1. **Write the decision as a rule.**
2. **Compile the rule into a network.** Thresholds become ramp units,
   conjunctions become soft AND gates, alternatives become sums, and each
   decision becomes a group of logits with one logit per allowed token. The
   crisp rule turns into a graded one: cases near a threshold get a
   confidence below 100%.
3. **Judge.** Each network file runs its network against cases labelled by
   judgement, not by the rule, and prints every disagreement.
   `tests/visual/run.py` renders real CSV files, so the charts themselves
   can be looked at.
4. **Tweak the weights by hand** and repeat from 3.
5. **Port to Rust** once the Python version has settled.

Judging has changed the networks seven times so far (the move of data
preparation from code into the networks, described below, changed no
decision and is not counted):

- Ramps centred exactly on a threshold tied at 50%, so the centres moved to
  sit between the last value on one side and the first on the other.
- "Price at 12 size steps for 2 brands" came out as bar, because a numeric
  dimension had to be nearly unique to count as a curve. That threshold was
  lowered from 0.5 to 0.15.
- Once the network could average the measure, and bars became horizontal,
  the rendered chart of spend by age (53 ages, 600 customers) was a wall of
  53 bars where the means form a plain curve. The uniqueness condition on
  curves was removed, with its two units.
- A table of 12 months for 4 regions came out as one line. The chart
  network could not see the other columns. It got four inputs that describe
  them and a head for colour.
- A single number came out as one lone bar, with full confidence. The mark
  head got a `text` token and a gate for "nothing to split by".
- `65+` was read as a number, because pooling forgets where in a cell a
  sign stands. The cell encoder got a convolution filter for a sign that
  follows a digit.
- Three yearly totals that happened to rise evenly (120, 132, 144) were
  taken for a scale and so for a dimension. A scale now needs 5 distinct
  values, not 3.

## The type network

[`python/type_net.py`](python/type_net.py). It never parses a date or a
number. It reads characters, and it reads the table in one forward pass:
nothing is cut off or turned on the way.

### Cell encoder

One vector per cell: `nonempty`, `number`, `date`, `year`, `geo`. And a
fingerprint, used only to tell whether two cells hold the same text.

1. **Character embedding.** Each character becomes a vector of 42 channels:
   10 classes (digit, letter, dash, slash, dot, colon, comma, space, plus,
   other), 6 channels for the digits 0 to 4 and 9, and 26 for the letters,
   whatever their case.
2. **Convolution**, 11 characters wide, ReLU, summed over the cell:
   - a run of digits starts here (the sum is the number of digit groups);
   - a year: `19dd` or `20dd` with no digit before or after (two filters);
   - a sign after a digit, as in `65+` and `18-24`;
   - one filter per month and quarter word, matched as a whole word
     (`mar`, `march`, `q1`; 29 filters).
3. **Place table.** A cell that is a country, a two-letter country code or
   a US state ([`python/vocab.py`](python/vocab.py)) gets a place bit.
4. **MLP** on the pooled counts:
   - layer 1 has "at least k" detectors, such as *two dots* or *a second
     group of digits*;
   - layer 2 has AND gates:

     | Gate | Fires on | Examples |
     | --- | --- | --- |
     | number | digits and nothing a plain number lacks | `1,204.50` `-3` `12%` |
     | date A | a year, a date separator, a second digit group | `2024-03-05` `5.3.2024` `2024-Q1` |
     | date B | a year and a month or quarter word | `Mar 2024` `Q1 2024` |
     | date C | three digit groups around two slashes | `3/5/24` |
     | year | a year and nothing else | `2024` |
     | geo | the place bit is on | `France` `LT` `Texas` |

   - layer 3 joins the three date gates.
5. **Fingerprint.** Each character adds the product of a vector for the
   character and a vector for its position; the sum over the cell is 16
   numbers. The same text gives the same fingerprint, and different text
   in practice a different one. These two tables are the only weights
   that are not hand-picked: they are fixed random numbers.

### Orientation head: tall or wide

It compares the two directions on three kinds of evidence:

- **Body purity.** A column of records is pure: all numbers, all dates or
  all text. The first cell may be a name, so this is judged on the rest.
- **Whole purity.** The same on the whole line. A name over 12 numbers
  hardly disturbs; a date next to 3 numbers does.
- **Date axis.** Dates down the first column mean records in rows. Dates
  along the first row mean records in columns. This is what turns a pivot
  table with months as column names.

When the evidence is even, the answer is tall.

The table is not turned. The rest of the network reads it both ways, the
chart network answers for each reading, and the two answers are mixed by
the orientation probabilities.

### Header head

A first cell speaks against a header if it is of the kind of the cells
below it: a number over numbers, a date over dates. A year over numbers
that are not years does not count, since it may name a column. The
evidence is max-pooled over the columns: one cell that speaks against is
enough. A table of one row has no header.

The header is not cut off. Its probability becomes a weight on the first
row: at 100% the row counts for nothing in what follows, at 60% it counts
for 0.4 of a row.

### Distinct values: equality attention

How many distinct values a column has is counted by an attention layer.
Every cell attends to the cells before it in its column, with the score
`relu(1 − squared distance of the fingerprints)`: 1 for the same text, 0
for any other. A cell that finds no earlier match is a first occurrence,
and the weighted sum of first occurrences is the distinct count.

The judge checks this against an exact count on 32 columns, among them
3,000 distinct values and 1,500 random strings that differ by one
character.

### Column role head: measure, dimension, date or geo

Inputs per column: the cell vectors, mean-pooled, the distinct count from
the attention layer, and how evenly the values are spaced if read as
numbers.

| Role | Rule |
| --- | --- |
| date | nearly all cells are dates or years |
| geo | nearly all cells are places |
| dimension | text, or a **scale**: numbers on an even grid of 5 or more values, such as ratings 1–5, doses in steps of 5, ages 18–70 |
| measure | any other numbers |

"Nearly all" is a ramp around 85%, so a few `n/a` cells do not turn a
measure into text.

### Slots

Two attention heads point at columns, each with a "none" option:

- **Dimension.** A date beats a place or text, which beat a number. Among
  numbers a scale comes first, and a number only counts if another one is
  left to be the measure. Earlier columns win ties.
- **Series.** A text or place column that is not the dimension, with a
  preference for one with 2 to 10 values.

Every numeric column that is not the dimension is a measure. The inputs of
the chart network are what the attention reads off the chosen columns.

The number of distinct pairs of dimension and series is counted in the
same way as distinct values: the two attention heads gather the
fingerprints of their columns for each row, and the equality attention
runs on the joined fingerprint.

## The chart network

[`python/chart_net.py`](python/chart_net.py): 10 inputs → 22 ReLU → 10 ReLU
→ 14 logits. All counts are raw counts.

| Input | Meaning |
| --- | --- |
| `temporal` | the dimension is a date |
| `numeric` | the dimension is a number |
| `categorical` | the dimension is text or a place |
| `distinct` | distinct values of the dimension |
| `repeats` | rows minus distinct values of the dimension |
| `rows` | rows |
| `series` | a series column was found |
| `series_distinct` | distinct values of the series |
| `pair_repeats` | rows minus distinct pairs of dimension and series |
| `measures` | number of measure columns |

- **Layer 1** has nine ramps. Two units `relu(k(v − t) + ½)` and
  `relu(k(v − t) − ½)` subtract to a ramp from 0 to 1 around `t`. Most
  are steps between two whole numbers. "Values repeat" allows 1 repeat
  per 200 rows, and "enough numbers for a curve" is a slow ramp: 11
  values give 25%, 12 give 75%.
- **Layer 2** has six AND gates of the form `relu(sum of n terms − (n − 1))`:
  - *line over time*: temporal and at least 4 values;
  - *curve*: numeric and at least 12 values;
  - *series*: a series column with 2 to 10 values, on a dimension whose
    values repeat;
  - *exact*: series, and one row per pair;
  - *wide measures*: 2 to 10 measure columns;
  - *lone*: the dimension has fewer than 2 values.
- **Layer 3** writes the logits of five heads, each a softmax over the
  values that one place in the spec may take:

| Head | Tokens |
| --- | --- |
| `mark` | `bar`, `line`, `text` |
| dimension channel | `y`, `x` |
| dimension `type` | `nominal`, `ordinal`, `temporal`, `quantitative` |
| measure `aggregate` | `none`, `mean` |
| `color` | `none`, `series`, `measures` |

The fragment is the most probable token of each head, written at its place
in the spec. `none` means the property is left out. `series` adds a nominal
colour channel. `measures` adds a `fold` transform, which turns the measure
columns into the pair (`key`, `value`), and colours by `key`. The measure
is averaged if several rows fall on one mark.

## What code still does

It is worth being exact about where the line runs.

Before and inside the networks:

- **Reading the file** into a rectangle of text.
- **Character indices.** A character becomes the index of its row in the
  embedding tables.
- **Place lookup.** Whether a cell is in the place table. As filters this
  would be some 500 whole-cell patterns.
- **Even spacing.** How evenly the numeric values of a column are spaced.
  This needs the value of each number, a sort and a comparison of gaps,
  none of which is natural to wire by hand. It only matters for telling a
  numeric dimension from a measure.

After the networks have decided ([`python/pipeline.py`](python/pipeline.py)):

- **Making the table.** It turns the table and takes off the header as
  decided, and picks the columns the attention points at.
- **Writing the spec.** It adds data and field names to the fragment, and
  respells dates as ISO for Vega.

What used to be code and is now network: finding month and quarter words,
counting distinct values and distinct pairs, removing the header, and
turning the table.

## Use

```
pip install numpy
python3 python/pipeline.py data.csv                         # report and fragment
python3 python/pipeline.py data.csv --spec > chart.vl.json  # a complete spec with the data
```

The table may be tall or wide, with or without a header, with its columns
in any order.

## Test

```
python3 python/type_net.py         # 58 judged cells, 27 judged columns, 32 distinct counts
python3 python/chart_net.py        # 42 judged tables, and fidelity to the rule
pip install vl-convert-python
python3 tests/visual/run.py        # CSV -> networks -> Vega-Lite -> PNG
```

The visual suite has 29 cases in [`tests/visual/cases.tsv`](tests/visual/cases.tsv).
For each it checks the orientation, the header, the role of every column
and the chart tokens, and renders `tests/visual/out/<case>.png`, plus the
contact sheet above. The PNG files are committed, so a change in a chart
shows in a diff. All 29 come out as expected.

| Case | Trap |
| --- | --- |
| `monthly_revenue`, `revenue_by_region` | none: two plain cases |
| `dose_response_shuffled` | rows in random order; the line must follow the dose, not the file |
| `store_ids` | numbers that may be identifiers or a scale; the type is unclear, so a line is accepted |
| `year_totals` | years are numbers and dates; three are a comparison, not a series |
| `ratings_raw` | a 1–5 scale over 80 raw rows |
| `quarterly_signups` | "Q1 2024" is a date that Vega cannot parse unless it is respelled |
| `age_bands` | labels of digits and dashes, quoted `"1,204"`, a blank row, brackets in a header |
| `daily_readings` | 4 readings per day, D.M.YYYY dates, a dot in a header |
| `customer_ages` | 53 ages over 600 raw rows; only the means form a curve |
| `revenue_by_month_region_long` | 12 months × 4 regions, one row per pair |
| `revenue_by_month_region_wide` | the same data with one column per region; must give the same chart |
| `invoices_by_month_region` | several invoices per month and region, shuffled: colour and average |
| `revenue_by_region_product` | a snapshot with a second dimension |
| `orders_log` | the text column is an identifier with one value per row, not a series |
| `monthly_with_quarter_label` | a label on unique dates; colouring by it would cut the line into pieces |
| `revenue_by_month_12_countries` | 12 series are too many colours; falls back to one averaged line |
| `single_number_bare` | one cell: data, not a header, and nothing to split it by |
| `single_number_header` | a name over one number |
| `label_and_number` | a dimension with a single value does not make a bar chart |
| `transposed_monthly` | records in columns: 2 rows of 13 cells |
| `transposed_regions_headerless` | records in columns and no names at all |
| `pivot_regions_by_month` | months along the header, one row per region |
| `years_in_header` | years as column names: numbers over numbers, but a header all the same |
| `headerless_monthly` | no header: a date over dates and a number over numbers |
| `measure_first` | the dimension is the second column |
| `response_then_dose` | two numeric columns, the dimension second and shuffled; only the even spacing of the doses tells them apart |
| `population_by_country` | country names: the geo role |
| `monthly_with_missing` | one `n/a` among the numbers must not turn the measure into text |

## Rust port

`src/` holds a dependency-free Rust CLI of the **first** version of the
chart network, which only chose `bar` or `line`. It builds and its tests
pass, but it has none of the above. `tests/data/parity.tsv` belongs to that
version; do not regenerate it until the port catches up.

## Limits of this pass

Type detection:

- **Geo is recognised and not yet used.** A place column is drawn as an
  ordinary dimension; there is no map mark. Places are only what the
  lexicon lists: countries, two-letter codes, US states. Cities, and
  latitude and longitude, are not recognised.
- **A table of text only is taken to have a header.** Nothing in the cells
  can show otherwise.
- **A turned table keeps its corner name.** In `pivot_regions_by_month`
  the date axis is titled "region".
- **Dates are recognised by shape, not by value.** `2024-13-45` passes as
  a date and its row is then dropped when the spec is written. `3/5/2024`
  is read month first, `5.3.2024` day first.
- **Years are 1900 to 2099.** A measure whose values all lie in that range
  is taken for a column of years.
- **An evenly spaced measure of 5 or more values looks like a scale.** It
  only matters when the table has no date, place or text column.

- **Equal means equal text.** `1` and `1.0` are two distinct values, and
  so are `North` and `north`.
- **Distinct counting is quadratic in rows.** Columns are cut at 4,000
  rows for the count.

Charts:

- Bars with colour are stacked, which is Vega-Lite's default. That suits
  parts of a whole, and misleads for measures that do not add up.
- Colour by measure column assumes the columns share a unit.
- With more than 10 series the network averages them into one line. Small
  multiples would be the better answer, and it has no token for them.
- A table with no measure column cannot be drawn; there is no count yet.
- A single repeated value among more than 200 rows is not noticed, and the
  measure is then not aggregated.
- The aggregate is always the mean; whether a sum is meant cannot be seen
  from the shape.

Method:

- All judged cases and visual cases were written by the same LLM that set
  the weights. They check the wiring; they are not independent evidence
  that the recommendations are right.
