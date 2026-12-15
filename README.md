# chartnet

Three neural networks that read a table as raw text, however it is
spelled, and write the part of a Vega-Lite spec that depends on it.
Nothing in them was trained: the
architecture, layers and every weight were chosen by hand, by an LLM acting
as designer, judge and tweaker.

```
$ python3 python/pipeline.py tests/visual/cases/cities_in_countries_in_regions.csv
table      tall (100%), header (100%), 13 rows
column     region: dimension (99%)
column     country: geo (99%)
column     city: dimension (99%)
column     headcount: measure (99%)
slots      dimension = city; colour = region; facets = country, none; measures = headcount
chart      mark = bar (100%); ...; color = series (100%); facet1 = nested row (100%); facet2 = none (95%); sort = -measure (95%)
{"mark": "bar", "encoding": {"y": {"type": "nominal", "sort": "-x"}, "color": {"type": "nominal"}, "row": {"type": "nominal", "sort": {"op": "mean", "order": "descending"}}}, "resolve": {"scale": {"y": "independent"}}}
```

The **input network** comes first and works out how the text is spelled:
JSON or delimited text, which delimiter, point or comma as the decimal
sign, which cells are words for "no value", which labels on numbers are
units and which are multipliers (`12k`, `3.5M`). One cleanup function then rewrites every cell from those decisions,
and the other two networks get a clean table.

The **type network** works out what the table is: which way it lies,
whether it has a header, what each column holds, how the columns relate to
each other, and which column goes where in a chart. The **chart network**
then decides the display:

- a **line chart** for a series: a measure followed along time, or along
  another continuous dimension;
- a **bar chart**, with horizontal bars, for a snapshot: one result split by
  a dimension;
- **text** for a single value, with nothing to split it by;
- a **scatter** where the rows are things and not steps of a series: every
  row is a point, two measures are the axes, a third is the size, and
  from four measures on every pair of them gets a panel of its own;
- a **range** where two numbers are a start and an end: a bar from one
  to the other for each name;
- a **density** where a scatter has so many points that they hide each
  other: the plane in bins, coloured by the number of rows in each;
- a **map** where the rows carry a latitude and a longitude: a point per
  row over the outlines of the countries, cut to the points; and where
  the rows are 26 or more countries or US states with one value each:
  each area filled with a colour for its value;
- the **table itself** where the rows are named things with no number
  beside them: nothing to draw, and counting them would say 1 for each;
- **colour** for a second dimension of up to 10 values, such as one line
  per region, or of up to 60 where the values have an order of their own
  (hours, years, age bands) and can be steps of a gradient;
- **panels** (facets) for further dimensions: up to 60 down the page, which
  scrolls, and up to 4 side by side, which must stay legible;
- the **order** of the bars: by value, along a scale, or as in the file;
- the **colour scale**: a set of hues for names, a ramp of one hue for
  names with an order, two hues with a gradient each for an order of more
  than 10 values, two hues that meet at zero for values on both sides
  of it;
- the **details of the axes**: whether the measure axis starts at zero or
  where the values are, how many bins a histogram has, whether a long log
  of dates is counted by the month, whether a line marks each of its
  points;
- which **alternatives** would also work, each with a score: dots, upright
  columns, a line, stacked bars or bars side by side, an area, a pie, a
  treemap, a map of areas, a heatmap, a scatter, bubbles, every row as a
  point, a box per group, the mean with its spread, the curve of a
  distribution, parallel lines across the measures, every pair of the
  measures as a grid of scatters, each measure against all the others,
  two measures set
  against each other and joined in their order, each bar as shares of
  its own total, a range as its two ends, one line over days and hours
  where the two stand in two columns, a plain table, and the bars or
  points under a range, a density or a map.

Every chart draws every row it is given. Nothing is cut to the largest
few or summed into "the rest"; a mean is drawn only where several rows
fall on one mark, and then the rows themselves are one click away. What
is left out where there is no room is a label, never a mark: on an axis
of names, labels that would run into each other are skipped.

No decision needs to know what a column is called. Whether values add
up, whether they are ratios, which measures share an axis, whether two
numbers are a start and an end, whether a column holds the hour of the
day: all of it is read from the numbers. A position is read from them
too: two columns side by side, written to four decimals or more, in the
range of a latitude and a longitude, whose rows lie on land. A header
can settle a position where the numbers do not, since `lat` beside
`lon` is taken at its word. And once the titles are read as data: where
the titles of the measure columns are the names of the rows, as in a
table of distances between cities, the table is a cross table written
wide and is read as one. Everywhere else the names of the columns end
up as titles and nowhere else.

![The test cases as rendered](tests/visual/out/contact.png)

The networks exist twice, with one set of weights. **Python** (`python/`)
is where they are designed, judged and tweaked. **TypeScript** (`web/`)
runs the same weights in the browser: a page with a data field on top and
the chart below it, drawn again when the data changes, with the
alternatives one click away, and two buttons beside them: **i** says how
the networks read the table, **n** shows the networks themselves, a
square for each unit, filled where it was active for this table, with
what the unit is for when it is pointed at. The networks run in a worker
beside the page, so a long table does not hold up the typing or the
chart on show. The weights are exported from Python, never typed a
second time, and a test holds the two to the same answers.

## Terms

- The **dimension** is the column that the measure is shown against: months,
  regions, doses. The **measure** is the number that is shown. A line puts
  the dimension on x. Horizontal bars put it on y, and the measure on x.
- A table is **tall** if its records are rows, and **wide** if its records
  are columns.
- A second dimension is either a **series** column (`month, region, revenue`)
  or it is spread over several measure columns (`month, north, south, east`).
- Two dimensions are **crossed** if the values of each repeat under the
  values of the other: the same products under every region. A column is a
  **parent** of the dimension if every value of the dimension has one value
  of it: the region of a country. Parents make a hierarchy.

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
   can be looked at. Cases written here show what was thought of;
   `tests/external/` runs the networks on files that other people chose
   and drew, to find what was not.
4. **Tweak the weights by hand** and repeat from 3.
5. **Export, do not port, the weights.** The TypeScript version reads the
   layers that Python built from a file, and a parity test compares the
   two on every visual case. A tweak in Python reaches the browser by
   running the export again.

Judging has changed the networks twenty times so far (the move of data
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
- A table of months, regions and products drew zigzag lines. Two columns
  were equally good as the series, the attention split 60/40 between them,
  and the slot read a blend. The attention was sharpened, and colour and
  panels became separate slots that push each other away.
- 12 countries over 12 months came out as one averaged line, which hides
  every country. They are now 12 short panels down the page.
- A single value in a table that also had a panel column was not averaged.
  The aggregate head got a gate for "one value, and its rows repeat".
- Height against weight came out as a line of means, because a few heights
  occurred twice. A cloud first tolerated repeats in up to a fifth of its
  rows. That limit is gone: smoothness is now read on the mean per value,
  so repeats need no rule of their own.
- A table with one row per car came out as lines of means over the model
  year. Three special conditions were replaced by one reading, "the names
  label the rows", which the type network and the chart network share.
- A heatmap was offered inside a hierarchy, where the colour is a parent
  of the bars and the grid would be nearly empty. It is no longer offered
  there.
- Dates written as milliseconds since 1970, as JSON and databases write
  them, were read as a measure, and a table of exchange rates came out as
  one averaged number. The cell encoder now knows a timestamp.
- Six measures on four scales were drawn as six colours on one axis, where
  only the largest shows. A measure now joins the axis of the first only
  if its values come near the first's range.
- Two kinds of growth in percent were stacked into one bar of their sum.
  The first repair was a list of words (`avg`, `pct`, `rate`) that the
  column names were read against. It worked on the case and nowhere else:
  real tables name a rate `churn` or `col_7`. The list is gone. Bars are
  now stacked only if the numbers show that the values add up.
- Doses for three compounds came out as three averaged bars, with the dose
  as a second measure: the text column had beaten the scale for the
  dimension slot. A scale now beats a text column that has little detail.
  This showed when every unit that no visual case had fired got a case.
- Stacked columns were offered for profit with losses. Parts below zero do
  not stack to a total, so columns are no longer offered where there is
  colour and a value below zero.

## The input network

[`python/input_net.py`](python/input_net.py). Data arrives in many
spellings: `1.204,50 €` between semicolons, `1,204.50` between tabs,
`NULL`, `'quoted'`, or one JSON object per line. This network decides
which spelling it is. It decides; it does not repair. One function,
`clean`, then rewrites every cell from the decisions in a single pass, so
that several problems in one file are solved together.

| Decision | How it is made |
| --- | --- |
| **Format**: JSON or delimited | The share of lines that open and close with a brace, or a text that is one `[...]`. |
| **Delimiter**: comma, semicolon, tab, pipe or space | A gated recurrent cell counts each candidate per line, and stops counting while a quote is open. A candidate fits if every line has it, and as often as the second line, the first line of values: a header may be one name short, as R writes a table with row names, and then gets an empty name in front. Where two fit, a small bias decides: a tab or a semicolon is rare inside a value, a comma is common, so `1,5;2,3` is two cells. A space is in most values, so its bias is negative: it is the delimiter only where nothing else fits. |
| **Number, under each reading** | A cell encoder like the type network's: embedding, convolution, pooling, MLP. It answers twice: is this a number if the point is the decimal sign, and if the comma is? A separator of thousands must have exactly three digits after it; convolution filters find the ones that do not. An apostrophe is such a separator too (`1'204`, `2'300'000.5`), under both readings. A number below zero may be written with a minus in front, after the currency sign (`$-40`), behind the digits (`40-`) or in brackets as in accounts (`(1,204.50)`): one filter each, and the three are one `minus`. |
| **Decimal sign**, one for the table | A cell that is a number under one reading only is evidence for that reading: `12,5` and `1.204,50` for the comma, `12.5` for the point. `1,204` is evidence for neither. The head sums the evidence over all cells. With none, it takes the comma in a semicolon file and the point elsewhere. |
| **No value** | A memory of 22 words (`NULL`, `n/a`, `NaN`, `-`, `None`, `#N/A` ...), read by the same equality attention that finds places: 1 for a cell that is one of them, in any case and inside quotes, else 0. `Unknown` and `missing` are not in it: they are often a category of their own. |
| **Label on a number** | Filters find where a label meets the digits. After the number any label may stand (`12 kg`, `40 €`, `15 %`, `3 stars`); before it only a currency, from a second memory (`$40`, `EUR 40`), so that `Room 12` and `Q1` stay text. |
| **Unit** | A label counts as a unit only if its line agrees on it: nearly all cells of the column, or of the row, are numbers, and the equality attention counts exactly one distinct label among them. `12 Main St`, `4 Oak Ave` have three labels and stay text. |
| **Multiplier** | A third memory holds the words that scale a number: `k`, `thousand`, `mn`, `mio`, `million`, `bn`, `billion`, `tn`, `trillion`, and the single letters `m`, `b` and `t`, in any case, which may also be a unit. The attention that finds the word also reads its power of ten from the memory. A multiplier is no unit, but a label of one kind can be either: `5 m` down a whole column may be metres, and `12k` throughout may as well stay `k` on the axis. So a line is scaled only where every label after its numbers is a multiplier and the line mixes them: two different ones (`$12k`, `$3.5M`, `$1.25bn`), or one that can mean nothing else beside plain numbers (`40`, `1.2k`). Where a column and a row disagree, two different multipliers in a line settle it, and a line of one multiplier beside plain numbers gives way to a crossing line that agrees on a unit. A currency in front stays the unit: `$3.5M` is 3,500,000 with the unit `$`. |
| **Wrapped in quotes** | Two filters: a quote at the very start and one at the very end. |

The cleanup then does five things, each from a decision above: a cell
for "no value" becomes empty; a number keeps its digits, its decimal sign
becomes a point, and everything else in it goes; if the cell network
found a minus, in any of its spellings, the number gets one in front;
in a line that is scaled, the point of a number moves by the power of
its multiplier, in the text, so that `3.5M` becomes `3500000` without a
sum being worked out; wrapping quotes go; and the unit of a line is kept aside and
shows in the title of its column (`Umsatz (€)`, or `value (€)` on the
axis where several measure columns share it). A column that is empty
below its name is dropped. Dates, identifiers and plain text pass through
untouched, since no reading calls them a number: `05.03.2024`,
`ORD-1007`, `18-24`.

JSON takes the same road. The keys become the first row, `null` becomes
an empty cell, and the rectangle is cleaned like any other. This is also
the way in for the result of a query.

## The type network

[`python/type_net.py`](python/type_net.py). It never parses a date or a
number. It reads characters, and it reads the table in one forward pass:
nothing is cut off or turned on the way.

### Cell encoder

One vector per cell: `nonempty`, `number`, `date`, `year`, `geo`, `digit`,
`word`, `negative`, the parts of a date that settle its order, `whole`,
the four timestamps, `old`, a year before 1900 standing alone, `fine`
for a position's decimals and `led` for a zero in front. And a
fingerprint, used only to tell whether two cells hold the same text.

1. **Character embedding.** Each character becomes a vector of 42 channels:
   10 classes (digit, letter, dash, slash, dot, colon, comma, space, plus,
   other), 6 channels for the digits 0 to 4 and 9, and 26 for the letters,
   whatever their case.
2. **Convolution**, 11 characters wide, ReLU, summed over the cell:
   - a run of digits starts here (the sum is the number of digit groups);
   - a year: `19dd` or `20dd` with no digit before or after (two filters);
   - a year of 1500 to 1899. Inside a full date such as `1854-04-01` it
     counts as the year. Alone, `1854` may be any number: the cell only
     reports `old`, and the column decides (see the role head);
   - a month above 12 or a day above 31 behind a year, as in
     `2024-13-45`: no date of any calendar, so the cell is text;
   - a sign after a digit, as in `65+` and `18-24`;
   - a minus that opens a number, as in `-12` (a number below zero cannot
     be a slice of a pie);
   - two digits worth 13 or more as the first part of the cell, or as the
     second: in `25/3/2024` the first part cannot be a month (three
     filters);
   - one filter per month and quarter word, matched as a whole word
     (`mar`, `march`, `q1`; 29 filters);
   - the cell opens with a `1`, which with ten, thirteen, sixteen or
     nineteen digits and nothing else makes a timestamp;
   - digits that open a bracket, as in `Europe (31)`: a note, not part
     of the name;
   - a point with four digits or more behind it, as in `54.6872`: the
     cell reports `fine`, which a position is and a price is not (see
     "Spans, positions, hours and cross tables");
   - a zero and then a digit that open the cell, as in `01001`: the cell
     reports `led`. Nobody writes a measured number that way, and `0.5`
     does not fire, since a point follows its zero.
3. **Place memory.** Two tables of fingerprints
   ([`python/vocab.py`](python/vocab.py)): 329 names, and the codes. The
   names are every country and US state, the territories that tables of
   countries list beside them (Greenland, Macao, New Caledonia), and the
   official spellings under which the statistics offices and the World
   Bank write some countries: `Viet Nam`, `Lao PDR`, `Korea, Rep.`,
   `Türkiye`, `Russian Federation`. Each spelling is a name of its own in
   the memory, and the outline file knows which country it means. The
   codes are the two-letter and three-letter country codes and the state
   abbreviations. A cell attends to both with
   the equality score that counts distinct values, 1 for the same text
   and 0 for any other, and the sum is its place bit. Names are met with
   a fingerprint that does not see case. Codes are met as written, in
   capitals: `OK` is Oklahoma and `IN` is India, `ok` and `in` are words.
   The memory is read against cells, never against the name of a column.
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
     | timestamp | ten, thirteen, sixteen or nineteen digits that open with a 1, and nothing else: seconds, milliseconds, microseconds or nanoseconds since 1970, for 2001 to 2033 | `1136073600` `1136073600000` `1754006400000000` |

   - layer 3 joins the three date gates and the timestamp into `date`,
     and takes the timestamp out of `number`. `digit` and `word` pass through:
     a label that holds a digit or a month word, such as `18-24` or `Jan`,
     has an order of its own. Digits in brackets do not count: `Europe (31)`
     and `MENA (1)` are names with a note, and their bars are sorted by value.
     `whole` is a number without a decimal point that is not a timestamp:
     a count.
5. **Fingerprint.** Each character adds the product of a vector for the
   character and a vector for its position; the sum over the cell is 16
   numbers. The same text gives the same fingerprint, and different text
   in practice a different one. The fingerprint that compares cells does
   not see case or runs of spaces: `North`, `north` and `NORTH ` are one
   value, and the chart shows the spelling that came first. These two tables are the only weights
   that are not hand-picked: they are fixed random numbers.

### Number reader

The value of a number is read by a gated recurrent cell that goes over the
characters of a cell one at a time. Its state is the whole part, the
fraction, the worth of the next fraction digit, and a flag for "the point
has passed":

```
whole    <- whole * 10 + digit      while the point has not passed
worth    <- worth / 10              for each digit after the point
fraction <- fraction + digit * worth
```

Any other character leaves the state alone, so the comma in `1,204` is
skipped. The sign and the decision "this is a number" come from the cell
encoder. The values are used for three things: how evenly a column is
spaced, the smoothness test below, and the numbers in the chart itself.
The spec writer has no parser of its own, so what is drawn is what the
network read.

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
the attention layer, and how evenly the values are spaced.

The spacing comes from the number reader and the neighbour attention
described below: every row attends to the row with the next larger value,
its step is the distance to it, the steps are divided by the smallest step
in the column (a min-pool), and the result is the share of steps whose
ratio is 1. A scale with a few values missing still scores high.

| Role | Rule |
| --- | --- |
| date | nearly all cells are dates or years; or nearly all are years before 1900 and they lie on an even grid |
| geo | nearly all cells are places |
| dimension | text, or a **scale**: numbers on an even grid of 5 or more values, such as ratings 1–5, doses in steps of 5, ages 18–70 |
| measure | any other numbers |

"Nearly all" is a ramp around 85%, so a few `n/a` cells do not turn a
measure into text.

A year is read at two levels. `1900` to `2099` alone in a cell is a year
by its shape: few other quantities stay in that range. A year before
1900 is not: `1565` may be a price. So the cell only says "this could be
an old year", and two units of the column ask for more: nearly all cells
are such numbers, and they are evenly spaced, as every fifth year from
1565 or each year of a reign is. Prices between 1,500 and 1,900 in no
order stay a measure.

Text and place columns also get a **detail** unit, which grows with the
number of values and peaks at 20. It marks the finest level of a hierarchy.

Text is of two kinds, and the length of the cells tells them apart. The
cell encoder passes the number of characters of each cell on, and the
column reads their mean. Names and categories average under 20
characters; notes, descriptions and links average over 30. A unit for
**prose** rises between 24 and 32. Prose says something about a row and
is read on the point, in the hover. It is no colour and no panel, and it
takes the axis only where no column of names does: eight survey
questions with one number each are still bars of the questions.

The role is what a column looks like on its own. What it is used as is
decided against the other columns, in the slots below, and the role that
is reported follows the use: a column of evenly spaced readings that is
drawn as a measure is a measure.

Three more units say what a column may not be:

- **A date of fewer than 4 values is no time axis.** Two harvest years
  are a comparison. Such a column stands to the others as names do: it
  can be the colour or a panel, and loses the dimension to a column of
  names.
- **Among several date columns the longest is the time axis**: the date,
  not the year that stands beside it.
- **A date that describes the names is a stamp, not a time axis.** A
  column of names has several rows per name, and all the rows of a name
  carry one date: the day a price was checked, the year a shop opened.
  In a table over time the same name comes back under every date. Three
  counts decide: the rows and the distinct values of the names, and the
  distinct pairs of name and date. A stamp falls below the names in the
  dimension slot.
- **A code is no measure.** A column of whole numbers in which every
  value occurs at least twice may be a code: sex written as 1 and 2, the
  month beside a date. What decides is how it lies to the dimension. If
  every value of it occurs under every dimension value, it is a key of
  the table, like the two sexes under every age group, and can be a
  colour or a panel. If the dimension has several rows per value and the
  column has one value for all of them, it is an attribute of the
  dimension, like the month of a date, and is left out. In both cases it
  is set aside and not drawn as a measure. A column of numbers of which
  3 in 100 or more are written with a zero in front is a code whatever
  else it does: postal codes, county codes such as `01001`. It is set
  aside too, and can still be a colour or a panel.

### Date order head: day first or month first

For a column of dates such as `3/5/2024`, one head decides which part is
the day. A part above 12 anywhere in the column settles it for the whole
column. With no such part, slashes mean month first, and dots or dashes
day first. The spec writer respells the dates in the order decided.

### Relation head: crossed or parent

For every text or place column, three counts say how it lies to the
dimension: its distinct values, those of the dimension, and the distinct
pairs of the two. The pairs are counted as distinct values are: the
attention gathers the two fingerprints for each row, and the equality
attention runs on the joined fingerprint.

| Relation | Rule |
| --- | --- |
| crossed | more pairs than dimension values, and more pairs than its own values |
| parent | as many pairs as dimension values, fewer values of its own, and the dimension is text or a place |

A parent only counts on bars. A quarter is a parent of its months, and
must not cut a line into pieces.

Further gates say what the column would fit: colour (2 to 10 values), rows
of panels (up to 60) and columns of panels (up to 4). Panels are a grid,
so a crossed column is a panel only if three quarters of its
combinations with the dimension occur: 5 billing periods under 52
categories with 112 of the 260 combinations would be 52 panels that are
mostly empty. A colour needs no such fill, since bars side by side
tolerate gaps. The share of a
column's labels that carry an order (a digit or a month) is an input of
the gate for colour and moves its limit from 10 to 60: ten hues are all
that can be told apart, and 24 hours on one scale are still one chart
when the lines are steps of a gradient. A column that holds the very
names of the dimension, as the second column of a cross table does,
counts as ordered for this gate: it will be a second axis of a matrix,
not a legend, so 16 cities against the same 16 cities are one chart.
The slot for the colour also counts the size of a column against it,
and that count is switched off by the same input.

### Slots

Five attention heads point at columns, each with a "none" option. The
attention is sharp, so that two candidates that are nearly as good do not
share a slot. What a sharp attention throws away is how near the other
candidates came, and that matters: with regions and products, which one
is the axis decides what the chart is about. So the slots also report
their **ties**: the probability of each runner-up against the column
that won, a softmax over the two scores at a low sharpness.

- **The axis ties.** The dimension attention is run three more times,
  each pushed off the columns that came before, which names the first,
  second and third runner-up. The margin of each is its score below the
  winner's, corrected by what the numbers say (below), and the tie is
  `1 / (1 + e^margin)`: 50% for a column that is as good, 16% for a
  column of names beside a date.
- **The colour ties.** How good a colour the first and the second facet
  would be, set against the column that has the colour, or against
  leaving the colour empty. Three regions against four channels is 45%;
  a parent level of few values with no colour beside it is 50%; twelve
  stores are 1%.

Kinds of columns alone would make every pair of name columns a tie of
50%. Three readings of the table itself decide between them:

- **What the column explains.** For the winner and for each runner-up,
  equality attention gives every row the mean of the first measure over
  the rows with the same value of that column. The share of the
  measure's variance that lies between those means, adjusted for the
  number of values, is what the column explains. The margin of a
  runner-up shrinks by 1.2 times what it explains and grows by 1.2 times
  what the winner explains. If revenue is set by the product and hardly
  differs by region, "product on the axis" ties at 50% and "region on the
  axis" at 22%. A parent level explains less than its children, so a
  roll-up ranks below a true rival.
- **The same axis under other labels.** A runner-up with one value for
  each value of the dimension, and the other way round, would draw the
  same chart with other names on it: the day a period closed beside the
  month. It is no candidate. The relation layers report this from the
  counts they already make.
- **Measures.** A column that the chart shows as a measure, or that
  repeats one, is no candidate for the axis. Set against another measure
  it is a scatter, which is an alternative of its own.

The ties are five inputs of the chart network, which decides whether a
placement is offered and where it ranks (see
[Alternatives](#alternatives)). Asked for a placement, the type network
reads the table again with that runner-up on the axis, or with the
colour and a facet changed over. Every other slot, the measures and all
the evidence are then worked out anew for that reading.

- **Dimension.** First the table is asked whether its rows are things. A
  column of text or places **names the rows** if it has 6 names or more
  for every 10 rows and the table has several columns of numbers. Such a
  column is the dimension, ahead of a date and ahead of a scale: 406 rows
  with 311 car names are cars, and the model year is one of their
  attributes, not a time axis. The same reading takes a running number
  out: a column of evenly spaced numbers looks like a scale, but beside
  names of the rows it is an identifier if the first other number jumps
  along it and every row has a value of its own, and then it is neither
  dimension nor measure. Obesity by state is bars by state, not points
  over the id of the state. Two more kinds of number are set aside in
  the same way, also where they are not evenly spaced. A **key**: whole
  numbers, one of its own in every row, rising down the table, along
  which the first other number jumps, such as an id from a database or a
  county code; it may fall back in a few rows, as long as it rises
  in 93 of 100. The jump matters: the years in which reigns began are
  whole, unique and rising too, but the years in which they ended follow
  them. A **key in no order**: whole numbers, one of its own in every
  row, and crowded. Draw as many values from a range as the table has
  rows and some will fall on each other, about rows squared over twice
  the range. 3,000 artists with ids up to 19,000 should show some 240
  such meetings and show none, so the numbers were not measured but
  handed out, provided no other number follows them: a rank is unique
  and crowded too, but a rank in another year runs along it, and it
  stays a measure. The network asks for 20 meetings that did not happen:
  populations are unique because their range is vast, and 30 shares
  between 55 and 96 that all differ give only 11, and stay measures.
  This one needs no second number, so a table of names and ids is a
  table and not a chart of the ids. And a **row number**: it starts at 0 or 1 and goes up by exactly
  1 in every row, whatever the other numbers do. A rating from 3.1 to 4.9 or a count of ports
  is evenly spaced too, but repeats, and stays a measure. One number
  beside the names is not enough: an order log with a date, a reference
  and an amount stays a line over the date.
  Otherwise a date beats a place or text, which beat a number. Among
  text and places, the one with most detail wins: cities before countries
  before regions. Prose and a date that is a stamp come after every
  column of names. A scale beats a text column with little detail, so doses
  for three compounds run along the doses. Among other numbers, one only
  counts if another is left to be the measure. Earlier columns win ties.
- **Colour.** The crossed column with the fewest values, if it has 2 to 10.
- **First facet.** The nearest parent, else the crossed column with the
  most values. It may run down the page, so it may have up to 60. It
  cannot be the colour column.
- **Second facet.** Another crossed column of at most 4 values.
- **Colour, if still free.** A further parent, such as the region above
  the country of a city.

Every numeric column that is not the dimension is a measure, unless it
repeats an earlier column cell for cell, as a column of labels for the
same numbers does. Equality attention compares the two cells of every
row; a column whose cells all find their match is a copy, and the report
lists it as not shown. Three more
attention heads pick the measures of a scatter, its x, y and size. Each is
pushed off the columns the ones before it took, and leans away from the
measures that share an axis with them: of six measures of a car, the
second axis is displacement and not the number of cylinders, which lies
on the scale of the first. A dimension
that fits no slot is left out, and the measure is averaged over it; the
report says so.

The inputs of the chart network are what the attention reads off the
chosen columns. The number of distinct keys (dimension, colour and both
facets together) is counted with the same equality attention.

### Measures by axis

A chart plots every measure it is given. Several measure columns can be
drawn as colours on one axis only if their values lie near each other:
rates around 3.7 next to rates around 0.27, a day count and a percent
change would give one visible line and three flat ones. So the type
network sorts the measures into groups that share an axis each, and the
chart network gives each group a panel with an axis of its own.

The first measure sets an axis. Min and max pooling give the range of
every column, an attention reads the range of the first measure, and all
ranges are divided by its largest value. Another measure joins if its
range comes within half of that value of the first's range, and if its
own largest value is at least a tenth of it, so that life expectancy does
not join income as a row of invisible bars. It must also leave the first
one visible: at most four times its size, so that kilowatt-hours in the
thousands get a panel of their own next to costs in the hundreds. The same two layers then run
again on the measures that are left: an attention picks the first one
without an axis, the measures near it join, and so on until none is left.

The chart network gets two numbers: `together`, the size of the largest
group, and `groups`, the number of axes. All measures stay measures: they
can also be the axes of a scatter, where different scales are the point.

### What the numbers say about the measures

What a measure is called says little: a rate may be named `churn`, a
count `col_7`. So the questions that decide a chart are put to the values
themselves.

**Do the values add up?** Stacked bars, a stacked area and a pie claim
that they do. Three kinds of evidence are read, and each is an input of
the chart network:

- `whole`: the share of the measure cells that are whole numbers. Counts
  add up, and a table of nothing but whole numbers is most likely one of
  counts.
- `parts`: a measure column is the sum of others. For each of the first 8
  measures, the sum of every pair of the others, and of all the others, is
  compared with it row by row, on at least 3 rows. A unit fires when the
  largest remainder is under half a percent of the values. The column that
  is the sum is remembered as a total.
- `shares`: the values add up to the same total everywhere. With one row
  per pair of dimension and colour, the equality attention sums the rows
  of each dimension value; without a colour column, each row sums its
  measure columns, totals left out. The same unit fires when the sums
  differ by under half a percent: 100 in every year, or 1 in every row.

**Are the values ratios?** `square` says that the dimension and the
colour hold the same set of values, as `from` and `to` do in a table of
exchange rates: the values of both columns in one line have as many
distinct values as each column alone, or one in twenty more, so that a
name spelled differently on the two sides does not undo a table of 28
cities. In such a table each row attends to
the row that runs the other way, B to A for A to B, by the product of two
equality scores. `reciprocal` is the share of those pairs whose two
values multiply to 1, within 2%.

**How far do the values range?** `orders` is the number of powers of ten
between the smallest and the largest value that one colour scale would
show, and 0 if any of them is not above zero. That is the first measure,
or, where the measure columns themselves are the colours, all the
measures that share its place.

### Spans, positions, hours and cross tables

Four more things are read from the values, the first three each as one
input of the chart network.

A **span**: there are exactly two measures, and the first is never above
the second. Two small layers read three counts: the number of measures,
the share of rows where the first is not above the second, and the share
where it is strictly below. The first share must reach 99.75%, a ramp
that one bad row in 200 already stops; the second about 85%, so that two
columns that are mostly equal are no span. Start and end of a project,
low and high of a day, birth and death are spans. Height and weight are
not: nothing keeps one below the other. The order is that of the
columns, so `end, start` is no span.

A **position**: a latitude and a longitude. The two columns are then
no measures of a chart: they are where the point goes. It is found in
one of two ways.

By the header: the letters of a header end in `lat` or `latitude` for
one column and in `lon`, `long`, `lng` or `longitude` for another,
weighted by the probability that the table has a header at all; both
must be numbers, within ±90 and ±180. One unit is the AND of the two.

By the values, where no header says it: `y` and `x`, `a` and `b`, or
titles in another language. Two small layers read seven numbers for
each pair of columns that stand side by side, and their unit is the AND
of all of these:

- most cells of both columns are written to four decimals or more (the
  `fine` bit of the cell encoder; the share must pass 60%, since one
  value in ten ends in a zero that is not written);
- one stays within ±90 and the other within ±180;
- read as places, at least 80% of the rows lie on land. This is a
  memory, as the place names are: a grid of 2 by 2 degrees that says
  where the land is, with the coast one cell wide,
  [`python/land.json`](python/land.json), made from the outlines by
  [`tools/land.py`](tools/land.py). Each row looks up its cell;
- no third column of the table is written so finely, for then no two
  of them are a pair;
- the dimension is no date: rows in time are a series, not places.

The last two are there because of rates of exchange, which are fine
decimals that lie where they fall: a table of them by the month was
drawn as a map until they were added. Both orders of the pair are
tried. The latitude is the one that cannot be the longitude, or else
the order that puts more rows on land, or else the first of the two.

An **hour of the day**: a column of whole numbers from 0 to 24 with 13
different values or more. Twelve could be the months and fewer could be
anything; the days of a month and the weeks of a year go beyond 24. The
input `hours` is on where such a column is the colour beside a date on
the axis. The two are then one moment in two columns. With one measure
the chart network draws them as a grid of day against hour, and it
offers them as one line (see the forms and the alternatives).

A **cross table written wide**: the table has three measure columns or
more, at least 85% of their titles are values of the dimension, the
dimension is text and no colour was found. Distances between 16 cities
with a column for each city are such a table. The titles are compared
with the names of the rows by the same equality attention that counts
distinct values. This is no input of the chart network: where the unit
fires, the table is written out as a row for each pair (the name of
the row, the title of the column, the value) and read again from the
start, so that everything that holds for a cross table in three columns
holds for this one.

### Smoothness: curve or cloud

When the dimension is a number, a line claims that the measure is a
function of it. Whether that holds is measured by four layers:

1. **Layer normalisation.** The dimension and the first measure are each
   brought to mean 0 and spread 1, so units do not matter.
2. **Equality attention.** Rows with the same value of the dimension
   attend to each other and take the mean of their measure. Many rows per
   value are thus read as the curve of their means.
3. **Neighbour attention.** Every row attends to the row with the next
   larger value of the dimension; rows with a smaller or equal value are
   masked. This orders the rows without sorting them.
4. **Jump.** The distance between a row's measure and the measure it
   attends to, averaged over the rows.

| Shape | Mean jump |
| --- | --- |
| a smooth curve of 40 points | 0.1 |
| the same with 5% noise | 0.2 |
| 12 points on a straight line | 0.3 |
| a cloud with correlation 0.9 | 0.4 to 0.8 |
| an unrelated cloud | 1.1 or more |
| 60 ages with 50 noisy rows each, a trend in the means | 0.1 |
| 80 lengths with 4 animals each, unrelated | 0.9 |

A ramp around 0.38 turns the jump into a **cloud**. There is no rule
about how often values may repeat: because the jump is read on the means,
3,000 customers over 60 ages are a curve if their means form one, and
342 penguins over 80 beak depths are a cloud because their means still
jump.

The strength of the correlation plays no part. An unrelated cloud is a
finding too.

## The chart network

[`python/chart_net.py`](python/chart_net.py): 40 inputs → 116 ReLU (ramps)
→ 26 ReLU (decisions) → 38 ReLU (alternatives and details) → 128 logits. Each layer
reads all the layers before it. All counts are raw counts.

| Input | Meaning |
| --- | --- |
| `temporal` | the dimension is a date |
| `numeric` | the dimension is a number |
| `categorical` | the dimension is text or a place |
| `distinct` | distinct values of the dimension |
| `repeats` | rows minus distinct values of the dimension |
| `rows` | rows |
| `series` | a colour column was found |
| `series_distinct` | distinct values of the colour column |
| `key_repeats` | rows minus distinct keys: dimension, colour and facets together |
| `measures` | number of measure columns |
| `facet1` | a first facet column was found |
| `facet1_distinct` | its distinct values |
| `facet1_nested` | it is a parent of the dimension |
| `facet2` | a second facet column was found |
| `ordered_labels` | share of dimension labels that hold a digit or a month word |
| `negative` | share of measure cells below zero |
| `series_ordered` | share of the colour column's labels that hold a digit or a month word |
| `measures_ordered` | the same for the names of the measure columns |
| `cloud` | the first measure does not follow the numeric dimension smoothly |
| `together` | the largest number of measure columns that share one axis |
| `groups` | number of axes the measure columns need: 1 if they all lie near each other |
| `square` | the dimension and the colour hold the same set of values: a cross table |
| `orders` | powers of ten between the smallest and the largest value that one colour scale would show |
| `whole` | share of the measure cells that are whole numbers |
| `parts` | a measure column is the sum of others, in every row |
| `shares` | the values add up to the same total for every dimension value, or in every row |
| `reciprocal` | in a cross table, the value from A to B times the value from B to A is 1 |
| `axis_tie`, `axis2_tie`, `axis3_tie` | the probability of the first, second and third runner-up for the dimension: 50% for a column that is as good as the winner |
| `colour_tie`, `colour2_tie` | the same for the first and the second facet as the colour |
| `spread_tie` | the probability of the other reading of one measure in groups: the spread where the mean is given, the mean where the spread is |
| `span` | exactly two measures, and the first is never above the second: a start and an end |
| `position` | a latitude and a longitude were found: the rows are places |
| `geo` | the dimension is a place by its name: a country or a state |
| `floor` | the smallest value of the measure that is shown, as a share of the largest; 0 if any value is zero or below |
| `hours` | the colour column holds the hour of the day, beside a date on the axis |
| `skew` | how lopsided the first measure is: the mean of its cubed values after layer normalisation, without its sign. About 0 for a bell, 2 and more for incomes or waiting times |
| `reach` | powers of ten between the largest size of a value and the size that one value in ten lies below, zeros left out; 0 if all values are above zero |

- **Layer 1** has ramps and flags, 116 units in all. Two units `relu(k(v − t) + ½)`
  and `relu(k(v − t) − ½)` subtract to a ramp from 0 to 1 around `t`. Most
  are steps between two whole numbers, and neighbouring steps on one count
  share a unit: the upper unit of "at least 2 measures" is the lower unit
  of "at least 3". "Values repeat" allows 1 repeat per 200 rows, and
  "enough numbers for a curve" is a slow ramp: 11 values give 25%, 12
  give 75%.
- **Layer 2** holds the decisions, as AND gates of the form
  `relu(sum of n terms − (n − 1))`:
  - *line over time*: temporal and at least 4 values;
  - *curve*: numeric, at least 12 values, a measure, and not a cloud;
  - *histogram*: numeric, at least 12 values, and no measure at all: the
    numbers are put into bins and counted;
  - *scatter over a number*: numeric, at least 12 values, and a cloud;
  - *scatter over names*: at least 12 names that label the rows, 6 or more
    for 10 rows, and 2 measures or more, of which at most 3 share an axis,
    and which are no span;
  - *range*: names, a span, at least 6 of them, one row for each;
  - *areas possible*: places by name, one measure, one row for each, at
    least 3, no colour; and *a map for each measure*: the same with two
    measures or more;
  - *records*: names that do not repeat, and no measure;
  - *size*: a scatter with a measure to spare (one gate per form);
  - *wide measures*: 2 to 10 measure columns on one axis;
  - *measures apart*: the measures need several axes, or there are several
    and the colour is taken by a series (one gate each);
  - *a lone value whose rows repeat*;
  - *facet in columns*: a crossed facet of at most 4 values, on bars, with
    no second facet;
  - *by value*: a categorical dimension whose labels carry no order;
  - *matrix*: names against the same names, one value per pair, one
    measure;
  - three ORs, each a ramp: *something is the colour*, *the measure is
    split into parts*, and *the numbers show that the values add up*
    (whole numbers, a column that is the sum of others, a constant
    total, or rows that are counted).
- **Layer 3** holds the alternatives, the ordered colours, *density* (a
  scatter of either kind, about 1,000 rows or more, and no position),
  *areas* (areas possible, and 26 places or more), *median* (several
  rows fall on a mark and the measure has a long tail: `skew` of 1.5 or
  more),
  and *panels per
  measure*: the measures are apart, and the chart is neither a single
  value nor a scatter. It reads the
  decisions, so "a line with colour whose parts add up" is one gate.
- **The output** writes the logits of fifty-two heads, each a softmax over
  the values that one place in the spec may take. It reads all three
  layers, so no unit exists only to carry a value forward.

The limits live in one file, [`python/limits.py`](python/limits.py): 10
colours, 60 rows of panels, 4 columns of panels. The type network applies
them when it fills a slot, and the chart network trusts a filled slot.

| Head | Tokens |
| --- | --- |
| `mark` | `bar`, `line`, `text`, `point`, `rect` |
| dimension channel | `y`, `x`, `detail` |
| dimension `type` | `nominal`, `ordinal`, `temporal`, `quantitative` |
| measure `aggregate` | `none`, `mean`, `count`, `median` |
| `color` | `none`, `series`, `measures` |
| first facet | `none`, `row`, `nested row`, `column` |
| second facet | `none`, `column` |
| `sort` | `none`, `ascending`, `-measure` |
| `size` | `none`, `measure` |
| `color.scale` | `categorical`, `ordinal`, `two hues` |
| `measure.scale` | `sequential`, `diverging`, `log`, `ratio`, `symlog` |
| `measure.facet` | `none`, `row`, `column` |
| `stack` | `stacked`, `grouped` |
| `bin` | `none`, `binned` |
| `form` | `plain`, `range`, `density`, `map`, `areas`, `table`, `heatmap`, `pairs` |
| `measure.zero` | `zero`, `free` |
| `bin.max` | `10`, `20`, `40` |
| `time.unit` | `none`, `month` |
| `line.points` | `no`, `yes` |
| `alt.table`, `alt.columns`, `alt.dots`, `alt.pie`, `alt.area`, `alt.heatmap`, `alt.scatter`, `alt.bubble`, `alt.grid`, `alt.bars`, `alt.stacked`, `alt.treemap`, `alt.plain`, `alt.areas`, `alt.strip`, `alt.boxplot`, `alt.parallel`, `alt.line`, `alt.grouped`, `alt.moment`, `alt.errorbars`, `alt.smooth`, `alt.path`, `alt.share`, `alt.dumbbell`, `alt.pairs`, `alt.against`, `alt.axis`, `alt.axis2`, `alt.axis3`, `alt.colour`, `alt.colour2`, `alt.spread` | `no`, `yes` (one head each) |

The fragment is the most probable token of each head, written at its place
in the spec. `none` means the property is left out. `series` adds a nominal
colour channel. `measures` adds a `fold` transform, which turns the measure
columns into the pair (`key`, `value`), and colours by `key`. The measure
is averaged if several rows fall on one mark.

A table without a measure column is counted: the aggregate is `count`,
and the measure is the number of rows. Tickets by team, one row per
ticket, are bars of the number of tickets, stacked if a second column
splits them, since counts add up. A single column of many numbers is a
distribution, and `bin` makes it a histogram: the numbers along x in
bins, the number of rows in each as the bar.

Every spec carries a hover: `config.mark.tooltip`, so that each mark
says the values it stands for. A chart of one point per row says more:
every column that has no channel, the notes and descriptions above all,
is listed on the point, so no text of the table is lost because it could
not be drawn.

`measure.facet` draws every measure when they cannot share one axis. The
panels go down the page if the rows are free. If a facet holds the rows,
they go side by side, up to four measures and only if the columns are
free. Each panel has its own measure axis and its name above it. Without
a colour column, the panels are the axis groups, and measures that share
a group keep their colours in one panel. With a colour column, each
measure gets a panel and the colours stay the series:

| Table | Chart |
| --- | --- |
| `country, gdp per head, life expectancy` for 8 countries | two panels of bars, one per measure |
| `month`, two rates near 3.7, two near 0.27, a day count, a percent change | four panels of lines; the paired rates share a panel, in two colours |
| `month, region, revenue, orders` | a panel per measure, a line per region in each |

`stack` says how bars of several colours stand. Stacked bars claim that
the colours are parts of a whole. The two mistakes do not cost the same:
bars side by side that could have been stacked lose a total, while a
stack of values that do not add up shows a number that means nothing. So
the bars stand side by side (`yOffset`) unless the numbers show that the
values add up, by one of the three kinds of evidence above, and unless
several rows fall on one mark and are averaged. Units sold by region and
product are stacked. GDP growth and stock growth in percent are two bars
per region, and so is revenue with cents: nothing in `1204.50` says that
it adds up. There the stacked bars are one click away, as an alternative.
The columns alternative of a line follows the same head.

A column that is the total of the others is left out of a stack, where it
would count everything twice. Side by side it is drawn like any other.

A cell without a value is written into the data as `null`. Bars and
points leave it out; a line breaks there, and a value that stands between
two gaps is drawn as a point.

Four heads set details that Vega-Lite would otherwise set by a default
that does not know the data. Each was a threshold in the spec writer, or
missing, and is a unit of layer 3 now:

| Head | Decides | Rule |
| --- | --- | --- |
| `measure.zero` | where the measure axis starts | `free` for a line, or a scatter over a number, whose values keep to the upper half of an axis from zero (`floor` of 0.5 or more): a share price between 180 and 220 is drawn between 180 and 220. Bars always start at zero, since their length is the value |
| `bin.max` | how many bins a histogram may have | 10 for a few rows, 20 from 100 rows, 40 from 400 |
| `time.unit` | whether counted dates are put together | `month` where rows are counted over 60 or more different dates: a log of incidents is a bar per month, not a comb of single days. Measured values are never put together |
| `line.points` | whether a line marks each point | `yes` up to 24 points and 10 lines: on a short line the points are the data, on a long one they are clutter |

### Matrix

A table of names against the same names, such as currencies against
currencies or teams against teams, is a matrix, and bars cannot show it:
49 bars in 7 groups say less than 49 cells. The mark is `rect`: the
dimension on y, the colour column on x, both in the order of the table,
and the measure as the colour of the cell. Each cell also says its value,
and the colours are kept light enough to read it; with more than 12
columns there is no room for a number in each cell, so the cells are
small squares in the full range of the colours. The bars stay
available as an alternative.

The same table may be written wide, with a column for each name: the
type network sees that the titles of the columns are the names of the
rows (see "Spans, positions, hours and cross tables"), the table is
read in its long form, and the matrix is the chart. The **i** button
says so: "a cross table of 16 rows × 16 columns read as a row for each
pair".

`measure.scale` picks the colours of a measure shown as colour, here and
in the heatmap alternative:

| Token | When | Colours |
| --- | --- | --- |
| `diverging` | values on both sides of zero | two hues that meet at zero |
| `ratio` | a cross table whose values are reciprocal: there times back is 1 | a log scale with two hues that meet at 1 |
| `log` | a factor of 100 or more between the values, all above zero | a log scale of one hue |
| `symlog` | the same width where a log scale cannot be used because some value is zero or below: `reach` of 2 or more | a scale with equal steps for equal factors that runs through zero; one hue, or two that meet at zero where values lie below it |
| `sequential` | otherwise | a plain ramp |

Trips between 8 stations show `symlog` on the first chart: nothing from
a station to itself, 20 to 26,000 between the others. A plain ramp
shows the three large stations and leaves the rest one pale colour; a
log scale has no place for the zeros on the diagonal. Visits by page
and day show it on the heatmap offered beside the bars. The number in
each cell of a matrix is written short from a thousand up, 15.3k and
not 1.53e+4.

Cross rates from 0.005 to 200 on a plain ramp show one dark column and
nothing else. As ratios they show what the table is: the rate from A to B
in one hue, its inverse from B to A in the other, and 1 on the diagonal.

### Scatter

A scatter is the chart when the rows are things: nothing in the table puts
them in an order that a measure follows. Every row is then a point, and
nothing is averaged. It comes in two forms:

| Table | Chart |
| --- | --- |
| a numeric dimension that the first measure does not follow, also not in its means (`height, weight`; one row per penguin) | the dimension on x, the first measure on y |
| 12 or more names that label the rows, with 2 measures or more (`country, gdp, life expectancy`; one row per car) | two measures on x and y; the names go to `detail` and label the points |

A date, or a smooth curve, makes a line instead. Fewer than 12 points
make bars, and so do four or more measures on one axis, which are one
quantity in many columns, such as four quarters. That holds while the
measures need few axes: each further axis allows four more on the first.
A car with 11 numbers, 7 of them small enough to share an axis and the
others on three axes of their own, is a point, not 11 bars. A spare measure becomes
the size of the points: the third column of numbers in the first form,
the third measure in the second. With more measures than that over a
number, each measure is a colour.

Over names, a fourth measure has no channel left: a size shows three
and leaves the rest out. So from four measures on the chart is **every
pair** of them, the form `pairs`: a panel for each two measures, with no
limit to their number. Each column of panels shares its measure along
x and each row its measure along y, each pair is drawn once, and an
axis is named once, at the edge. The panels shrink as the measures
grow, down to 70 points a side: 9 numbers of 26 laptops are 36 panels,
6 numbers of 400 cars are 15. The points with two axes and a size are
still decided underneath, as under every form, and are the first
alternative. With three measures the bubbles stay the chart, since
they show all three, and every pair is one click away.

A parent level of the names groups the points as it groups bars. Bars of
one parent stand together under its name; points of one parent share a
colour. The decision of the networks is the same token, `nested row`; only
the drawing differs. So the region of a country and the origin of a car
become the colour of their points.

Which measure goes on x cannot be seen from the data. It is the first in
column order.

### Forms: range, density, two maps and the table

The marks of Vega-Lite do not cover every chart, and some charts are one
mark drawn in a way of its own. The head `form` says which. `plain` is
every chart described so far. The other five keep all the other tokens
as they are: the bars or points underneath are still decided, and are
offered as the alternative `plain`, so nothing is lost by the form.

| Form | When | Drawing |
| --- | --- | --- |
| `range` | names, a span, at least 6 names, one row for each | a bar for each name from the first measure to the second, in the order of the starts; a parent level of the names is the colour |
| `density` | a scatter with many points: none at 750 rows, certain from 1,250 | the plane of the two numbers in 40 bins each way, each bin coloured by the number of rows in it |
| `map` | a position | a point for each row at its longitude and latitude, over the outlines of the countries, in a Mercator projection cut to the points with a margin; a measure that is no coordinate is the size, a grouping column of up to 10 values the colour |
| `areas` | the dimension is a place by its name, with one measure, one row per place, no colour, and 26 places or more | each country or US state filled with a colour for its value, the others in grey; the world is cut to the countries of the table, the United States are drawn whole |
| `table` | names that do not repeat and no measure | the table itself |
| `pairs` | a scatter over names with 4 measures or more, also where the points are many | every pair of the measures, a panel each; a parent level of the names is the colour |
| `heatmap` | dates on the axis, the hour of the day as the colour (the input `hours`), one measure, one row for each day and hour | the days across, the 24 hours down, each cell coloured by the value; values on both sides of zero in two hues that meet at zero |

They answer different questions about the same marks. A range says
that two numbers of a row belong together as one length; side by side as
two bars they would be compared with each other, which is not the point
of a start and an end. A density is what a scatter turns into when the
table grows: 1,500 houses as points are a blot whose inside cannot be
read, and the count per bin shows where the houses are. The limit is a
ramp on the number of rows, and it is the first decision here that looks
at the size of the table as a problem of drawing and not of reading. A
position wins over everything else, at three times the weight of any
other form: a table of airports is also a table of names with two
numbers, and would be a scatter of latitude against longitude, which is
a map without its outline and with the wrong proportions.

A map of many points stays a map: it is not binned. 3,376 airports are
drawn as small points, and where they pile up is the information.

The map of areas is the second decision that looks at size. Bars are
read more exactly than colours, so up to 25 places stay bars, sorted by
value, and the map is an alternative. A list of 50 states or 170
countries is long, and what it cannot show is where the values lie: from
26 places on the map is the chart and the bars are the alternative.
Which map it is, is looked up and not decided: the names are searched
among the countries and among the states, and the map that knows more of
them is drawn. Georgia is in both, and falls to whichever the other
names point to. The type network has already said that the column holds
places, by its lexicon; the drawing only needs the outline for each.

The table is the answer where there is nothing to measure and nothing
worth counting. A staff list with a name, a role and an office has no
number. The rule for a table without a measure is to count the rows, and
that gives bars of counts by team where the teams repeat. Where the
dimension is the name of each row, every count is 1. The table is then
shown as it is, and the counts by another column are placements one
click away.

### Panels

The page scrolls down and not sideways, and that decides the direction.

| Case | Panels |
| --- | --- |
| lines, any facet | rows: the time axes line up under each other |
| bars, a parent | `nested row`: one row per parent, each with only its own children on the axis, as Tableau nests dimensions |
| bars, one crossed facet of up to 4 values | columns: the bars line up side by side |
| bars, a larger facet, or two facets | rows, and the second facet in columns |

The limits are 10 colours (60 for values in an order), 4 panels side by
side and 60 down the page:
about ten screens of six short panels. Large sets of panels are for
exploring, so this limit is about what can still be displayed, not what
can be read at a glance. Rows of panels are ordered by their mean, largest
first, unless there are columns of panels too: Vega-Lite then orders the
labels of sorted rows differently from the rows, so they keep their
plain order.

No axis title repeats from panel to panel. The name of the dimension of
nested bars joins the name of the rows ("region / country"). The name of
the measure is shown once for the whole chart: at the top left for lines
in rows, under the panels for bars in columns. This is done when the spec
is written; the network does not decide it.

### Order of the bars

| Dimension | Sort |
| --- | --- |
| names with no order: regions, countries | by value, largest first |
| labels with an order of their own: `18-24`, `65+`, `Jan` | as in the file |
| a scale: ratings 1 to 5 | ascending |
| dates | none; Vega orders them |

### Colour scales

Vega-Lite has the schemes, and picks one from the type of the field
alone. The network chooses the type, from what the type network knows:

| Colour shows | Scale | In the spec |
| --- | --- | --- |
| names with no order: regions, products | a set of distinct hues | `nominal` |
| names with an order: `18-24`, `Q1`, year columns | one hue from light to dark | `ordinal` |
| more than 10 values with an order: 24 hours | two hues with a gradient each: blue from dark to light for the first half, orange from light to dark for the second | the token `two hues`: `ordinal` with a `range` |
| a measure with nothing below zero (heatmap, density, map of areas) | one blue ramp, light to dark | `quantitative` with a `range` |
| a measure on both sides of zero (heatmap) | two hues that meet at zero | scheme `redblue`, `domainMid` 0 |

Where both a series column and measure columns could be the colour, the
scale follows the one in use.

The spec writer adds one thing: the values of the colour field are listed
in the order of the table, in every spec. A value therefore keeps its
colour from the chart to each of its alternatives.

The palette for names is Vega's default, `tableau10`. The ramps are set
in one function of the spec writer, `paint`, so that every chart and
alternative uses the same ones: an amount is always one blue from light
to dark, never a run through yellow and green, and two hues are kept for
the cases where the data has two sides (zero in the middle, or two
halves of an order). On a map of areas the ramp starts at a blue that is
clearly darker than the land without a value, which is nearly white
with a thin grey outline.

### Alternatives

Most tables can be shown in more than one way. Thirty-one further heads say
which other displays would work: twenty-five change the mark, five change where
the columns are placed, and one is the other reading of a measure in groups. Each is a head of its own with the tokens
`no` and `yes`, since several can hold at once, and the probability of
`yes` is the score of the alternative. An alternative is offered if its
score is above 50%.

Each score is a soft AND of conditions. Where a condition is a matter of
degree it is a slow ramp, so the score falls off near the limit:

| Alternative | For | Conditions | Score |
| --- | --- | --- | --- |
| dots | bars and lines | there is more than one value | 100% |
| stacked bars | bars with colour that stand side by side | not averaged, nothing below zero, more than one value | 100% |
| every row (strip) | bars that are means | several rows fall on a bar; with several measures a panel for each | 100% |
| box per group | the same | and 5 rows or more for each bar | 100% |
| area | lines | not averaged; with colour the bands are stacked, and nothing is below zero; without colour one measure, which may fall below zero | 100% |
| heatmap | bars and lines with colour, or with panels in place of a colour | the colour, or the panel column, is crossed with the dimension, not its parent; with panels: one measure and no second set of panels | 100% |
| grid of bubbles | bars and lines with colour | as the heatmap, with the value as the size of a bubble and each row in its own colour; nothing below zero | 100% |
| scatter | bars and lines with exactly 2 measures | at least 5 points | 75% at 5 points, 100% from 6 |
| bubbles | bars and lines with exactly 3 measures | at least 5 points; nothing below zero | as scatter |
| line | bars | the dimension has an order (dates, a scale, labels such as `18-24`) and at least 3 values: the bars joined up | 100% |
| bars side by side | stacked bars | the bars are stacked because the values add up, one row per bar, or because rows are counted | 100% |
| one line over days and hours | lines over dates with an hour of the day as the colour | the input `hours`; one row for each day and hour | 100% |
| columns (upright bars) | lines | at most 4 colours; no loss where there is colour; few enough points | 100% up to 12 points, 90% at 15, 50% at 24, 0% from 36 |
| pie | bars | names, not dates or a scale; no colour; one row per slice; no value below zero; few slices | 100% up to 5 slices, 95% at 6, 5% at 7 |
| treemap | bars over names with one measure | one row per name, at least 3 names, nothing below zero, no colour from a crossed column and no second facet | 100% |
| bars | a matrix | none | 100% |
| map of areas | bars or points over places by name | one row per place, at least 3 places, no colour; one measure and fewer than 26 places, where the map is not the chart already, or 2 measures or more, a map for each | 100% |
| mean and spread (error bars) | bars that are means or medians | the same as every row | 100% |
| density curve | bars that are means, or a histogram | bars: one measure, 8 rows or more for each bar, no panels; a histogram: always | 100% |
| connected scatter | lines | exactly two measures, no colour, no panels, one row for each step | 100% |
| shares of each bar | bars with a colour column | one row for each part, nothing below zero, the bars do not all add up to the same total already, the colour is no parent level | 100% |
| the two ends, joined (dumbbell) | a range | none | 100% |
| every pair | bars, lines and points with 3 measures or more | at least 5 points, no second set of panels, no position; not where it is the chart already | 100% |
| against one measure, once for each measure | the same | the same, and also where every pair is the chart | 100% |
| parallel lines | names with 3 measures or more | one row per name, at least 3 names, no colour from a crossed column and no second facet | 100% |
| the bars or points under a form (`plain`) | a range, a density, a map, a map of areas, the table, every pair | none | 100% |
| table | everything but a single value | none | 100%, falling to 95% from 30 to 300 rows |
| another column on the axis (three heads: first, second, third runner-up) | everything | its axis tie is 20% or more | rises with the tie |
| colour changed over with the first or the second facet (two heads) | everything but a single value and points over names | its colour tie is 20% or more | rises with the tie |

Stacked bars, a stacked area and a pie are refused for averaged values
and for values below zero, which cannot be parts of a whole. They are
offered without proof that the values add up: as the recommendation such
a chart would be a claim, as an alternative it is a choice of the reader,
who knows the data. A stacked area leaves out a total, as a stack of bars
does. A pie is allowed in panels: one pie
per panel. A pie, a heatmap and a grid of bubbles are not offered when
the measures are in panels: they would need the channel that the measures
hold.

The alternatives are ranked by score. Among those that work equally well,
the one that changes least comes first: the plain form, the density
curve, dots, the two ends of a range, every row, boxes, the mean and
spread, stacked bars, bars side by side, shares, columns, area, pie, treemap, map of areas, heatmap,
grid, bars, scatter, bubbles, every pair, against one measure, parallel lines, table. A matrix offers neither dots nor a heatmap: it is one. Dots keep everything but the mark; a table drops
the chart. This order is a small bias on each head, so it shows in the
scores: 99.97% for the curve, 99.75% for a table. The density curve
comes before dots and every row because it answers the question bars of
a mean or a median leave open, how the rows of each group are spread,
in one picture that stays readable at any number of rows.

A treemap shows the values as areas, and is the one alternative that
gains from a hierarchy: where the names have a parent level, the parents
are laid out first and their children inside them, and a parent is a
colour. 30 countries in 5 regions are then 5 blocks whose sizes can be
compared as wholes, which bars in panels do not show. It is refused where
bars are averaged or values fall below zero, as a pie is, since an area
is a part of a whole. Every other alternative of a range, a density or a
map is drawn from the plain chart under it.

Three alternatives show what the first choice holds back. Where a bar is
the mean of several rows, **every row** is drawn as a point beside its
group, and from 5 rows per bar on the groups are also offered as
**boxes**. These work with a colour and with panels, so the 244
restaurant bills by day, sex and smoker, which the spread reading below
does not reach, can still be seen bill by bill. They work for bars over
names and over a short scale, such as ratings from 1 to 5, and for
several measures, each in a panel with an axis of its own: the bill and
the tip by day are two rows of boxes side by side. A single line has an
**area** under it also where it falls below zero, since one area fills
to the zero line from either side; stacked bands do not, and are still
refused there.

Five more are drawn from what is read already. Where bars are means,
the **mean and spread** shows each mean as a point with one standard
deviation of its rows to either side, and from 8 rows per bar the
**density curve** shows the whole distribution of each group as a
smooth curve on one axis, a row for each group; a histogram has the
same curve in place of its bins. Two measures along a date or a scale
can be set against each other and joined in that order, a **connected
scatter**: price against units sold, month by month, with the first and
the last month named. Bars split by a colour can be drawn as **shares
of each bar**, where totals that differ make the parts hard to compare;
it is not offered where every bar already adds up to the same total,
below zero, or where the colour is a parent of the bars. And a range
can be drawn as **its two ends**, a point each with a rule between
them. None of these needed a new reading of the table: the rows per
mark, the number of measures, the order of the axis, the totals and
the span were inputs before. Where named rows have
many measures, bars show those that share an axis and a scatter with a
size shows three. Two alternatives set the measures against each other
without leaving one out, for bars, lines and points alike, from three
measures on. **Every pair** is the grid of scatters described under
"Scatter". **Against one measure** puts that measure along x in every
panel and each of the others along y in a panel of its own; the head
says yes or no once, and the pipeline writes one such alternative for
each measure, named after it, so that with 9 measures there are 9 of
them, each a different base. Where the names have a level of the
hierarchy that the colour does not show, such as the provider of a
model whose status is the colour, that level stays: a row of panels for
each of its values and a column for each other measure, so that both
the hierarchy and every measure are on the page. A measure that never
shares a row with the base has no column. A wide table of months by
region then also offers region against region. Neither is offered for places,
which are a map and not numbers to compare. **Parallel lines** also show all: a line for each name
across every measure, each measure on a scale of its own from its lowest
value to its highest, a parent level as the colour. The 9 numbers of 26
laptops are then one picture.

The heatmap had been limited to the 10 values that a colour allows. A
second dimension with more values becomes panels, and where it is
crossed with the first the panels are also a grid, so the heatmap is
offered for them too.

A temperature for each hour of 14 days has three good pictures, and all
three are there. The recommendation is the heatmap of day against hour:
24 lines cross each other, and a grid shows the rhythm of the day down
each column and the change over the two weeks along each row at once.
It is a form, like the range and the maps, so the chart under it is one
alternative: one chart with a line for each hour, in two hues with a
gradient each. With two measures the lines stay the first choice, since
a cell has one colour. The other alternative is **one line over days
and hours**: the hour is added to its
date, the colour has nothing left to say, and the 336 readings are one
line with a wave for each day. Adding the hour is a respelling of the
date, done where the spec is written; that the two columns are one
moment is the network's decision.

#### Mean or spread

One measure in groups has two readings. 150 reaction times for each of
two groups can be two bars of means, or the two distributions. The type
network reads which from six counts: exactly one measure, a dimension of
text, 2 to about 20 groups, the rows per group, a measure of 12 values
or more, and no colour or panel in use. The rows per group are a ramp
from 8 to 16. From 16 the spread is what the network gives: the measure
takes the dimension slot, the groups become the panels, and no measure
is left, so the chart network does what it already does with numbers and
nothing measured along them: bins and a count. No head was added for the
histogram per group.

![The spread of reaction times in two groups](tests/visual/out/alts/reaction_two_groups.png)

The other reading is a placement like those below, named `spread`: where
the network gives the spread it shows "the mean of reaction_ms", and
where it gives the mean and a group has 8 rows or more it shows "the
spread of ...". The mean keeps a probability of at least 30% beside a
clear spread: it is what most readers expect first.

Where the bars are an average, which average is a decision too. A
measure with a long tail, such as 60 salaries of which four are many
times the rest, has a mean that follows the few. The type network
reports how lopsided the first measure is (`skew`), and from 1.5 on the
chart network gives `median` in place of `mean`: the bar is then the
middle row of its group, and its title says so. A bell stays a mean.
The measure is taken as a whole, not group by group, so two groups far
apart can look like one long tail.

| Table | Reading |
| --- | --- |
| 2 groups, 150 values each | histogram per group; the mean as the other reading |
| 5 phrases, 46 answers each from 0 to 100 | histogram per phrase |
| 3 groups of 10 | bars of means; the spread offered at 25% |
| 4 regions, 5 rows each | bars of means |
| 30 countries, 5,000 orders | bars of means: 30 panels of bins are no comparison |
| 2 groups × 2 sexes | bars of means: with more keys than one the spread is not read yet |

The answers from 0 to 100 needed a second repair. They are whole
numbers on an even grid, which made them a scale and so the dimension,
with nothing left to measure. A scale is the dimension because something
is measured along it: one of many values that is the only number beside
a column of names is now measured itself. Answers from 1 to 5 stay a
scale and are counted per answer.

#### Other placements

A placement is a different kind of alternative. It does not redraw the
same decision; it shows the table with another emphasis: products on the
axis and regions as the colours, in place of the reverse. Five of the
six placement heads belong to one runner-up each; the sixth is the
mean or the spread above. It is offered where the type
network reports a tie of 20% or more, and the tie is its rank. Its logit
takes the tie times 5, which at 50% is more than the largest bias of the
other alternatives: a placement that was as good as the recommendation
comes first in the list, before dots, and one that was a distant second
comes near the end. The page shows a placement with its tie, "another
placement, probability 47%", not with the score of its head.

| Table | Recommended | Offered placements |
| --- | --- | --- |
| regions × products | bars by region, products as colours | product on the axis (47%) |
| months × regions | a line per region | region on the axis (20%) |
| months × 12 countries | a line per country, in panels | country on the axis (39%): the countries differ more than the months |
| product × region × segment | bars by product | region on the axis (47%), segment on the axis (46%), region as the colour (48%) |
| year × channel × region × product | bars by year | product, channel or region on the axis; product or region as the colour |
| cities within countries within regions | bars by city, grouped by country | country on the axis (27%), region on the axis (21%), country as the colour (34%) |
| one row per car | a point per car | the model year on the axis: lines of means (20%) |
| census years × age groups × sex | lines over the years | age on the axis (47%) |
| a month and the day its period closed | a line over the months | none: the second date is the same axis |

The chart of a placement is not derived from the recommended chart.
Months as colours and regions on the axis are bars, not lines, with a
sort and a stacking of their own. So the two networks run once more on
the table with the columns placed as asked: the same weights, applied to
another reading. Nothing is added for this but the heads and their
inputs. Placements are alternatives of the recommendation only: a
placement is not offered again as dots or as a heatmap, which keeps the
list at 17 at most; the longest in the test cases has 9. In the page the
second run happens when a placement is first shown, not when the table
is read.

Columns stand as the `stack` head says: on top of each other where the
numbers show parts of a whole, such as shares that sum to 100 in every
year, and side by side otherwise.

Each alternative is the recommended spec with one thing changed, so it
shows the same columns in the same slots, panels included:

![A chart and its alternatives](tests/visual/out/alts/revenue_by_region.png)

![A line chart and its alternatives](tests/visual/out/alts/revenue_by_month_region_long.png)

## What code still does

It is worth being exact about where the line runs.

Before and inside the networks:

- **Cutting the text into cells**, at the delimiter the input network
  chose, or with a JSON parser if it chose JSON.
- **Rewriting the cells**, character by character, as the input network
  decided: which characters of a number are kept is itself a small
  table of weights over the character classes.
- **Character indices.** A character becomes the index of its row in the
  embedding tables.

After the networks have decided ([`python/pipeline.py`](python/pipeline.py)):

- **Making the table.** It turns the table and takes off the header as
  decided, and picks the columns the attention points at. Where the type
  network says that the table is a cross table written wide, code
  writes it out as a row for each pair and hands it back to the
  networks.
- **Writing the spec.** It adds data and field names to the fragment,
  respells dates as ISO for Vega in the order the network decided, sizes
  the panels, and shows a title that every panel would repeat only once.
- **Dressing a chart.** Two functions run over every spec, the
  recommendation and each alternative, so that no chart has a look of
  its own. `paint` sets the colours: the ramp of an amount, the two hues
  of a long order. `dress` adds what belongs to any chart of its kind: a
  click on a legend entry dims the other series, points in up to 6
  colours also differ in shape, a legend of more than 12 entries is set
  in two columns, the names of panels down the page are written level,
  large numbers on an axis are written short (`2.3M`), and a line over
  numbers is drawn as a smooth curve through its points. None of this
  depends on the table beyond the count of legend entries, and the
  counts are in `limits.py`.
- **Laying out a form.** For a map, code finds the box around the points
  or around the countries and sets the scale and the centre of the
  projection from it, and for a map of areas it looks up the outline
  that a name stands for. The outlines of the countries and of the US
  states, the box around each and the names they go by are a file,
  [`python/outlines.json`](python/outlines.json), made by
  [`tools/outlines.py`](tools/outlines.py) from world-atlas and us-atlas
  ([licence](python/outlines.LICENSE.txt)). For a treemap, code
  places the tiles: Vega-Lite has no such layout, so the squarified
  layout of Bruls, Huizing and van Wijk is computed here and drawn as
  rectangles. Both are geometry, as the width of a panel is. Whether
  there is a map or a treemap at all is decided by the networks.

What used to be code and is now network: finding month and quarter words,
counting distinct values and distinct keys, removing the header, turning
the table, reading the value of a number, judging how evenly a column is
spaced, looking a cell up among the places, choosing day first or month
first, ordering the measures of a scatter, ordering alternatives of
equal score, naming the columns that could be the axis or the colour
instead and how likely each is, measuring what a column explains of the
measure, telling whether values add up or are ratios, and telling how
a file is delimited and spelled, telling whether two numbers are a
start and an end, and, since the last pass, where the measure axis
starts, how many bins a histogram has, whether dates are counted by the
month, whether a line marks its points, and whether a colour of many
ordered values is two gradients. No statistic of the data is computed by code, and no number
is parsed by it. A position, which used to be read from two headers
only, is now also found by the values; and the titles of a cross table
written wide are compared with the names of its rows as values are.

Three things are done for speed and change no decision: a text that occurs
again in a table is encoded once, the attention that counts distinct
values is worked out once per different text where no two texts match in
part, a reading of the table whose orientation has a probability
under 1% is not made, and two fingerprints whose lengths differ by 1 or
more are not compared, since they cannot match. Code also asks for
the second run of the networks when a placement is shown, and words its
label ("product on the axis") from the column the type network named.

## Use

```
pip install numpy
python3 python/pipeline.py data.csv                         # report and fragment
python3 python/pipeline.py data.csv --spec > chart.vl.json  # a complete spec with the data
python3 python/pipeline.py data.csv --alts > alts.vl.json   # the chart next to its workable alternatives
```

The table may be tall or wide, with or without a header, with its columns
in any order.

The same in the browser, as you type:

```
cd web
npm install
npm run dev            # the page, on localhost
npm run build          # a static page in web/dist
```

The page has two parts and works on a phone as on a desk. **Data**, on
top, is a text field that folds away: paste text with commas, semicolons
or tabs, cells copied from a sheet, or JSON with one object per line. **Output**, below, scrolls. A bar above the chart
holds a `‹ ›` toggle that steps through the recommended chart and its
workable alternatives, each with the network's score (the arrow keys do
the same), and an **i** button that shows how the networks read the
table: the format and decimal sign of the input and what was cleaned,
orientation, header, the role of every column, the slots, and the
alternatives that were not offered. A choice of alternative is kept while
the data changes, for as long as the network still calls it workable.

Every chart takes the full width of the page, whatever it is put
together from. The networks decide what the chart is, and the page only
fits it: a single view, layered or not, follows the width of its
container, and grows taller with it up to 460 pixels where a number
runs up its side. A chart of several views (panels of a facet, the grid
of pairs, one measure against the others, a map for each measure) is
drawn once to see how much room is left over or missing, and the
difference is shared among the views that stand side by side; a square
panel stays square up to 320 pixels of height. A map keeps the scale
its height allows and shows more of its surroundings to either side. On
a narrow screen the legend moves below the chart. Panels side by side
do not shrink below 90 pixels; they scroll sideways inside the chart's
card instead, and panels that wrap stand two abreast on a phone. A script walks every sample and every alternative in a
browser and measures the drawn width against the card
([`web/test/widths.cjs`](web/test/widths.cjs)).

A hover does not need a hit, and there is one hover only: the chart is
given a handler that does nothing, since without one Vega writes the
values into the `title` of the picture and the browser shows a second,
plain tooltip of its own after a second. Vega shows a tooltip when the pointer is
exactly on a mark, the two pixels of a line or one point; here the
pointer only has to be in the plot
([`web/src/hover.ts`](web/src/hover.ts)). The mark nearest to it in the
same panel answers, and a red ring, centred on it, shows which point that is. A mark with
an extent answers where the pointer is inside it (a cell, a slice, a
tile, a country) and a bar along its whole row or column, so the empty
end of a short bar still names it; such a mark is outlined in red.
Between two panels, and up to 28 pixels outside one, the nearest panel
still answers, so a stack of thin panels has no dead bands. The curve
of a distribution says whose curve it is and where along the axis the
pointer stands, to three digits; the height of a density has no
reading and is left out. On a touch screen a tap does the same.

The table is not drawn as a chart on the page. It is a table
([`web/src/DataTable.tsx`](web/src/DataTable.tsx)): the
titles of the columns stay in view while the rows scroll, numbers stand
to the right, up to 2,000 rows are shown, and the count of rows and
columns is written below. A click on a title sorts by its column, up,
then down, then the order of the file again; numbers sort as numbers,
and cells without a value stay at the end. The right edge of a title
drags its column wider or narrower (the arrow keys do the same, a
double click gives the width back). The order and the widths are kept
in the browser's local storage under the titles of the table's
columns, so each table finds its own again on the next visit; where the
storage is closed to the page they last as long as the page. The Vega-Lite table of the pipeline, 15 rows
as text marks, remains what the visual suite renders.

There is no button: the page is a function of the data. The hook
`useRecommendation(table)` in [`web/src/useRecommendation.ts`](web/src/useRecommendation.ts)
takes a clean table and returns the recommended chart and its
alternatives as Vega-Lite specs. The text field is one source of such a
table (`cleanText`); the result of a query is another
(`cleanRecords(rows)`, an array of objects), which is how the field is
meant to be replaced. Either way the networks get text: they do the typing of the
columns themselves, so the types a database reports are not needed.

- Outside files, run as a test, showed four things at once. Files cut by
  spaces stayed one column: the delimiter head got the space. A thousand
  values in each of two groups came out as two bars of means: the type
  network got a reading for the spread, a histogram per group. Cars with
  11 numbers came out as bars, because 7 of the numbers were small enough
  to share an axis: sharing an axis only counts while few axes are needed.
  And ratings beside names were set aside as running numbers: a running
  number now needs a value of its own in every row.

## Test

```
python3 python/input_net.py        # delimiters, numbers, labels, words for no value, whole tables
python3 python/type_net.py         # cells, columns, distinct counts, numbers, spacing, smoothness, places, date order, measures, ties, what is found by value, codes and keys, sentences and stamps
python3 python/chart_net.py        # 202 judged tables, and fidelity to the rule on 179,334 more
pip install vl-convert-python
python3 tests/visual/run.py        # CSV -> networks -> Vega-Lite -> PNG
python3 python/export.py           # weights and expected answers for web/
cd web && npm test                 # TypeScript against Python, on every visual case
python3 tests/external/compare.py usage.json ours.json   # against the charts of outside galleries, see below
```

The visual suite has 107 cases in [`tests/visual/cases.tsv`](tests/visual/cases.tsv).
For each it checks the orientation, the header, the role of every column
the chart tokens, facets and sort included, and the list of workable
alternatives, and renders `tests/visual/out/<case>.png`, plus the
contact sheet above. `tests/visual/out/alts/<case>.png` shows each chart
next to its alternatives. The PNG files are committed, so a change in a
chart shows in a diff. 104 come out as expected, and 3 are targets that the networks do not
reach yet (see below). Every unit of the
chart network fires in at least one of them.

Every table that came out wrong so far lacked a fact about its measures,
not a rule for the chart: a copied column, two scales, values that do not
add up, a cross table. So what the type network says about the measures
has a judged section of its own, on small tables: which measures share an
axis, which column is a copy, whether the values are whole numbers, which
column is the sum of others, whether the totals are constant, whether the
table is square and its values reciprocal, whether labels carry an order,
and how wide the values range. Each fact is judged on tables that have it
and on tables that nearly do.

The suite accumulates. A table that came out wrong becomes a case: its
file goes into `tests/visual/cases/`, and a line in `cases.tsv` says what
the right answer is and why. `python/export.py` then carries it to the
page as well, where the sample picker lists every case under its number
and shows its trap above the data, so that the whole suite can be looked
through in the browser, chart by chart and alternative by alternative.

| Case | Trap |
| --- | --- |
| `monthly_revenue`, `revenue_by_region` | none: two plain cases |
| `dose_response_shuffled` | rows in random order; the line must follow the dose, not the file |
| `store_ids` | numbers that may be identifiers or a scale, and sales that jump from one to the next: points, with no line to suggest a trend |
| `year_totals` | years are numbers and dates; three are a comparison, not a series |
| `ratings_raw` | a 1–5 scale over 80 raw rows |
| `quarterly_signups` | "Q1 2024" is a date that Vega cannot parse unless it is respelled |
| `age_bands` | labels of digits and dashes, quoted `"1,204"`, a blank row, brackets in a header |
| `daily_readings` | 4 readings per day, D.M.YYYY dates, a dot in a header |
| `revenue_by_month_region_long` | 12 months × 4 regions, one row per pair |
| `revenue_by_month_region_wide` | the same data with one column per region; must give the same chart |
| `invoices_by_month_region` | several invoices per month and region, shuffled: colour and average |
| `revenue_by_region_product` | a snapshot with a second dimension |
| `orders_log` | the text column is an identifier with one value per row, not a series |
| `monthly_with_quarter_label` | a label on unique dates; colouring by it would cut the line into pieces |
| `revenue_by_month_12_countries` | 12 series are too many colours; each country gets its own panel down the page |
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
| `monthly_with_missing` | one `n/a` among the numbers must not turn the measure into text; the line breaks there |
| `sparse_line` | a value between two gaps is drawn as a point |
| `regions_gdp_stocks` | two kinds of growth in percent, named in a column: bars side by side, since nothing in the numbers shows that they add up; counts in brackets after the names are no order |
| `fx_cross_matrix` | currencies against the same currencies, and every rate times its inverse is 1: a heatmap with two hues that meet at 1, on a log scale; a label column that repeats the rate is no second measure |
| `energy_cost_microseconds` | months as microseconds since 1970; three costs share a panel, the kilowatt-hours get their own |
| `countries_two_scales` | income and life expectancy cannot share an axis: a panel of bars for each |
| `regions_two_measures` | the colour is taken by the regions, so each measure gets a panel |
| `countries_in_regions` | two nested levels: regions as rows, each with its own countries, largest first |
| `month_region_product` | a time series crossed with two dimensions: one colours the lines, the other stacks panels |
| `cities_in_countries_in_regions` | three nested levels: cities as bars, countries as rows, the region as colour |
| `year_channel_region_product` | four crossed levels: bars, colour, rows and columns all in use |
| `profit_with_losses` | two regions at a loss: no pie is offered |
| `countries_gdp_life` | 24 countries with two unrelated measures: a point per country, not stacked bars |
| `countries_gdp_life_population` | the same with a third measure, which becomes the size |
| `height_weight` | two columns of numbers and no curve between them: a cloud |
| `customer_ages` | 53 ages over 600 raw rows: even the mean spend jumps from one age to the next, so the rows are points and no curve is claimed |
| `price_rating_units` | three columns of numbers and nothing else: x, y and size |
| `spend_by_month_age_band` | the colour column holds age bands: one hue from light to dark, not six hues |
| `profit_by_month_unit` | profit below zero: no stacked area or columns, and a heatmap in two hues that meet at zero |
| `dose_by_compound` | a curve over a number, one per compound: a line with colour, and a stacked area on offer |
| `product_region_segment` | bars with a colour and one small crossed facet: the panels stand side by side |
| `regions_by_quarter_columns` | measure columns named Q1 to Q4: the colours get one hue from light to dark |
| `one_label_many_rows` | one label over 40 rows: a single averaged number |
| `profit_two_units_wide` | two profit columns, one below zero: no stacked columns or area |
| `semicolon_decimal_comma` | semicolons, and `1.204,50 €`: the numbers are respelled and the unit goes on the axis |
| `tab_units_nulls` | tabs, weights with `kg` and a thousands comma, `N/A`, a quoted name, and a column of `NULL`, which is dropped |
| `fx_rates_json_lines` | JSON lines with dates as milliseconds since 1970, three currencies, and six measures: a panel per measure, a line per currency in each |
| `fx_one_currency_json_lines` | the same for one currency: four scales, so four panels; rates that share a scale share a panel |
| `revenue_cents_region_product` | revenue with cents: no evidence that the products add up, so bars side by side, and stacked bars as an alternative |
| `market_shares` | shares that sum to 100 in every year: parts of a whole, so the columns alternative is stacked |
| `costs_with_total` | the third column is the sum of the other two: the two parts are stacked, and the total is left out of the stack |
| `json_lines` | JSON, one object per line; a key that is always null is dropped |
| `irregular_smooth_curve` | x is irregular and shuffled, but the measure follows it smoothly: still a line |
| `reaction_two_groups` | 150 values for each of 2 groups: a histogram per group, not two bars of means |
| `survey_phrases` | 46 answers from 0 to 100 for each of 5 phrases: the answers are whole numbers on an even grid and still the measure; a histogram per phrase |
| `r_table_spaces` | a table as R writes it: cut by spaces, names in quotes, a header one name short |
| `laptops` | 26 laptops with 9 numbers on five scales: a point per laptop in each of the 36 pairs of the numbers, and each number against the other 8 one click away; ratings and counts of ports are measures, not running numbers |
| `project_spans` | 12 projects with the year each began and ended: a bar from start to end, in the order of the starts, the programme as the colour |
| `house_prices` | 1,500 houses, price against living area: too many points to see, so the plane in bins |
| `baltic_cities` | 18 cities with latitude, longitude and population: a map cut to the cities, the population as the size of the points |
| `broadband_by_country` | 46 countries with one value each: too long a list for bars, so a map cut to the countries, each filled with a colour |
| `population_us_states` | the 50 states: the names are found among the states and not among the countries, so the map is the United States |
| `staff_list` | 14 people with role, office and team and no number: the table itself |
| `county_codes` | 34 counties with a code that rises down the table and a rate: the code is a key, so bars of the rate and no scatter of code against rate |
| `temperature_day_hour` | a temperature for each hour of 14 days: day against hour as a heatmap; a line per hour in two hues with a gradient each, and one line over days and hours, are one click away |
| `revenue_multipliers` | revenue written as `$12k`, `$3.5M` and `$1.25bn` in one column, staff as `40` and `1.2k`: the multipliers are worked out and the dollar stays the unit |
| `distances_wide` | the distances between 16 cities with a column for each city: read as a row for each pair and drawn as a matrix, without a number in each of the 256 cells |
| `shops_unnamed_coordinates` | shops with columns `y` and `x`: no title says latitude, but the numbers do, so the rows are places on a map |
| `shops_postal_codes` | postal codes that open with a zero beside sales and staff: the zero in front makes the column a code, so the chart is sales against staff |
| `members_with_ids` | 120 members with an id out of 300 that never repeats: 24 pairs should have met and none did, so the id was handed out; it stays off the chart, which is age against visits |
| `countries_official_names` | 30 countries as the World Bank spells them, with three numbers: all are places, and a map for each number is one click away |
| `bills_and_tips_by_day` | 120 bills and their tips by day: two means per day, and the rows or a box of each number as other choices |
| `monthly_profit_with_losses` | 24 months of profit with losses: a line, and the area under it is offered, filled to zero from either side |
| `salaries_by_department` | 60 salaries in 6 departments, four of them many times the rest: a long tail, so each bar is the median; every row, boxes, the mean with its spread and the curve of each department are one click away |
| `visits_by_page_and_day` | visits to 8 pages on 7 days, from 0 to 90,000: bars, shares of each bar, and a heatmap whose colour has equal steps for equal factors and still a place for zero |
| `trips_between_stations` | trips between 8 stations, none from a station to itself and from 20 to 26,000 between the others: a matrix whose colour has equal steps for equal factors, so the small stations show, and still a place for the zeros |
| `plans_with_notes` | 13 tools with plans, a note of a sentence for each row, a link, and the day each tool was checked: bars of the price per tool, with the kinds and the plans as panels. The note and the link are prose and stay off the axis, the colours and the panels; the day is one per tool and is no time axis |
| `price_and_demand_by_month` | price and units sold for 30 months: two lines, and the two set against each other and joined month by month |
| `bills_by_day_sex` | restaurant bills by day, sex and smoker, many for each: bars of the mean, and every bill as a point or each group as a box one click away |

### Targets from the Vega-Lite gallery

The cases above were written to trap the networks. The last 16 were not:
they are samples of the datasets that the
[Vega-Lite example gallery](https://vega.github.io/vega-lite/examples/)
draws, taken from [vega-datasets](https://github.com/vega/vega-datasets)
written out whole by [`tests/visual/gallery_samples.py`](tests/visual/gallery_samples.py):
every row and every column, up to 3,376 airports and nine columns of
cars. Two cases are one file seen through the columns of one gallery
chart: the types of weather per day, and the ratings of 3,000 films. The
expected answer of each is what the gallery makes of the data, as judged.
Real tables carry columns that a chart must leave alone, so the whole
table is the fair test. A rendered chart with a side over 3,000 pixels is
scaled down before it is written.

Ten pass. The other 6 have the status `xfail`: the line in `cases.tsv`
is the target, and the run reports what the networks give instead. A
target that starts to pass fails the run, so that its status gets
updated. A target may use a token that no head has yet, and leaves its
alternatives open with a `*`. The sample picker of the page lists the
targets too, marked "Not right yet".

| Case | Today | Target | What is missing |
| --- | --- | --- | --- |
| `gallery_stocks` | a line per symbol | the same | |
| `gallery_iowa_electricity` | a line per source, stacked area as alternative | the same | |
| `gallery_seattle_weather` | four lines on one axis | the readings in panels | rain, temperature and wind lie near enough to share an axis, but are different quantities; nothing in the numbers says so |
| `gallery_weather_types` | a line of the number of rows per day, which is 1 | stacked bars of the number of days per month, by type of weather | dates grouped by month (`by month`), and then the type as colour |
| `gallery_cars` | a point per car in every pair of its 6 numbers, origin as the colour; the gallery's horsepower against consumption is one of the 15 panels | the same | |
| `gallery_penguins` | a point per penguin, beak length against beak depth, coloured by species | the same | |
| `gallery_population` | people over the census years, a line per sex, a panel per age group | bars by age group, split by sex, a panel per census year | the two scales tie at 47%, so "age on the axis" is the first alternative; as the recommendation it is still open, and over 19 ages it is drawn as lines, not bars |
| `gallery_barley` | bars by variety, the two years as colours, a panel per site | the same | |
| `gallery_crimea` | lines over 1854 to 1856, the army in a panel of its own | the same | |
| `gallery_monarchs` | a bar per monarch from the start to the end of the reign | the same | |
| `gallery_obesity` | bars by state, by value | the same | |
| `gallery_airports` | a dot per airport on a map, small since there are 3,376 | the same | |
| `gallery_movie_ratings` | a histogram | the same | |
| `gallery_unemployment` | a row per industry over the date, count and rate side by side | the same | |
| `gallery_gapminder_health_income` | a bubble per country, income against health, population as the size, region as the colour | the same | |
| `gallery_wheat` | a bubble scatter | lines over the years | years before 1900; steps of five years are a time axis |

[`tests/visual/compare.py`](tests/visual/compare.py) draws a case next to
the gallery's own chart of the same dataset, ours on the left, into
`tests/visual/out/compare/`:

![Barley: ours and the gallery's](tests/visual/out/compare/gallery_barley.png)

Adding the samples turned up three faults that no trap had found, and
these are repaired: a log colour scale was chosen from the first measure
alone and then drawn over measures that hold zeros; a measure whose
values lie between 1 and 2 was left without an axis, and the chart could
not be written; and a table without a measure stopped the whole run.

### Against charts that other people drew

The Vega-Lite targets are still files picked here, with an answer judged
here. [`tests/external/`](tests/external/README.md) goes one step
further out: every data file of the Python, R and D3 Graph Galleries and
of From Data to Viz, all by Yan Holtz, is run through the networks, and
the chart is set beside what those sites draw from the same file.
Nothing is judged in advance and the files are not kept here. The test
was run on the networks as they stood, again after the repairs that the
first run led to, a third time after the first charts it showed to be
missing were added, a fourth time after the second set, a fifth time
after a pass over the networks that was not aimed at these files, and
twice more after the limits and gaps that were left were taken up.

| | First run | Second run | Third run | Fourth run | Sixth run | Seventh run | Eighth run | Now |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Files run, none failed | 124 | 124 | 124 | 124 | 124 | 124 | 124 | 124 |
| Drawn by a gallery page | 84 | 84 | 84 | 84 | 84 | 84 | 84 | 84 |
| Our recommendation is a kind of chart drawn there | 23 | 26 | 28 | 29 | 29 | 29 | 29 | 28 |
| Their kind is one of our alternatives | 8 | 7 | 13 | 13 | 13 | 17 | 18 | 19 |
| We could draw their kind and do not offer it | 16 | 15 | 26 | 26 | 26 | 22 | 26 | 27 |
| Their charts need a chart we do not have (sankey, chord; until the ninth run also the correlogram, until the eighth run also violin and ridgeline, until the third run also map and treemap, until the fourth also boxplot and parallel lines) | 32 | 36 | 17 | 16 | 16 | 16 | 11 | 10 |
| The reader left the file as one column | 5 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |

Where a comparison is possible, now on 74 files where it was 48, the
first choice matches on 28 and the first choice or an alternative on 47.
The fifth run is a check that a pass of 25 changes broke nothing
outside the cases written here: the chart and its alternatives are the
same on 99 of the 124 files, two verdicts moved, one each way, and the
totals stand. The sixth run, after the five limits of that pass were
taken up, changed four files, all matrices written wide that are
heatmaps now; no gallery draws them as one, so the totals stand again.
The seventh run, after the gaps of this test were taken up, moved four
files from the third row to the second: three tables of countries that
a gallery draws as a map and that now offer one, their names known
under the official spellings, and a single line below zero that now
offers its area. The eighth run, after seven charts were added that the
shape of a table can ask for, brought five files into reach: a violin
and a ridgeline are drawn now as the curve of a distribution. One of
the five offers that curve; the other four are read as something else
than one measure in groups, and count as differing. The ninth run,
after a scatter of four measures or more became every pair of them,
changed the chart on 13 files. One gallery draws bubbles of three
columns chosen among more; that was our chart and is our first
alternative now. And a table of correlations already worked out came
into reach and differs: a grid of scatters needs the rows behind it.
A gallery page teaches one kind of chart and picks a file for it, so
this measures overlap, not correctness. Of the first 16 differences, 7
were faults of ours on a second look; the rest were another fair reading
or the same chart under another name. The range, the density, the map
and the treemap brought 19 files into reach in the third run. Seven of
them agreed. Twelve differed, nine of those because the gallery draws
countries or states as areas, from their names. The fourth run draws
those areas where a table is one number for each country or state: five
files are now such a map and one more verdict agrees. The other
place-name files have several numbers for each place, a row for each
place and year, or counties, and stay as they were. The same run
changed the chart on 44 files without changing the verdict: a table for
names with nothing to measure, a key no longer drawn as a measure, and
parallel lines, a heatmap, an area or a box per group among the
alternatives.

From Data to Viz is a decision tree, and the comparison with it is of
the decisions themselves. Its questions have counterparts here, read
from the numbers and not asked of the reader: "is it ordered" is the
date or scale role with smoothness, "one value per group or several" is
the rows per mark, "subgroups or nested" is the relation head. On 24
leaves with an example file the answer is the same on 19 and theirs is
our alternative on 3; the two square matrices of its adjacency branch
are heatmaps since cross tables written wide are read. On the first run the largest difference was that
the tree shows the spread of several values per group where the
networks drew a mean; the spread reading closes it for one measure in
groups. The tree also switches to a density when points are many, and
has a branch for maps; both are now forms here, and the three leaves of
the map branch agree. Where the tree asks for a boxplot of the bills
by day, sex, smoker and size, every row as a point is offered and the
box is not, since four keys leave fewer than 5 rows for a box.
The tree compares the variables of a wide numeric table, where the
networks compared the rows two measures at a time; every pair of the
measures is that comparison, and the leaf agrees since the ninth run.
One more difference remains: it
names a set of charts without a
first choice and without saying which column goes where, which is what
the slots and the placements decide here.

Five of the faults that the first run turned up are repaired, in the
networks: files cut by spaces, the mean where a spread is meant, bars
for named rows with many numbers, ratings taken for running numbers,
and a square matrix taken for a table of measures. A date with its hour
in a second column is seen: one measure is drawn as a grid of day
against hour, and one line over both is offered. Codes with a zero in front and ids in no order are set
aside since the seventh run, and a map for each number of a place is
offered. What is left is under the limits: ids that repeat or that
another number follows, outlines below countries and states, and a
short run of whole numbers as an order.

## The TypeScript version

`web/` holds the networks a second time, for the browser:

| File | What it is |
| --- | --- |
| `src/net/weights.json` | every layer, table and constant of the three networks, written by `python/export.py` |
| `src/net/inputNet.ts`, `src/net/typeNet.ts`, `src/net/chartNet.ts` | the forward passes: the same operations in the same order as the Python files, with no weight of their own |
| `src/pipeline.ts` | the plumbing: tokens to a Vega-Lite spec, the specs of the alternatives, the layouts of the map and the treemap |
| `src/net/outlines.json` | the outlines of the countries and the US states, copied from `python/outlines.json` by `python/export.py` |
| `src/charts.ts` | a text in, a clean table out; a clean table in, the recommended chart and its alternatives out |
| `src/worker.ts` | the same beside the page: a worker that reads the text and answers with the charts |
| `src/useRecommendation.ts` | the React hook: the text of the data field in, the table and its charts out, through the worker |
| `src/App.tsx`, `src/Chart.tsx` | the page, and the fitting of a spec to its width |
| `src/hover.ts`, `src/DataTable.tsx` | the hover that the nearest mark answers, and the table with columns to sort and to size |
| `src/Network.tsx` | the network view behind the **n** button |
| `src/samples.json` | every visual case with its trap, for the sample picker of the page, written by `python/export.py` |
| `test/parity.json`, `test/input.json` | what Python decides and draws for each of the 97 visual cases, and what it makes of the 22 messy tables the input network is judged on, written by `python/export.py` |
| `test/parity.test.ts` | runs the TypeScript networks on the same tables and compares |

The parity test compares the clean table, the orientation, the header, every role and
slot, the 40 inputs and 128 probabilities of the chart network, the tokens,
the complete spec, and the list, scores and specs of the alternatives;
for the messy tables, the clean table and every decision of the input
network. All 128 agree: on a target the two languages must give the same wrong
answer. Numbers may differ in the last digits, since the two languages
add in a different order; nothing else may differ.

What the design sessions decide stays in Python: the rules, the layers,
the judged cases. After a change there, `python3 python/export.py` and
`npm test` carry it over and check it. The forward passes in TypeScript
change only when an operation changes, not when a weight does.

The networks take a few milliseconds for a table of tens of rows, about
70 ms for 300 rows and seconds for 3,000, because the equality
attention compares every row with every other. So they do not run on
the page's own thread. A worker reads the text: the page sends it a
quarter of a second after the last keystroke and goes on drawing,
scrolling and taking keystrokes, with "reading…" beside the data field
and the last chart still on show. The worker answers in two steps:
first what the networks decided and the recommended chart, then the
spec of each alternative, one at a time, so that the first chart does
not wait for the others; an alternative that is opened before its spec
has come says "Drawing…". A text that arrives while the worker is busy
is read next, the alternatives not yet written for the older one are
dropped, and the page shows no answer to any text but the last. Where a worker cannot start, or does not say within
four seconds that it is there, the networks run on the page's own
thread as before; the **i** button says which of the two it was.

The network view is a tool for looking inside, not part of the
recommendation. While the networks run, the layer code notes for every
unit in how many of the layer's runs it was above zero and the highest
value it reached: a layer of the chart network runs once, a layer of the
cell encoder once for each different cell. The view lists the three
networks layer by layer with a square for each unit, 647 in all, filled
where the unit was active and darker the more often or the more
strongly; for the chart network it also lists the 40 inputs with their
values and the token of each head with its probability. Pointing at a
square, or pressing it on a phone, gives the label of the unit: its
name, what it is for, the inputs it reads with their weights, and what
it did for this table. The purposes are not written a second time:
`python/export.py` takes them from the comment beside the line that
builds the unit or the layer in the Python source, so a unit without a
comment there has a name and its weights only (195 of the 362
named units have a comment of their own).

## Limits of this pass

Input:

- **One decimal sign per table.** A file that mixes `1,204.50` and
  `1.204,50` is read by the majority, and the minority stays text.
- **Decimal commas between commas cannot be told apart** unless the
  numbers are quoted: `1,5,2,3` is four cells.
- **`1.204` alone is ambiguous.** It is read as thousands in a semicolon
  file and as a decimal elsewhere.
- **`NA` is "no value", also where it means Namibia.**
- **A minus has four spellings and no more.** In front, after a currency
  sign, behind the digits, or as brackets around the number. `40 CR` and
  `40 DR` of a ledger, and a minus written as a word, are not read.
- **A unit needs two cells that agree,** besides the first of the line. A
  single `12 kg` under a name stays text.
- **A multiplier is worked out only where its line mixes it.** `12k`
  down a whole column stays 12 with the unit `k`, which reads the same
  on an axis; but a column of `m` only beside a plain column is taken
  for a unit such as metres, also where millions were meant. The words
  are English, and `mio`; `lakh`, `crore` and `Mrd` are not
  among them, and a multiplier in the header (`revenue, $m`) is not
  applied.
- **A space can cut one column in two.** Where no other delimiter fits
  and every line has the same number of spaces, the space is taken: a
  single column of first and last names becomes two columns. Columns
  aligned with runs of spaces are not read.
- **A line break inside a quoted cell** is counted as two lines by the
  format head, and JSON keys that look like whole numbers come out in
  numeric order in the browser.

Type detection:

- **A position without a header that says so needs fine numbers side by
  side.** Coordinates rounded to fewer than four decimals, in columns
  that do not stand next to each other, beside a third column of fine
  decimals, or beside a date, are found only by the headers `lat`,
  `latitude`, `lon`, `long`, `lng`, `longitude`. Where both columns
  could be the latitude and both orders lie on land, the first is taken
  for it. Positions at sea (ships, buoys) are not found by value, and
  two columns of fine measurements that happen to lie on land, with no
  third beside them, are taken for places.
- **A map of areas knows countries and US states**, by the names of the
  lexicon: English names, the official spellings and territories listed
  there, two-letter and three-letter country codes and
  state abbreviations, the codes in capitals only; no counties, regions
  or cities. The
  outlines are coarse, and 17 small states of the lexicon, among them
  Malta and Singapore, have no outline at that scale: they are left out,
  and the map says how many places it shows.
- **A table of text only is taken to have a header.** Nothing in the cells
  can show otherwise.
- **A turned table keeps its corner name.** In `pivot_regions_by_month`
  the date axis is titled "region".
- **Dates are checked against the calendar only roughly.** A month above
  12 or a day above 31 behind a year makes the cell text; `2024-02-30`
  still passes as a date and its row is then dropped when the spec is
  written.
- **A place is matched as a whole cell.** Two spaces inside `New  York`
  make it a different text.
- **Ten or thirteen digits that open with a 1 are a timestamp.** A column
  of such identifiers, or of amounts between one and two billion, is
  taken for dates. Timestamps are shown in UTC.
- **Years are 1900 to 2099 by the cell, and 1500 to 1899 by the column.**
  A measure whose values all lie between 1900 and 2099 is taken for a
  column of years. Earlier years are read only where the column is
  nearly all such numbers on an even grid: years of birth in no order,
  with gaps of any length, stay numbers, and so does anything before
  1500.
- **An evenly spaced measure of 5 or more values looks like a scale.** It
  only matters when the table has no date, place or text column.

- **A lone scale of many values is measured only beside names.** With no
  text column, or with a date, it stays the dimension.
- **A date and an hour in two columns are one moment only as an
  alternative.** The recommendation is the grid of day against hour for
  one measure, and a line for each hour in two hues for more; one line
  over the days and hours is one click away. The hour
  must be whole numbers from 0 to 24 with 13 different values or more:
  half hours, `14:00` in a column of its own, opening hours from 9 to
  17, and minutes in a third column are not put together.
- **A cross table written wide is seen by its titles.** At least 85% of
  the titles of the measure columns must be names of the rows, spelled
  the same, and for the matrix the two sides may differ in one name out
  of twenty: `Washington` across and `Washington D.C.` down among 28
  cities pass, one odd name among 10 does not. A matrix without a header and without a column of names,
  only numbers, is still a table of measures.

- **Equal means equal text, whatever its case and spacing.** `North` and
  `north` are one value; `1` and `1.0` are two, and so are `N. America`
  and `North America`.
- **Distinct counting is quadratic in rows.** Columns are cut at 4,000
  rows for the count. In the browser a table of thousands of rows takes
  seconds to read; the page stays usable meanwhile, since the networks
  run in a worker, but the chart comes late.

Charts:

- The median is chosen from the measure as a whole. Two groups far
  apart with a bell each can look like one long tail, and a long tail
  inside one group among many balanced ones can be missed.
- The symlog scale is for a measure shown as colour. Bars and lines of
  a measure that spans many powers of ten keep a plain axis.
- The mean and spread shows one standard deviation of the rows, not the
  uncertainty of the mean.
- A date axis with steps missing is drawn as it is, with a line across
  the gap. Breaking the line there needs the dates as numbers in the
  type network, which reads the spacing of number columns only.
- Evidence that values add up is one-sided. Whole numbers count as
  evidence, so percentages rounded to whole numbers and ratings from 1 to
  5 are stacked. Amounts with decimals that do add up, such as revenue
  with cents, stand side by side until the reader picks the stacked bars.
- A total is found among the first 8 measure columns, as the sum of two
  others or of all others, on at least 3 rows. A subtotal of three columns
  out of five is not found. A total that is a row of its own (`Total`
  among the regions) is not found either, and is drawn as one more bar.
- Shares are found by a constant total. Shares that are rounded so that
  they sum to 99.4 in one year and 100.2 in the next are not.
- Ratios are found in cross tables only. A column of plain ratios far from
  1 gets the log scale of one hue.
- Measure columns are coloured on one axis if their ranges lie near each
  other, whatever their units. Revenue and a count of the same size share
  an axis; revenue in thousands and its margin in tens get a panel each.
- Measures in panels need a free channel. With a facet in the rows and
  either a second facet or more than four measures, only the largest
  group is drawn, and the page lists the others as not shown.
- A missing value is left out, not drawn as zero. A line breaks at the
  gap. Bars leave an empty place, and nothing else marks it.
- A chart shows at most four dimensions: bars or line, colour, rows and
  columns. A fifth is averaged over, and so is one with more than 60
  values that is not the dimension.
- A parent is found by counting. In a small table a column may look like a
  parent by chance.
- Among several parents, the preference for the nearest level is weak.
  With levels of similar size, column order can outweigh it.
- Panels in rows share the measure axis. A small panel next to a large one
  shows little.
- 60 panels is a guess at "ten screens"; no chart that large has been
  looked at.
- A table with no measure column is counted. Dates are counted per date
  as they stand: there is no grouping by month or year yet, so a log with
  one row per day gives a line at 1.
- A histogram uses Vega-Lite's default bins, about ten. The bin width is
  not chosen from the data.
- A code is recognised by a complete crossing with the dimension, or by
  being constant within each of its values. A count of whole numbers that
  happens to take every one of a few values under every dimension value
  would be set aside as a code.
- A year before 1900 that stands alone (`1565`) is a number. A column of
  such years is drawn as a scale, and a jumpy measure along it as points.
- An identifier is only recognised next to a column that names the rows.
  A running number with nothing but measures beside it is still read as a
  scale.
- Names of the rows win over a date whenever the table has several
  numbers. A log of events with a unique title, a date and two measures
  is then read as a table of events, not as a series over time.
- A reference such as `ORD-1007` counts as a name. With several numbers
  beside it, an order log becomes a scatter of orders.
- A single repeated value among more than 200 rows is not noticed, and the
  measure is then not aggregated.
- Where rows share a mark, the aggregate is the mean, or the median for
  a long tail; whether a sum is
  meant cannot be seen from the shape.
- The spread is read for one measure in one set of groups. With a second
  key (group and sex), with two measures, or with more than about 20
  groups, the mean is drawn and the histograms are not offered; the rows
  as points, the mean with its spread and the boxes are, and the curve
  of each group where no panels are in use. The panels share Vega-Lite's
  default bins. The curves stand in rows on one axis; there is no
  mirrored violin.
- The density starts at about 1,000 rows, whatever the points look like.
  It is not read from the points whether they hide each other: 1,000
  points spread thin would be clearer as points, which are one click
  away. A colour of the points is lost in the bins. Lines of many series
  and bars of many names are not thinned or summed up: only the scatter
  has a form for size.
- A range needs exactly two measures, in the order start, end. With a
  third number that is no row number, or with the columns the other way
  round, the bars stand side by side.
- A key is seen where it rises down the table, where it is crowded
  (20 meetings due and none) or where it is written with a zero in
  front. A code that repeats and has none of these, such as the id of
  the artist beside each of 69,000 works, is still taken for a measure,
  and so is an id in a table too small or a range too wide for 20
  meetings, or one that another number follows: where works are filed
  artist by artist, the artist's id runs along the id of the work. Such a table can still get a scatter of two columns that
  mean nothing together.
- A code with a zero in front is set aside, but nothing is drawn from
  it: counties and communes have no outlines here, so rates by county
  code are bars and not a map.
- A table sorted from small to large by a whole number that no other
  number follows loses that number as a key.
- The map of areas takes over at 26 places whatever the places are: 27
  countries of one continent may read better as bars.
- Parallel lines put every measure on its own scale, so heights cannot
  be compared between measures, and with hundreds of names the lines
  cover each other.
- A map is one projection, Mercator, with outlines at a scale of 1 to
  110 million: right for a continent, coarse for a town, and stretched
  near the poles. A table that crosses the date line is drawn the long
  way round.
- A treemap has two levels at most, and labels only the tiles that are
  large enough for their name.
- A row per named thing with many numbers is a point in every pair of
  them. Nothing ranks the pairs: 30 measures are 435 panels of equal
  weight, and the reader finds the one that matters. There is no
  heatmap of names by measures.
- There is no chart for a flow (sankey, chord) or a network.

Placements:

- Three runners-up are followed for the axis and two for the colour. A
  fourth column that could be the axis is never shown.
- What a column explains is measured on the first measure only, and one
  column at a time. Two columns that matter only together look weak.
- A coarser level of the dimension still ties with it where neither
  explains much: the year beside the date of 14 industries is offered at
  49%, first in the list, though the industries are what differ.
- A measure is no candidate for the axis, so a scatter over a number
  does not offer its axes the other way round.
- "The same axis under other labels" is read from soft counts of distinct
  values. Among near-identical names the counts can be off by a few, and
  a copy may then slip through as a candidate.
- A tie is a comparison with the winner, not a share: the ties of a table
  do not sum to 1.
- The largest test table (3,376 rows) takes about 6 seconds to read and
  another 4 when a placement is first shown.

Scatter:

- Smoothness is judged on the first measure only.
- A noisy trend and a cloud differ by degree. A correlation above about
  0.95 over many points reads as a curve.
- Three columns of numbers always give x, y and size. Two measures in the
  same unit against a third (`temperature, ice cream, coffee`) would read
  better as two colours.
- Names with 2 or 3 measures always give a scatter from 12 rows on, also
  where the measures share a unit and stacked bars would do.
- Which measures become the axes follows the order of the columns and the
  axes they share, not what is interesting. The gallery sets horsepower
  against consumption; here it is displacement.
- The grid of pairs has no panels within panels: a second grouping
  column is left out of it, and so is a date that is an attribute,
  such as the model year of a car. A scatter over a number still
  shows its first measures only; its other measures are in the pairs,
  one click away.
- A scatter over a number keeps its panels: penguins are drawn per island
  and sex. Its y axis starts at zero.
- Where even the means jump, a table of many raw rows becomes points:
  600 customers by age. A weak trend is harder to see there than in a
  line of means.
- The neighbour attention is quadratic in rows; it is cut at 4,000 rows.

Colour:

- A name with a digit in it counts as ordered. `Store 1`, `Store 2` get a
  ramp, and so would product names with a model number.
- `tableau10` is not safe for red-green colour blindness.
- Many lines still get many hues. There is no emphasis of one series
  against grey.
- A value keeps its colour within one table, not across tables.

Alternatives:

- Scores are 100% or 0% almost everywhere. They only grade near a limit:
  the number of slices, points or rows.
- A pie, a stacked area and stacked bars are offered without evidence
  that the values add up. A pie of temperatures by city would be offered.
- There is no line as an alternative to bars over a few dates or a short
  scale, and none to a cloud. Stacked bars have no alternative that puts them
  side by side.
- A heatmap by colour is limited to the 10 values that colour allows;
  beyond that it is drawn from the panels, for one measure.
- Dots show the mean where the chart shows the mean; every raw row is
  the alternative next to them.
- The table shows the first 15 rows.

Method:

- All judged cases and visual cases were written by the same LLM that set
  the weights. They check the wiring; they are not independent evidence
  that the recommendations are right.
