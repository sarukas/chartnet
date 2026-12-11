# chartnet

A neural network that recommends a chart type from the shape of the data.
Nothing in it was trained: the architecture, layers and every weight were
chosen by hand, by an LLM acting as designer, judge and tweaker.

This first pass picks between a **bar chart** and a **line chart**.

```
$ chartnet tests/data/monthly_revenue.csv
line (100%)
x = month: temporal, 12 distinct values in 12 rows

$ chartnet --shape numeric 12 24 --explain    # 12 x values, 2 series
line (81%)
...
```

## The method

1. **Write the decision as a rule.** Line if the x column is temporal with
   at least 4 distinct values, or numeric with at least 12 distinct values
   and no more than about 5 y values per x. Otherwise bar.
2. **Compile the rule into a network.** Thresholds become ramp units,
   conjunctions become soft AND gates, alternatives are summed into logits.
   The crisp rule turns into a graded one: cases near a threshold get a
   confidence between 50% and 100% instead of a hard flip.
3. **Judge.** `python/prototype.py` runs the network against cases labelled
   by judgement (not by the rule) and against the rule on a grid, and prints
   every disagreement.
4. **Tweak the weights by hand** and repeat from 3.
5. **Port to Rust**, with a parity test against the prototype.

The first judging round changed two things. Ramps centred exactly on a
threshold tied at 50%, so the centres moved to sit between the last "bar"
value and the first "line" value. And the case "price at 12 size steps for
2 brands" came out as bar because the uniqueness threshold was 0.5; it was
lowered to 0.15, which keeps multi-series lines and still rejects raw
observations such as the ages of 10,000 customers.

## The network

5 inputs → 8 ReLU → 2 ReLU → 2 logits → softmax. 78 parameters, all in
[`src/net.rs`](src/net.rs).

| Input | Meaning |
| --- | --- |
| `temporal` | 1 if the x column holds dates or times |
| `numeric` | 1 if the x column holds numbers |
| `categorical` | 1 otherwise |
| `spread` | log2(distinct x values) / 10, at most 1 |
| `uniqueness` | distinct x values / rows |

- **Layer 1** makes threshold detectors. Two units `relu(k(v − t) + ½)` and
  `relu(k(v − t) − ½)` subtract to a ramp from 0 to 1 around `t`, of width
  `1/k`. There are three ramps (spread for temporal, spread for numeric,
  uniqueness) and two pass-through type flags that `categorical` inhibits.
- **Layer 2** has two AND gates of the form `relu(sum of n terms − (n − 1))`:
  *temporal and enough points*, and *numeric and enough points and unique
  enough*.
- **Layer 3** adds the gates into the `line` logit and subtracts them from
  the `bar` logit, with a gain of 6, so that a fully open gate gives 99.8%.

Reading the CSV and describing the x column (`src/features.rs`) is ordinary
code. Every threshold and decision is in the weights.

## Use

```
cargo build --release
./target/release/chartnet data.csv             # x axis = first column
./target/release/chartnet data.csv --x month   # or name it, or give its position
cat data.csv | ./target/release/chartnet -
./target/release/chartnet --shape temporal 36 36 --explain
```

The crate has no dependencies.

## Develop

```
python3 python/prototype.py                    # judge the weights (needs numpy)
python3 python/prototype.py --dump > tests/data/parity.tsv
cargo test
```

Change weights in `python/prototype.py` first, judge, then copy them to
`src/net.rs` and regenerate the parity fixture.

## Limits of this pass

- Only the x column is examined; y is assumed to be numeric.
- Dates are recognised by common spellings, not by a full parser.
- The judged suite has 21 cases, written by the same LLM that set the
  weights. It is a check on the wiring, not independent evidence that the
  recommendations are right.
