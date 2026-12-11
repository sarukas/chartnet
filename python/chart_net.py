"""Hand-wired chart network and its judging harness.

No training loop. Every weight below was chosen by hand so that the
network computes a soft version of a small decision procedure. Its
output is five groups of logits ("heads"), each a softmax over the
allowed values of one part of a Vega-Lite spec:

    mark                bar | line | text
    dimension.channel   y | x
    dimension.type      nominal | ordinal | temporal | quantitative
    measure.aggregate   none | mean
    color               none | series | measures

The dimension is the column that the measure is shown against. A time
series is a line with the dimension on x. A snapshot (one result split
by a dimension) is horizontal bars: the dimension on y, the measure on x.
A single value, with nothing to split it by, is shown as text.

Colour splits the chart by a second dimension. In a long table that is
a series column (month, region, revenue); in a wide table it is the
measure columns themselves (month, north, south, east).

The harness measures the network against (a) the crisp reference rule it
was compiled from and (b) a suite of cases labelled by judgement, so
the weights can be tweaked by inspection.
"""
import itertools
import sys

import numpy as np

from layers import Layer, merge, r, read_out

# ---- inputs -------------------------------------------------------------
# In the pipeline none of these is computed by code: type_net.py detects
# the role of each column, counts distinct values with an attention layer,
# and attends to the columns that fill the dimension, series and measure
# slots. All counts are raw counts.
INPUTS = [
    "temporal",         # the dimension is a date
    "numeric",          # the dimension is a number
    "categorical",      # the dimension is text or a place
    "distinct",         # distinct values of the dimension
    "repeats",          # rows of the dimension minus its distinct values
    "rows",             # rows
    "series",           # a series column was found
    "series_distinct",  # distinct values of the series column
    "pair_repeats",     # rows minus distinct (dimension, series) pairs
    "measures",         # number of measure columns
]
TOLERANCE = 0.005   # 1 repeat per 200 rows is not yet "values repeat"

# Layer 1 (10 -> 22, ReLU): ramps and flags. A ramp is a pair of units,
# relu(z + .5) and relu(z - .5), whose difference clamps z + .5 to [0, 1].
L1 = Layer(INPUTS)
L1.at_least("enough_dates", {"distinct": 1}, 4)             # dates read as a series from 4 points
L1.ramp("enough_numbers", {"distinct": 1}, 11.5, 0.5)       # numbers need 12 to read as a curve; 11 is a near miss
L1.at_least("several", {"distinct": 1}, 2)
L1.at_least("repeats", {"repeats": 1, "rows": -TOLERANCE}, 1)       # values of the dimension repeat
L1.at_least("pair_repeats", {"pair_repeats": 1, "rows": -TOLERANCE}, 1)
L1.at_least("several_series", {"series_distinct": 1}, 2)    # colour needs at least 2 groups
L1.at_least("many_series", {"series_distinct": 1}, 11)      # ... and at most 10
L1.at_least("several_measures", {"measures": 1}, 2)
L1.at_least("many_measures", {"measures": 1}, 11)
L1.unit("temporal", {"temporal": 1, "categorical": -1})     # categorical inhibits
L1.unit("numeric", {"numeric": 1, "categorical": -1})
L1.unit("categorical", {"categorical": 1})
L1.unit("has_series", {"series": 1})
L1.freeze()

# Layer 2 (22 -> 10, ReLU): soft AND gates, relu(sum of n terms - (n-1)),
# and the facts the output heads need carried forward. A negated term
# (1 - r) costs nothing in the bias: it cancels one of the -1.
L2 = Layer(L1.names)
L2.unit("time", merge(r("enough_dates"), {"temporal": 1}), -1)      # line over time
L2.unit("curve", merge(r("enough_numbers"), {"numeric": 1}), -1)
L2.unit("temporal", {"temporal": 1})
L2.unit("numeric", {"numeric": 1})
L2.unit("categorical", {"categorical": 1})
L2.unit("single", r("repeats", -1), 1)                              # one row per dimension value
SERIES = merge({"has_series": 1}, r("several_series"), r("many_series", -1), r("repeats"))
L2.unit("series", SERIES, -2)                                       # a usable series on a repeating dimension
L2.unit("exact", merge(SERIES, r("pair_repeats", -1)), -2)          # ... with one row per pair
L2.unit("wide", merge(r("several_measures"), r("many_measures", -1)))
L2.unit("lone", r("several", -1), 1)                                # nothing to split the value by
L2.freeze()

# Layer 3 (10 -> 14, linear): logits of the five heads.
G = 6.0   # a fully-on gate gives a logit margin of 6: about 99.8% for two tokens
HEADS = [
    ("mark", ["bar", "line", "text"]),
    ("dimension.channel", ["y", "x"]),
    ("dimension.type", ["nominal", "ordinal", "temporal", "quantitative"]),
    ("measure.aggregate", ["none", "mean"]),
    ("color", ["none", "series", "measures"]),
]
LINE = {"time": G, "curve": G}
NO_LINE = {"time": -G, "curve": -G}
W3 = read_out(L2, [
    NO_LINE,                                    # mark = bar
    LINE,                                       # mark = line
    {"lone": 2 * G},                            # mark = text
    NO_LINE,                                    # dimension.channel = y    horizontal bars
    LINE,                                       # dimension.channel = x    a line runs along x
    {"categorical": G},                         # dimension.type = nominal
    merge(NO_LINE, {"temporal": G, "numeric": G}),   # dimension.type = ordinal: dates or numbers, but no line
    {"time": G},                                # dimension.type = temporal
    {"curve": G},                               # dimension.type = quantitative
    {"single": G, "exact": G},                  # measure.aggregate = none   one row per mark
    {"single": -G, "exact": -G},                # measure.aggregate = mean
    {},                                         # color = none      (bias only)
    {"series": 2 * G, "lone": -2 * G},          # color = series    beats measures when both hold
    {"wide": G, "lone": -2 * G},                # color = measures  text has no colour
])
B3 = np.array([G / 2, -G / 2, -G / 2, G / 2, -G / 2, 0, 0, 0, 0, -G / 2, G / 2, G / 2, -G / 2, 0])


def forward(x):
    """Returns the 14 probabilities: a softmax within each head."""
    z = W3 @ L2(L1(x)) + B3
    out, i = [], 0
    for _, tokens in HEADS:
        s = z[i:i + len(tokens)]
        e = np.exp(s - s.max())
        out.extend(e / e.sum())
        i += len(tokens)
    return np.array(out)


def decode(p):
    """Picks the most probable token of each head: (mark, channel, type, aggregate, color)."""
    out, i = [], 0
    for _, tokens in HEADS:
        out.append(tokens[int(np.argmax(p[i:i + len(tokens)]))])
        i += len(tokens)
    return tuple(out)


def features(kind, distinct, rows, series=0, pairs=0, measures=1):
    """Inputs for a table described by counts, for the judging harness.
    series: distinct values of the series column, 0 if there is none.
    pairs: distinct (dimension, series) pairs. measures: measure columns."""
    return np.array([
        kind == "temporal", kind == "numeric", kind == "categorical",
        distinct, rows - distinct, rows,
        series > 0, series, rows - pairs, measures,
    ], dtype=float)


def reference(kind, distinct, rows, series=0, pairs=0, measures=1):
    """The crisp rule the network was compiled from."""
    line = (kind == "temporal" and distinct >= 4) or (kind == "numeric" and distinct >= 12)
    if kind == "categorical":
        dtype = "nominal"
    elif not line:
        dtype = "ordinal"
    else:
        dtype = "temporal" if kind == "temporal" else "quantitative"
    single = (rows - distinct) - TOLERANCE * rows <= 0.5
    lone = distinct < 2
    by_series = 2 <= series <= 10 and not single
    if lone:
        color = "none"
    elif by_series:
        color = "series"
    else:
        color = "measures" if 2 <= measures <= 10 else "none"
    exact = by_series and (rows - pairs) - TOLERANCE * rows <= 0.5
    return ("text" if lone else "line" if line else "bar", "x" if line else "y", dtype,
            "none" if single or exact else "mean", color)


# Cases labelled by judgement, not by the rule:
# (description, kind, distinct, rows, mark, dimension.type, measure.aggregate[, color, extra inputs])
# The channel is not labelled separately: bars are horizontal, lines run along x.
B, L, T = "bar", "line", "text"
JUDGED = [
    ("revenue by region",                 "categorical",   5,    5, B, "nominal", "none"),
    ("headcount by department",           "categorical",  12,   12, B, "nominal", "none"),
    ("sales by product, 200 SKUs",        "categorical", 200,  200, B, "nominal", "none"),
    ("orders by country, raw rows",       "categorical",  30, 5000, B, "nominal", "mean"),
    ("daily active users, 1 year",        "temporal",    365,  365, L, "temporal", "none"),
    ("monthly revenue, 3 years",          "temporal",     36,   36, L, "temporal", "none"),
    ("quarterly revenue, 2 years",        "temporal",      8,    8, L, "temporal", "none"),
    ("monthly revenue, regions unseen",   "temporal",     24,   96, L, "temporal", "mean"),
    ("this year vs last year",            "temporal",      2,    2, B, "ordinal", "none"),
    ("three annual totals",               "temporal",      3,    3, B, "ordinal", "none"),
    ("three years, raw invoices",         "temporal",      3,  900, B, "ordinal", "mean"),
    ("hourly sensor readings",            "temporal",   2000, 2000, L, "temporal", "none"),
    ("timestamped events, many per day",  "temporal",     90, 9000, L, "temporal", "mean"),
    ("dose-response curve, 40 doses",     "numeric",      40,   40, L, "quantitative", "none"),
    ("f(x) sampled at 500 points",        "numeric",     500,  500, L, "quantitative", "none"),
    ("survey rating 1-5 counts",          "numeric",       5,    5, B, "ordinal", "none"),
    ("rating 1-5, raw responses",         "numeric",       5,  800, B, "ordinal", "mean"),
    ("household size 1-8",                "numeric",       8,    8, B, "ordinal", "none"),
    ("spend by age (18-90), 10k customers", "numeric",    73, 10000, L, "quantitative", "mean"),
    ("price by 15 size steps",            "numeric",      15,   15, L, "quantitative", "none"),
    ("40 doses, one measured twice",      "numeric",      40,   41, L, "quantitative", "mean"),
    ("one row: a label and a value",      "categorical",   1,    1, T, "nominal", "none"),
    ("one row: a year and a value",       "temporal",      1,    1, T, "ordinal", "none"),
    ("one category, 300 raw rows",        "categorical",   1,  300, T, "nominal", "mean"),
    ("two categories",                    "categorical",   2,    2, B, "nominal", "none"),
    ("one category, 4 measure columns",   "categorical",   1,    1, T, "nominal", "none", "none", dict(measures=4)),
    # second dimension
    ("monthly revenue x 4 regions",       "temporal",  24,   96, L, "temporal", "none", "series", dict(series=4, pairs=96)),
    ("monthly x 4 regions, raw invoices", "temporal",  24, 5000, L, "temporal", "mean", "series", dict(series=4, pairs=96)),
    ("monthly x 2 brands",                "temporal",  24,   48, L, "temporal", "none", "series", dict(series=2, pairs=48)),
    ("monthly x 10 countries",            "temporal",  12,  120, L, "temporal", "none", "series", dict(series=10, pairs=120)),
    ("monthly x 11 countries",            "temporal",  12,  132, L, "temporal", "mean", "none", dict(series=11, pairs=132)),
    ("monthly x 200 products",            "temporal",  24, 4800, L, "temporal", "mean", "none", dict(series=200, pairs=4800)),
    ("daily orders with an order ref",    "temporal",  30,  120, L, "temporal", "mean", "none", dict(series=120, pairs=120)),
    ("monthly, constant currency column", "temporal",  24,   96, L, "temporal", "mean", "none", dict(series=1, pairs=24)),
    ("12 months with a quarter label",    "temporal",  12,   12, L, "temporal", "none", "none", dict(series=4, pairs=12)),
    ("monthly, wide: 4 region columns",   "temporal",  24,   24, L, "temporal", "none", "measures", dict(measures=4)),
    ("monthly, wide: 2 columns",          "temporal",  24,   24, L, "temporal", "none", "measures", dict(measures=2)),
    ("monthly, wide: 30 sensor columns",  "temporal",  24,   24, L, "temporal", "none", "none", dict(measures=30)),
    ("long with 2 measure columns",       "temporal",  12,   48, L, "temporal", "none", "series", dict(series=4, pairs=48, measures=2)),
    ("dose x 3 compounds",                "numeric",   20,   60, L, "quantitative", "none", "series", dict(series=3, pairs=60)),
    ("revenue by region x 3 products",    "categorical", 5,  15, B, "nominal", "none", "series", dict(series=3, pairs=15)),
    ("region, wide: 4 quarter columns",   "categorical", 5,   5, B, "nominal", "none", "measures", dict(measures=4)),
]


def judged():
    for desc, kind, d, n, mark, dtype, agg, *rest in JUDGED:
        color, extra = rest if rest else ("none", {})
        yield desc, (kind, d, n), extra, (mark, "x" if mark == L else "y", dtype, agg, color)


def main():
    print("== judged cases ==")
    wrong = 0
    for desc, base, extra, label in judged():
        p = forward(features(*base, **extra))
        got = decode(p)
        ok = got == label
        wrong += not ok
        conf = " ".join(f"{max(p[i:j]):.2f}" for i, j in [(0, 3), (3, 5), (5, 9), (9, 11), (11, 14)])
        print(f"{desc:36s} {'/'.join(got):36s} {conf}"
              + ("" if ok else f"  <-- MISMATCH, judged {'/'.join(label)}"))
    print(f"judged: {len(JUDGED) - wrong}/{len(JUDGED)} agree\n")

    print("== fidelity to reference rule (grid) ==")
    total = bad = 0
    others = [dict()] + [dict(measures=m) for m in (2, 5, 10, 11, 40)]
    for kind in ["temporal", "numeric", "categorical"]:
        for d, mult in itertools.product([1, 2, 3, 4, 5, 8, 11, 12, 13, 30, 100, 399],
                                         [1, 1.004, 1.02, 1.5, 2, 3, 5, 8, 20, 100]):
            n = int(d * mult)
            # series candidates: constant, a grid with the dimension, and raw rows over a grid
            for sd in (1, 2, 3, 10, 11, 50):
                for pairs in {min(n, d * sd), min(n, d * sd) // 2 or 1}:
                    others.append(dict(series=sd, pairs=pairs))
                    others.append(dict(series=sd, pairs=pairs, measures=3))
            for extra in others:
                got, ref = decode(forward(features(kind, d, n, **extra))), reference(kind, d, n, **extra)
                total += 1
                if got != ref:
                    bad += 1
                    if bad <= 15:
                        print(f"  disagree: {kind} d={d} n={n} {extra} got={got} ref={ref}")
            del others[6:]
    print(f"grid: {total - bad}/{total} agree")


def dump():
    """Parity fixture for a port: the 10 inputs, then the 14 probabilities."""
    for _, base, extra, _ in judged():
        x = features(*base, **extra)
        print("\t".join(f"{v:.12f}" for v in [*x, *forward(x)]))


if __name__ == "__main__":
    dump() if "--dump" in sys.argv else main()
