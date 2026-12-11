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

# ---- inputs -------------------------------------------------------------
# About the dimension column:
# i0 temporal       1 if it parses as dates/times
# i1 numeric        1 if it is numeric (and not temporal)
# i2 categorical    1 otherwise
# i3 spread         log2(distinct values) / 10, clipped to [0, 1]
# i4 uniqueness     distinct values / rows
# About the other columns:
# i5 series         1 if another categorical column exists (the series candidate)
# i6 series_spread  log2(distinct values of the candidate) / 10, clipped
# i7 pair_unique    distinct (dimension, candidate) pairs / rows
# i8 measures       number of measure columns / 10
#
# In the pipeline these inputs are not computed by code from the table:
# type_net.py detects the role of each column and attends to the ones
# that fill the dimension, series and measure slots.
FEATURES = ["temporal", "numeric", "categorical", "spread", "uniqueness",
            "series", "series_spread", "pair_unique", "measures"]

K_S = 20.0   # ramp slope on a spread (ramp width 1/K = 0.05 -> ~0.5 octave)
K_M = 60.0   # steeper slope for "too many colours": 10 and 11 must differ
K_1 = 200.0  # ramp slope for "one row per value" (ramp width 0.005)
# Ramp centres sit between the last value on one side and the first on the
# other, so the boundary cases land on the right side instead of tying.
T_TEMPORAL = np.log2(3.5) / 10   # dates read as a series from 4 points
T_NUMERIC = np.log2(11.5) / 10   # numbers need 12 points to read as a curve
T_SINGLE = 0.995                 # values repeat: the measure must be aggregated
T_SEVERAL = np.log2(1.5) / 10    # colour needs at least 2 groups
T_MANY = np.log2(10.5) / 10      # ... and at most 10
T_SEVERAL_M = 0.15               # the same two limits on the count of measures / 10
T_MANY_M = 1.05

# Layer 1 (9 -> 22, ReLU): ramp half-detectors and flag pass-through.
# A pair (relu(z + .5), relu(z - .5)) subtracts to a clamp of z+.5 to [0, 1].
#          input, slope, centre
RAMPS = [
    (3, K_S, T_TEMPORAL),   # h0,  h1   enough dates
    (3, K_S, T_NUMERIC),    # h2,  h3   enough numbers
    (4, K_1, T_SINGLE),     # h7,  h8   one row per dimension value
    (6, K_S, T_SEVERAL),    # h10, h11  several series
    (6, K_M, T_MANY),       # h12, h13  too many series
    (7, K_1, T_SINGLE),     # h14, h15  one row per (dimension, series) pair
    (8, K_S, T_SEVERAL_M),  # h16, h17  several measures
    (8, K_S, T_MANY_M),     # h18, h19  too many measures
    (3, K_S, T_SEVERAL),    # h20, h21  several dimension values
]
RAMP_AT = [0, 2, 7, 10, 12, 14, 16, 18, 20]
W1 = np.zeros((22, 9))
B1 = np.zeros(22)
for (i, k, t), h in zip(RAMPS, RAMP_AT):
    W1[h, i] = W1[h + 1, i] = k
    B1[h], B1[h + 1] = -k * t + 0.5, -k * t - 0.5
W1[4, [0, 2]] = 1, -1    # h4 temporal (categorical inhibits)
W1[5, [1, 2]] = 1, -1    # h5 numeric  (categorical inhibits)
W1[6, 2] = 1             # h6 categorical
W1[9, 5] = 1             # h9 a series candidate exists

# Layer 2 (22 -> 10, ReLU): soft AND gates, relu(sum of n terms - (n-1)),
# and the facts the output heads need carried forward. A negated term
# (1 - r) costs nothing in the bias: it cancels one of the -1.
ENOUGH_T, ENOUGH_N, SINGLE, SEVERAL_S, MANY_S, PAIR, SEVERAL_M, MANY_M, SEVERAL_D = RAMP_AT
W2 = np.zeros((10, 22))


def ramp(row, at, sign=1.0):
    W2[row, at], W2[row, at + 1] = sign, -sign


ramp(0, ENOUGH_T); W2[0, 4] = 1          # a0 line over time = temporal AND enough points
ramp(1, ENOUGH_N); W2[1, 5] = 1          # a1 curve          = numeric AND enough points
W2[2, 4] = 1                             # a2 temporal
W2[3, 5] = 1                             # a3 numeric
W2[4, 6] = 1                             # a4 categorical
ramp(5, SINGLE)                          # a5 single = one row per dimension value
# a6 series = candidate AND several AND NOT too many AND NOT single
W2[6, 9] = 1; ramp(6, SEVERAL_S); ramp(6, MANY_S, -1); ramp(6, SINGLE, -1)
# a7 exact = series AND one row per (dimension, series) pair
W2[7] = W2[6]; ramp(7, PAIR)
ramp(8, SEVERAL_M); ramp(8, MANY_M, -1)  # a8 wide = several measures AND NOT too many
ramp(9, SEVERAL_D, -1)                   # a9 lone = NOT several dimension values
B2 = np.array([-1.0, -1.0, 0, 0, 0, 0, -1.0, -2.0, 0, 1.0])

# Layer 3 (10 -> 14, linear): logits of the five heads.
G = 6.0   # a fully-on gate gives a logit margin of 6: about 99.8% for two tokens
HEADS = [
    ("mark", ["bar", "line", "text"]),
    ("dimension.channel", ["y", "x"]),
    ("dimension.type", ["nominal", "ordinal", "temporal", "quantitative"]),
    ("measure.aggregate", ["none", "mean"]),
    ("color", ["none", "series", "measures"]),
]
W3 = np.array([
    # time curve temp num  cat single series exact wide  lone
    [-G,  -G,   0,   0,   0,   0,   0,     0,   0,     0],   # mark = bar
    [G,    G,   0,   0,   0,   0,   0,     0,   0,     0],   # mark = line
    [0,    0,   0,   0,   0,   0,   0,     0,   0, 2 * G],   # mark = text      nothing to split the value by
    [-G,  -G,   0,   0,   0,   0,   0,     0,   0,     0],   # dimension.channel = y    horizontal bars
    [G,    G,   0,   0,   0,   0,   0,     0,   0,     0],   # dimension.channel = x    a line runs along x
    [0,    0,   0,   0,   G,   0,   0,     0,   0,     0],   # dimension.type = nominal       categorical
    [-G,  -G,   G,   G,   0,   0,   0,     0,   0,     0],   # dimension.type = ordinal       dates or numbers, but no line
    [G,    0,   0,   0,   0,   0,   0,     0,   0,     0],   # dimension.type = temporal      line over time
    [0,    G,   0,   0,   0,   0,   0,     0,   0,     0],   # dimension.type = quantitative  curve
    [0,    0,   0,   0,   0,   G,   0,     G,   0,     0],   # measure.aggregate = none   one row per mark
    [0,    0,   0,   0,   0,  -G,   0,    -G,   0,     0],   # measure.aggregate = mean
    [0,    0,   0,   0,   0,   0,   0,     0,   0,     0],   # color = none      (bias only)
    [0,    0,   0,   0,   0,   0, 2 * G,   0,   0, -2 * G],  # color = series    beats measures when both hold
    [0,    0,   0,   0,   0,   0,   0,     0,   G, -2 * G],  # color = measures  text has no colour
], dtype=float)
B3 = np.array([G / 2, -G / 2, -G / 2, G / 2, -G / 2, 0, 0, 0, 0, -G / 2, G / 2, G / 2, -G / 2, 0])


def forward(x):
    """Returns the 14 probabilities: a softmax within each head."""
    h = np.maximum(W1 @ x + B1, 0)
    a = np.maximum(W2 @ h + B2, 0)
    z = W3 @ a + B3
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
    """series: distinct values of the series candidate, 0 if there is none.
    pairs: distinct (dimension, candidate) pairs. measures: measure columns."""
    spread = lambda n: min(1.0, np.log2(max(n, 1)) / 10)
    return np.array([
        kind == "temporal", kind == "numeric", kind == "categorical",
        spread(distinct), distinct / max(rows, 1),
        series > 0, spread(series), pairs / max(rows, 1), measures / 10,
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
    single = distinct / max(rows, 1) >= 0.995
    lone = distinct < 2
    by_series = 2 <= series <= 10 and not single
    if lone:
        color = "none"
    elif by_series:
        color = "series"
    else:
        color = "measures" if 2 <= measures <= 10 else "none"
    exact = by_series and pairs / max(rows, 1) >= 0.995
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
    """Parity fixture for a port: the 9 inputs, then the 14 probabilities."""
    for _, base, extra, _ in judged():
        x = features(*base, **extra)
        print("\t".join(f"{v:.12f}" for v in [*x, *forward(x)]))


if __name__ == "__main__":
    dump() if "--dump" in sys.argv else main()
