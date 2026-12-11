"""Hand-wired chart network: prototype and judging harness.

No training loop. Every weight below was chosen by hand so that the
network computes a soft version of a small decision procedure. Its
output is four groups of logits ("heads"), each a softmax over the
allowed values of one part of a Vega-Lite spec:

    mark                bar | line
    dimension.channel   y | x
    dimension.type      nominal | ordinal | temporal | quantitative
    measure.aggregate   none | mean

The dimension is the column that the measure is shown against. A time
series is a line with the dimension on x. A snapshot (one result split
by a dimension) is horizontal bars: the dimension on y, the measure on x.

The harness measures the network against (a) the crisp reference rule it
was compiled from and (b) a suite of cases labelled by judgement, so
the weights can be tweaked by inspection.
"""
import itertools
import sys

import numpy as np

# ---- inputs -------------------------------------------------------------
# All inputs describe the dimension column.
# i0 temporal     1 if it parses as dates/times
# i1 numeric      1 if it is numeric (and not temporal)
# i2 categorical  1 otherwise
# i3 spread       log2(distinct values) / 10, clipped to [0, 1]
# i4 uniqueness   distinct values / rows
FEATURES = ["temporal", "numeric", "categorical", "spread", "uniqueness"]

K_S = 20.0   # ramp slope on spread     (ramp width 1/K = 0.05 -> ~0.5 octave)
K_1 = 200.0  # ramp slope for "one row per value" (ramp width 0.005)
# Ramp centres sit between the last "bar" value and the first "line" value,
# so the boundary cases land on the right side instead of tying at 0.5.
T_TEMPORAL = np.log2(3.5) / 10   # dates read as a series from 4 points
T_NUMERIC = np.log2(11.5) / 10   # numbers need 12 points to read as a curve
T_SINGLE = 0.995                 # values repeat: the measure must be aggregated

# Layer 1 (5 -> 9, ReLU): ramp half-detectors and type pass-through.
# A pair (relu(z + .5), relu(z - .5)) subtracts to a clamp of z+.5 to [0, 1].
W1 = np.array([
    # temp num  cat  spread uniq
    [0,   0,   0,   K_S,   0],    # h0 temporal-spread ramp, lower knee
    [0,   0,   0,   K_S,   0],    # h1 temporal-spread ramp, upper knee
    [0,   0,   0,   K_S,   0],    # h2 numeric-spread ramp, lower knee
    [0,   0,   0,   K_S,   0],    # h3 numeric-spread ramp, upper knee
    [1,   0,  -1,   0,     0],    # h4 temporal (categorical inhibits)
    [0,   1,  -1,   0,     0],    # h5 numeric  (categorical inhibits)
    [0,   0,   1,   0,     0],    # h6 categorical
    [0,   0,   0,   0,   K_1],    # h7 one-row-per-value ramp, lower knee
    [0,   0,   0,   0,   K_1],    # h8 one-row-per-value ramp, upper knee
], dtype=float)
B1 = np.array([
    -K_S * T_TEMPORAL + 0.5, -K_S * T_TEMPORAL - 0.5,
    -K_S * T_NUMERIC + 0.5,  -K_S * T_NUMERIC - 0.5,
    0.0, 0.0, 0.0,
    -K_1 * T_SINGLE + 0.5,   -K_1 * T_SINGLE - 0.5,
])

# Layer 2 (9 -> 6, ReLU): soft AND gates, relu(sum of n terms - (n-1)),
# and the facts the output heads need carried forward.
W2 = np.array([
    # h0  h1  h2  h3  h4  h5  h6  h7  h8
    [1, -1,  0,  0,  1,  0,  0,  0,  0],   # a0 series = temporal AND enough points
    [0,  0,  1, -1,  0,  1,  0,  0,  0],   # a1 curve  = numeric AND enough points
    [0,  0,  0,  0,  1,  0,  0,  0,  0],   # a2 temporal
    [0,  0,  0,  0,  0,  1,  0,  0,  0],   # a3 numeric
    [0,  0,  0,  0,  0,  0,  1,  0,  0],   # a4 categorical
    [0,  0,  0,  0,  0,  0,  0,  1, -1],   # a5 single = one row per value
], dtype=float)
B2 = np.array([-1.0, -1.0, 0.0, 0.0, 0.0, 0.0])

# Layer 3 (6 -> 10, linear): logits of the four heads.
G = 6.0   # a fully-on gate gives a logit margin of 6: about 99.8% for two tokens
HEADS = [
    ("mark", ["bar", "line"]),
    ("dimension.channel", ["y", "x"]),
    ("dimension.type", ["nominal", "ordinal", "temporal", "quantitative"]),
    ("measure.aggregate", ["none", "mean"]),
]
W3 = np.array([
    # series curve temp num cat  single
    [-G,  -G,   0,   0,   0,   0],   # mark = bar
    [G,    G,   0,   0,   0,   0],   # mark = line
    [-G,  -G,   0,   0,   0,   0],   # dimension.channel = y    horizontal bars
    [G,    G,   0,   0,   0,   0],   # dimension.channel = x    a line runs along x
    [0,    0,   0,   0,   G,   0],   # dimension.type = nominal       categorical
    [-G,  -G,   G,   G,   0,   0],   # dimension.type = ordinal       dates or numbers, but no line
    [G,    0,   0,   0,   0,   0],   # dimension.type = temporal      series
    [0,    G,   0,   0,   0,   0],   # dimension.type = quantitative  curve
    [0,    0,   0,   0,   0,   G],   # measure.aggregate = none
    [0,    0,   0,   0,   0,  -G],   # measure.aggregate = mean
], dtype=float)
B3 = np.array([G / 2, -G / 2, G / 2, -G / 2, 0, 0, 0, 0, -G / 2, G / 2])


def forward(x):
    """Returns the 10 probabilities: a softmax within each head."""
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
    """Picks the most probable token of each head: (mark, channel, type, aggregate)."""
    out, i = [], 0
    for _, tokens in HEADS:
        out.append(tokens[int(np.argmax(p[i:i + len(tokens)]))])
        i += len(tokens)
    return tuple(out)


def features(kind, distinct, rows):
    return np.array([
        kind == "temporal", kind == "numeric", kind == "categorical",
        min(1.0, np.log2(max(distinct, 1)) / 10),
        distinct / max(rows, 1),
    ], dtype=float)


def reference(kind, distinct, rows):
    """The crisp rule the network was compiled from."""
    line = (kind == "temporal" and distinct >= 4) or (kind == "numeric" and distinct >= 12)
    if kind == "categorical":
        dtype = "nominal"
    elif not line:
        dtype = "ordinal"
    else:
        dtype = "temporal" if kind == "temporal" else "quantitative"
    single = distinct / max(rows, 1) >= 0.995
    return ("line" if line else "bar", "x" if line else "y", dtype, "none" if single else "mean")


# Cases labelled by judgement, not by the rule:
# (description, kind, distinct, rows, mark, dimension.type, measure.aggregate)
# The channel is not labelled separately: bars are horizontal, lines run along x.
B, L = "bar", "line"
JUDGED = [
    ("revenue by region",                 "categorical",   5,    5, B, "nominal", "none"),
    ("headcount by department",           "categorical",  12,   12, B, "nominal", "none"),
    ("sales by product, 200 SKUs",        "categorical", 200,  200, B, "nominal", "none"),
    ("orders by country, raw rows",       "categorical",  30, 5000, B, "nominal", "mean"),
    ("daily active users, 1 year",        "temporal",    365,  365, L, "temporal", "none"),
    ("monthly revenue, 3 years",          "temporal",     36,   36, L, "temporal", "none"),
    ("quarterly revenue, 2 years",        "temporal",      8,    8, L, "temporal", "none"),
    ("monthly revenue x 4 regions",       "temporal",     24,   96, L, "temporal", "mean"),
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
    ("price at 12 size steps, 2 brands",  "numeric",      12,   24, L, "quantitative", "mean"),
    ("40 doses, one measured twice",      "numeric",      40,   41, L, "quantitative", "mean"),
    ("single row",                        "numeric",       1,    1, B, "ordinal", "none"),
]


def main():
    print("== judged cases ==")
    wrong = 0
    for desc, kind, d, n, *label in JUDGED:
        p = forward(features(kind, d, n))
        got = decode(p)
        label = (label[0], "x" if label[0] == L else "y", *label[1:])
        ok = got == label
        wrong += not ok
        conf = " ".join(f"{max(p[i:j]):.2f}" for i, j in [(0, 2), (2, 4), (4, 8), (8, 10)])
        print(f"{desc:36s} {kind:11s} d={d:<5d} n={n:<6d} {'/'.join(got):28s} {conf}"
              + ("" if ok else f"  <-- MISMATCH, judged {'/'.join(label)}"))
    print(f"judged: {len(JUDGED) - wrong}/{len(JUDGED)} agree\n")

    print("== fidelity to reference rule (grid) ==")
    total = bad = 0
    for kind in ["temporal", "numeric", "categorical"]:
        for d, mult in itertools.product(range(1, 400), [1, 1.004, 1.02, 1.5, 2, 3, 5, 8, 20, 100]):
            n = int(d * mult)
            got, ref = decode(forward(features(kind, d, n))), reference(kind, d, n)
            total += 1
            if got != ref:
                bad += 1
                if bad <= 15:
                    print(f"  disagree: {kind} d={d} n={n} got={got} ref={ref}")
    print(f"grid: {total - bad}/{total} agree")


def dump():
    """Parity fixture for the Rust port: kind, distinct, rows, 10 probabilities."""
    cases = [(k, d, n) for _, k, d, n, *_ in JUDGED]
    for kind in ["temporal", "numeric", "categorical"]:
        for d in [1, 2, 3, 4, 5, 9, 10, 11, 12, 13, 14, 20, 100, 1023, 1024, 5000]:
            for extra in [0, 1, d // 100, d, 4 * d, 5 * d, 6 * d, 7 * d, 9 * d, 49 * d]:
                cases.append((kind, d, d + extra))
    for kind, d, n in dict.fromkeys(cases):
        p = forward(features(kind, d, n))
        print(f"{kind}\t{d}\t{n}\t" + "\t".join(f"{v:.12f}" for v in p))


if __name__ == "__main__":
    dump() if "--dump" in sys.argv else main()
