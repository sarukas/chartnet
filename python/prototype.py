"""Hand-wired chart-type network: prototype and judging harness.

No training loop. Every weight below was chosen by hand so that the
network computes a soft version of a small decision procedure. The
harness measures the network against (a) the crisp reference rule it
was compiled from and (b) a suite of cases labelled by judgement, so
the weights can be tweaked by inspection.
"""
import itertools
import numpy as np

# ---- inputs -------------------------------------------------------------
# x0 temporal     1 if the x column parses as dates/times
# x1 numeric      1 if the x column is numeric (and not temporal)
# x2 categorical  1 otherwise
# x3 spread       log2(distinct x values) / 10, clipped to [0, 1]
# x4 uniqueness   distinct x values / rows
FEATURES = ["temporal", "numeric", "categorical", "spread", "uniqueness"]

K_S = 20.0   # ramp slope on spread     (ramp width 1/K = 0.05 -> ~0.5 octave)
K_U = 10.0   # ramp slope on uniqueness (ramp width 0.1)
# Ramp centres sit between the last "bar" value and the first "line" value,
# so the boundary cases land on the right side instead of tying at 0.5.
T_TEMPORAL = np.log2(3.5) / 10   # temporal x reads as a trend from 4 points
T_NUMERIC = np.log2(11.5) / 10   # numeric x needs 12 points to read as a curve
T_UNIQUE = 0.15                  # ... and at most ~5 series (y values per x)

# Layer 1 (5 -> 8, ReLU): ramp half-detectors and type pass-through.
# A pair (relu(z + .5), relu(z - .5)) subtracts to a clamp of z+.5 to [0, 1].
W1 = np.array([
    # temp num  cat  spread uniq
    [0,   0,   0,   K_S,   0],    # h0 temporal-spread ramp, lower knee
    [0,   0,   0,   K_S,   0],    # h1 temporal-spread ramp, upper knee
    [0,   0,   0,   K_S,   0],    # h2 numeric-spread ramp, lower knee
    [0,   0,   0,   K_S,   0],    # h3 numeric-spread ramp, upper knee
    [0,   0,   0,   0,   K_U],    # h4 uniqueness ramp, lower knee
    [0,   0,   0,   0,   K_U],    # h5 uniqueness ramp, upper knee
    [1,   0,  -1,   0,     0],    # h6 temporal (categorical inhibits)
    [0,   1,  -1,   0,     0],    # h7 numeric  (categorical inhibits)
], dtype=float)
B1 = np.array([
    -K_S * T_TEMPORAL + 0.5, -K_S * T_TEMPORAL - 0.5,
    -K_S * T_NUMERIC + 0.5,  -K_S * T_NUMERIC - 0.5,
    -K_U * T_UNIQUE + 0.5,   -K_U * T_UNIQUE - 0.5,
    0.0, 0.0,
])

# Layer 2 (8 -> 2, ReLU): soft AND gates. relu(sum of n terms - (n-1)).
W2 = np.array([
    # h0  h1  h2  h3  h4  h5  h6  h7
    [1, -1,  0,  0,  0,  0,  1,  0],   # a0 = temporal AND enough points
    [0,  0,  1, -1,  1, -1,  0,  1],   # a1 = numeric AND enough points AND unique
], dtype=float)
B2 = np.array([-1.0, -2.0])

# Layer 3 (2 -> 2, linear): OR of the gates into [bar, line] logits.
GAIN = 6.0
W3 = np.array([[-GAIN, -GAIN],
               [GAIN,  GAIN]])
B3 = np.array([GAIN / 2, -GAIN / 2])

CLASSES = ["bar", "line"]


def forward(x):
    h = np.maximum(W1 @ x + B1, 0)
    a = np.maximum(W2 @ h + B2, 0)
    z = W3 @ a + B3
    e = np.exp(z - z.max())
    return e / e.sum()


def features(kind, distinct, rows):
    return np.array([
        kind == "temporal", kind == "numeric", kind == "categorical",
        min(1.0, np.log2(max(distinct, 1)) / 10),
        distinct / max(rows, 1),
    ], dtype=float)


def reference(kind, distinct, rows):
    """The crisp rule the network was compiled from."""
    if kind == "temporal":
        return "line" if distinct >= 4 else "bar"
    if kind == "numeric":
        return "line" if distinct >= 12 and distinct / rows >= 0.15 else "bar"
    return "bar"


# Cases labelled by judgement, not by the rule: (description, kind, distinct, rows, label)
JUDGED = [
    ("revenue by region",                 "categorical",   5,    5, "bar"),
    ("headcount by department",           "categorical",  12,   12, "bar"),
    ("sales by product, 200 SKUs",        "categorical", 200,  200, "bar"),
    ("orders by country, raw rows",       "categorical",  30, 5000, "bar"),
    ("daily active users, 1 year",        "temporal",    365,  365, "line"),
    ("monthly revenue, 3 years",          "temporal",     36,   36, "line"),
    ("quarterly revenue, 2 years",        "temporal",      8,    8, "line"),
    ("monthly revenue x 4 regions",       "temporal",     24,   96, "line"),
    ("this year vs last year",            "temporal",      2,    2, "bar"),
    ("three annual totals",               "temporal",      3,    3, "bar"),
    ("hourly sensor readings",            "temporal",   2000, 2000, "line"),
    ("timestamped events, many per day",  "temporal",     90, 9000, "line"),
    ("dose-response curve, 40 doses",     "numeric",      40,   40, "line"),
    ("f(x) sampled at 500 points",        "numeric",     500,  500, "line"),
    ("survey rating 1-5 counts",          "numeric",       5,    5, "bar"),
    ("rating 1-5, raw responses",         "numeric",       5,  800, "bar"),
    ("household size 1-8",                "numeric",       8,    8, "bar"),
    ("age (18-90) of 10k customers",      "numeric",      73, 10000, "bar"),
    ("price by 15 size steps",            "numeric",      15,   15, "line"),
    ("price at 12 size steps, 2 brands",  "numeric",      12,   24, "line"),
    ("single row",                        "numeric",       1,    1, "bar"),
]


def main():
    print("== judged cases ==")
    wrong = 0
    for desc, kind, d, n, label in JUDGED:
        p = forward(features(kind, d, n))
        got = CLASSES[int(p.argmax())]
        flag = "" if got == label else "  <-- MISMATCH"
        wrong += got != label
        print(f"{desc:36s} {kind:11s} d={d:<5d} n={n:<6d} bar={p[0]:.2f} line={p[1]:.2f} -> {got}{flag}")
    print(f"judged: {len(JUDGED) - wrong}/{len(JUDGED)} agree\n")

    print("== fidelity to reference rule (grid) ==")
    total = bad = 0
    unsure = 0
    for kind in ["temporal", "numeric", "categorical"]:
        for d, mult in itertools.product(range(1, 400), [1, 1.5, 2, 3, 5, 8, 20, 100]):
            n = int(d * mult)
            p = forward(features(kind, d, n))
            total += 1
            unsure += abs(p[1] - 0.5) < 0.25
            if CLASSES[int(p.argmax())] != reference(kind, d, n):
                bad += 1
                if bad <= 15:
                    print(f"  disagree: {kind} d={d} n={n} line={p[1]:.2f} ref={reference(kind, d, n)}")
    print(f"grid: {total - bad}/{total} agree, {unsure} low-confidence (|p-0.5|<0.25)")


def dump():
    """Parity fixture for the Rust port: kind, distinct, rows, p_bar, p_line."""
    cases = [(k, d, n) for _, k, d, n, _ in JUDGED]
    for kind in ["temporal", "numeric", "categorical"]:
        for d in [1, 2, 3, 4, 5, 9, 10, 11, 12, 13, 14, 20, 100, 1023, 1024, 5000]:
            for mult in [1, 2, 5, 6, 7, 8, 10, 50]:
                cases.append((kind, d, d * mult))
    for kind, d, n in cases:
        p = forward(features(kind, d, n))
        print(f"{kind}\t{d}\t{n}\t{p[0]:.12f}\t{p[1]:.12f}")


if __name__ == "__main__":
    import sys
    dump() if "--dump" in sys.argv else main()
