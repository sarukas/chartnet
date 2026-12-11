"""Hand-wired type network: from the raw text of a table to the inputs
of the chart network.

Nothing here parses a date or a number. The network reads characters:

    cell encoder    characters -> embedding -> convolution -> pooling -> MLP
                    one vector per cell: nonempty, number, date, year, geo
    orientation     are the records in rows (tall) or in columns (wide)?
    header          is the first row a header?
    column roles    measure | dimension | date | geo, per column
    slots           attention over the columns: which one is the dimension,
                    which one the series, which ones the measures

Every weight is set by hand. Code does four things that are not network:
it turns characters and words into indices, it counts the distinct values
of a column, it measures how evenly numeric values are spaced, and it
applies the orientation and header decisions to the table.

Run this file to judge the cell encoder and the column roles.
"""
import re
import sys

import numpy as np

import vocab

G = 6.0   # output gain, as in chart_net


# ---- building blocks ----------------------------------------------------
class Layer:
    """A ReLU layer that is built unit by unit, with named units.

    Inputs are named too, so a weight is written as {input name: value}.
    """

    def __init__(self, inputs):
        self.inputs = list(inputs)
        self.names, self.rows, self.bias = [], [], []

    def unit(self, name, weights, bias=0.0):
        row = np.zeros(len(self.inputs))
        for k, v in weights.items():
            row[self.inputs.index(k)] += v
        self.names.append(name)
        self.rows.append(row)
        self.bias.append(bias)

    def ramp(self, name, weights, centre, slope):
        """Two units whose difference rises from 0 to 1 around centre."""
        w = {k: v * slope for k, v in weights.items()}
        self.unit(name + "+", w, -slope * centre + 0.5)
        self.unit(name + "-", w, -slope * centre - 0.5)

    def at_least(self, name, weights, k):
        """A ramp for whole numbers: 1 if the weighted count is >= k, else 0."""
        self.ramp(name, weights, k - 0.5, 1.0)

    def freeze(self):
        self.W, self.b = np.array(self.rows), np.array(self.bias)
        return self

    def __call__(self, x):
        return np.maximum(x @ self.W.T + self.b, 0)


def r(name, sign=1.0):
    """Weights that read a ramp of the previous layer."""
    return {name + "+": sign, name + "-": -sign}


def merge(*dicts):
    out = {}
    for d in dicts:
        for k, v in d.items():
            out[k] = out.get(k, 0) + v
    return out


def softmax(z):
    e = np.exp(z - np.max(z))
    return e / e.sum()


# ---- cell encoder -------------------------------------------------------
# Character embedding: one row per ASCII code, one column per channel.
# Row 0 stands for every character outside ASCII and counts as a letter.
CHANNELS = ["digit", "letter", "dash", "slash", "dot", "colon", "comma", "space", "other",
            "one", "two", "nine", "zero", "plus"]
CHAR_EMB = np.zeros((128, len(CHANNELS)))
for code in range(1, 128):
    ch = chr(code)
    cls = ("digit" if ch.isdigit() else "letter" if ch.isalpha() else
           {"-": "dash", "/": "slash", ".": "dot", ":": "colon", ",": "comma", " ": "space", "+": "plus"}.get(ch, "other"))
    CHAR_EMB[code, CHANNELS.index(cls)] = 1
    if ch in "1290":
        CHAR_EMB[code, CHANNELS.index({"1": "one", "2": "two", "9": "nine", "0": "zero"}[ch])] = 1
CHAR_EMB[0, CHANNELS.index("letter")] = 1

# Convolution over the character sequence. Each filter looks at 6 positions:
# the one before a spot, and five from it on. ReLU, then summed over the cell.
TAPS = 6
D, ONE, TWO, NINE, ZERO = (CHANNELS.index(c) for c in ["digit", "one", "two", "nine", "zero"])
CONV = np.zeros((4, TAPS, len(CHANNELS)))
CONV_B = np.array([0.0, -3.0, -3.0, -1.0])
CONV[0, 0, D], CONV[0, 1, D] = -1, 1          # a run of digits starts here
for f, (a, b) in ((1, (ONE, NINE)), (2, (TWO, ZERO))):
    # a year: 19dd or 20dd, with no digit before or after
    CONV[f, 0, D], CONV[f, 1, a], CONV[f, 2, b], CONV[f, 3, D], CONV[f, 4, D], CONV[f, 5, D] = -1, 1, 1, 1, 1, -1

# a sign after a digit: 65+ and 18-24 are not numbers, +5 and -12 are
CONV[3, 1, D], CONV[3, 2, CHANNELS.index("dash")], CONV[3, 2, CHANNELS.index("plus")] = 1, 1, 1

# Word embedding (months, quarters) and cell embedding (places).
WORD_EMB = {w: np.array([1.0, 0.0]) for w in vocab.MONTHS + vocab.QUARTERS}
CELL_EMB = {p: np.array([0.0, 1.0]) for p in vocab.PLACES}
NO_EMB = np.zeros(2)

# What the cell MLP reads: the pooled channels, the pooled filters, the embeddings.
POOLED = CHANNELS[:9] + ["plus", "groups", "years", "late_sign", "period_word", "place"]
COUNTS = {c: 1.0 for c in CHANNELS[:9] + ["plus"]}
NON_DIGITS = {c: 1.0 for c in CHANNELS[1:9] + ["plus"]}

C1 = Layer(POOLED)                                 # layer 1: "at least k" detectors
C1.at_least("any", COUNTS, 1)
C1.at_least("digit", {"digit": 1}, 1)
C1.at_least("non_digit", NON_DIGITS, 1)
C1.at_least("letter", {"letter": 1}, 1)
C1.at_least("letters3", {"letter": 1}, 3)
C1.at_least("dashes2", {"dash": 1}, 2)
C1.at_least("slash", {"slash": 1}, 1)
C1.at_least("slashes2", {"slash": 1}, 2)
C1.at_least("slashes3", {"slash": 1}, 3)
C1.at_least("dots2", {"dot": 1}, 2)
C1.at_least("colon", {"colon": 1}, 1)
C1.at_least("space", {"space": 1}, 1)
C1.at_least("others2", {"other": 1, "plus": 1}, 2)
C1.at_least("late_sign", {"late_sign": 1}, 1)
C1.at_least("date_sep", {"dash": 2, "slash": 2, "dot": 1}, 2)   # a dash, a slash, or two dots
C1.at_least("groups2", {"groups": 1}, 2)
C1.at_least("groups3", {"groups": 1}, 3)
C1.at_least("groups4", {"groups": 1}, 4)
# digit groups that a decimal point or a thousands comma does not explain
C1.at_least("loose_groups2", {"groups": 1, "dot": -1, "comma": -1}, 2)
C1.at_least("year", {"years": 1}, 1)
C1.at_least("period_word", {"period_word": 1}, 1)
C1.at_least("place", {"place": 1}, 1)
C1.freeze()

C2 = Layer(C1.names)                               # layer 2: AND gates
C2.unit("nonempty", r("any"))
# number: digits, and nothing that a plain number does not have      1,204.50  -3  12%
C2.unit("number", merge(r("digit"), r("letter", -1), r("slash", -1), r("colon", -1), r("dashes2", -1),
                        r("dots2", -1), r("loose_groups2", -1), r("space", -1), r("others2", -1),
                        r("late_sign", -1)))
# date A: a year, a date separator, a second group of digits         2024-03-05  5.3.2024  2024-Q1
C2.unit("date_a", merge(r("year"), r("date_sep"), r("groups2"), r("letters3", -1)), -2)
# date B: a year and a month or quarter word                         Mar 2024  Q1 2024
C2.unit("date_b", merge(r("year"), r("period_word")), -1)
# date C: three groups of digits around two slashes                  3/5/24
C2.unit("date_c", merge(r("slashes2"), r("groups3"), r("letter", -1), r("slashes3", -1), r("groups4", -1)), -1)
# year: a year and nothing else                                      2024
C2.unit("year", merge(r("year"), r("groups2", -1), r("non_digit", -1)))
C2.unit("geo", r("place"))
C2.freeze()

C3 = Layer(C2.names)                               # layer 3: OR of the dates, clamped to 1
for name in ["nonempty", "number", "year", "geo"]:
    C3.unit(name, {name: 1})
C3.unit("date+", {"date_a": 1, "date_b": 1, "date_c": 1})
C3.unit("date-", {"date_a": 1, "date_b": 1, "date_c": 1}, -1)
C3.freeze()
CELL_OUT = ["nonempty", "number", "date", "year", "geo"]
C4 = np.zeros((5, len(C3.names)))                  # layer 4: linear read-out
for i, name in enumerate(CELL_OUT):
    for k, v in ({name: 1} if name != "date" else r("date")).items():
        C4[i, C3.names.index(k)] = v


def encode_cell(text):
    """Runs the cell encoder on one cell. Returns the 5 values of CELL_OUT."""
    text = text.strip()
    codes = [ord(c) if ord(c) < 128 else 0 for c in text]
    x = np.zeros((len(codes) + TAPS, len(CHANNELS)))          # zero padding: 1 before, 5 after
    x[1:1 + len(codes)] = CHAR_EMB[codes]
    conv = np.zeros(4)
    for t in range(len(codes)):
        conv += np.maximum(np.tensordot(CONV, x[t:t + TAPS], axes=([1, 2], [0, 1])) + CONV_B, 0)
    words = set(re.findall(r"[a-z0-9]+", text.lower()))
    emb = sum((WORD_EMB.get(w, NO_EMB) for w in words), NO_EMB) + CELL_EMB.get(" ".join(text.lower().split()), NO_EMB)
    sums = x.sum(axis=0)
    pooled = np.concatenate([sums[:9], [sums[-1], conv[0], conv[1] + conv[2], conv[3]], emb])
    return C4 @ C3(C2(C1(pooled)))


def pool(cells):
    """Mean of the cell vectors over the non-empty cells of a line.
    Returns (number of non-empty cells, fractions number/date/year/geo)."""
    total = cells.sum(axis=0) if len(cells) else np.zeros(5)
    return total[0], total[1:] / max(total[0], 1.0)


# ---- orientation head ---------------------------------------------------
# Three kinds of evidence, each compared between the two directions:
#   body purity   a line of records of one field is pure: all numbers, all
#                 dates or all text. Its first cell may be a name, so this
#                 is judged on the rest of the line.
#   whole purity  the same on the whole line: a name cell over 12 numbers
#                 hardly disturbs, a date next to 3 numbers does.
#   date axis     dates down the first column mean records in rows; dates
#                 along the first row mean records in columns.
# A line needs two cells to count as evidence of purity.
PURITY = Layer(["cells", "number", "date"])
PURITY.unit("numbers", {"number": 2}, -1)
PURITY.unit("dates", {"date": 2}, -1)
PURITY.unit("text", {"number": -2, "date": -2}, 1)
PURITY.at_least("evidence", {"cells": 1}, 2)
PURITY.freeze()
PURE = Layer(PURITY.names)
PURE.unit("pure", merge({"numbers": 1, "dates": 1, "text": 1}, r("evidence")), -1)
PURE.freeze()
ORIENTATION = ["tall", "wide"]     # tall: records in rows. wide: records in columns.
W_BODY, W_WHOLE, W_DATES, B_TALL = G, G / 2, G, 1.0     # the bias: when in doubt, tall


def purity(cells, skip):
    """Mean purity of the columns of a block of cell vectors [rows, columns, 5],
    leaving out the first `skip` cells of each column."""
    out = []
    for c in range(cells.shape[1]):
        n, f = pool(cells[skip:, c])
        out.append(PURE(PURITY(np.array([n, f[0], f[1]])))[0])
    return float(np.mean(out)) if out else 0.0


def date_axis(cells):
    """Share of dates and years in the first column, below the corner cell."""
    _, f = pool(cells[1:, 0])
    return f[1] + f[2]


def orientation(cells):
    turned = cells.transpose(1, 0, 2)
    z = (W_BODY * (purity(cells, 1) - purity(turned, 1))
         + W_WHOLE * (purity(cells, 0) - purity(turned, 0))
         + W_DATES * (date_axis(cells) - date_axis(turned)) + B_TALL)
    return softmax(np.array([z, -z]))


# ---- header head --------------------------------------------------------
# A first cell speaks against a header if it is of the kind of the cells
# below it: a number over numbers, a date over dates. A year over numbers
# that are not years does not count: it may name a column.
HEAD1 = Layer(["first_number", "first_date", "first_year", "number", "date", "year"])
HEAD1.unit("year_over_others", {"first_year": 1, "year": -1})
HEAD1.unit("number_over_numbers", {"first_number": 1, "number": 1}, -1)
HEAD1.unit("date_over_dates", {"first_date": 1, "date": 1}, -1)
HEAD1.freeze()
HEAD2 = Layer(HEAD1.names)
HEAD2.unit("against", {"number_over_numbers": 1, "year_over_others": -1, "date_over_dates": 1})
HEAD2.freeze()
ROWS2 = Layer(["rows"])
ROWS2.at_least("rows2", {"rows": 1}, 2)
ROWS2.freeze()
HEADER = ["header", "no header"]


def header(cells):
    against = [0.0]
    for c in range(cells.shape[1]):
        _, f = pool(cells[1:, c])
        first = cells[0, c]
        against.append(HEAD2(HEAD1(np.array([first[1], first[2], first[3], f[0], f[1], f[2]])))[0])
    rows2 = ROWS2(np.array([cells.shape[0]]))
    z = G * (rows2[0] - rows2[1] - max(against)) - G / 2      # max pooling over the columns
    return softmax(np.array([z, -z]))


# ---- column roles -------------------------------------------------------
# Inputs per column: the pooled cell fractions, and three statistics of
# its distinct values.
COLUMN_IN = ["number", "date", "year", "geo", "uniqueness", "spread", "grid"]
SHARE, K = 0.85, 20.0      # "nearly all cells": the ramp runs from 0.825 to 0.875
R1 = Layer(COLUMN_IN)
R1.ramp("numbers", {"number": 1}, SHARE, K)
R1.ramp("dates", {"date": 1, "year": 1}, SHARE, K)
R1.ramp("places", {"geo": 1}, SHARE, K)
R1.ramp("grid", {"grid": 1}, SHARE, K)                       # evenly spaced values
R1.ramp("five", {"spread": 1}, np.log2(4.5) / 10, K)         # at least 5 distinct values
R1.ramp("several", {"spread": 1}, np.log2(1.5) / 10, K)      # at least 2
R1.ramp("many", {"spread": 1}, np.log2(10.5) / 10, 60.0)     # more than 10
R1.freeze()
R2 = Layer(R1.names)
R2.unit("date", r("dates"))
R2.unit("geo", merge(r("places"), r("dates", -1)))
R2.unit("number", merge(r("numbers"), r("dates", -1)))
# a scale: numbers on an even grid of 5 or more values act as a dimension   1..5, 5/10/15.., 18..70
# (with fewer, three totals that happen to rise evenly would pass for one)
R2.unit("scale", merge(r("numbers"), r("dates", -1), r("grid"), r("five")), -2)
R2.unit("text", merge(r("numbers", -1), r("dates", -1), r("places", -1)), 1)
R2.unit("few", merge(r("several"), r("many", -1)))           # 2 to 10 values: good for colour
R2.freeze()
ROLES = ["measure", "dimension", "date", "geo"]
ROLE_W = np.zeros((4, len(R2.names)))
for role, weights in zip(ROLES, [{"number": G, "scale": -G}, {"text": G, "scale": G}, {"date": G}, {"geo": G}]):
    for k, v in weights.items():
        ROLE_W[ROLES.index(role), R2.names.index(k)] = v


def column_stats(texts):
    """The three statistics of a column that code computes: how many
    distinct values, relative to rows and on a log scale, and how evenly
    the distinct values are spaced if they are read as numbers."""
    values = [t.strip() for t in texts if t.strip()]
    distinct = set(values)
    numbers = set()
    for v in distinct:
        try:
            numbers.add(float(v.replace(",", "")))
        except ValueError:
            pass
    gaps = np.diff(sorted(numbers))
    grid = float(np.mean(np.isclose(gaps, gaps.min()))) if len(gaps) and len(numbers) == len(distinct) else 0.0
    spread = min(1.0, np.log2(max(len(distinct), 1)) / 10)
    return len(distinct), len(values), np.array([len(distinct) / max(len(values), 1), spread, grid])


def column_role(cells, texts):
    """Returns (role probabilities, layer-2 activations by name, distinct, rows, stats)."""
    _, f = pool(cells)
    distinct, rows, stats = column_stats(texts)
    h = R2(R1(np.concatenate([f, stats])))
    return softmax(ROLE_W @ h), dict(zip(R2.names, h)), distinct, rows, stats


# ---- slots --------------------------------------------------------------
# Two attention heads point at columns. Each also has a "none" option.
# Scores: a date beats a place or text, which beat a number. Among numbers
# a scale comes first, and a number only counts if there is another one
# left over to be the measure. Earlier columns win ties.
SHARP = 10.0
MULTI = Layer(["numbers"])
MULTI.at_least("multi", {"numbers": 1}, 2)
MULTI.freeze()
SLOT1 = Layer(["date", "geo", "text", "number", "scale", "multi"])
SLOT1.unit("pass", {"date": 4, "geo": 2.5, "text": 2.5, "number": 0.5, "scale": 1})
SLOT1.unit("number_with_company", {"number": 0.5, "multi": 0.5}, -0.5)
SLOT1.freeze()
NONE_DIMENSION, NONE_SERIES, POSITION = 0.75, 1.0, 0.2


def slots(roles):
    """roles: one dict of layer-2 role activations per column.
    Returns attention over columns + none for the dimension and for the
    series, and the measure weight of each column."""
    n = len(roles)
    m = MULTI(np.array([sum(c["number"] for c in roles)]))
    multi = m[0] - m[1]
    position = POSITION * np.arange(n) / max(n, 1)
    s = np.array([SLOT1(np.array([c["date"], c["geo"], c["text"], c["number"], c["scale"], multi])).sum()
                  for c in roles]) - position
    dim = softmax(SHARP * np.append(s, NONE_DIMENSION))
    s2 = np.array([2 * (c["text"] + c["geo"]) + c["few"] for c in roles]) - 3 * dim[:n] - position
    series = softmax(SHARP * np.append(s2, NONE_SERIES))
    measures = np.maximum(np.array([c["number"] for c in roles]) - dim[:n], 0)
    return dim, series, measures


# ---- judging ------------------------------------------------------------
N, DT, Y, TX, GEO = "number", "date", "year", "text", "geo"
JUDGED_CELLS = [
    ("1234", N), ("3.5", N), ("-12", N), ("1,204", N), ("1,204,500.25", N), ("12%", N), ("$40", N),
    ("0", N), ("007", N), ("+5", N), (".5", N), ("5-", TX), ("1e-5", TX),
    ("2024", Y), ("1999", Y), ("2100", N), ("1850", N), ("20245", N), ("2024.5", N),
    ("2024-03-05", DT), ("2024/03/05", DT), ("05.03.2024", DT), ("3/5/2024", DT), ("3/5/24", DT),
    ("2024-03", DT), ("2024-Q1", DT), ("Q3 2024", DT), ("Mar 2024", DT), ("March 5, 2024", DT),
    ("5 Mar 2024", DT), ("2024-03-05T10:00:00Z", DT), ("2024-03-05 10:00", DT), ("1 Sept 1999", DT),
    ("north", TX), ("Q1", TX), ("March", TX), ("18-24", TX), ("65+", TX), ("ORD-1007", TX),
    ("ORD-2024", TX), ("2024 plan", TX), ("v1.2.3", TX), ("A-12", TX), ("10:30", TX), ("n/a", TX),
    ("1/2", TX), ("555-123-4567", TX), ("12 kg", TX), ("-", TX), ("#REF!", TX), ("Šiauliai", TX),
    ("France", GEO), ("united states", GEO), ("LT", GEO), ("New York", GEO), ("Texas", GEO),
    ("Europe", TX), ("Springfield", TX),
]

JUDGED_COLUMNS = [
    ("months", ["2025-01", "2025-02", "2025-03", "2025-04"], "date"),
    ("years", ["2021", "2022", "2023"], "date"),
    ("years with a gap in the data", ["2021", "2022", "", "2024"], "date"),
    ("quarters", ["Q1 2024", "Q2 2024", "Q3 2024"], "date"),
    ("revenue", ["120", "95", "143", "88", "101"], "measure"),
    ("money with separators", ["1,204", "2,950", "310", "640"], "measure"),
    ("decimals", ["3.2", "4.75", "9.1", "0.4", "2.25"], "measure"),
    ("two values only", ["120", "95"], "measure"),
    ("three totals that rise evenly", ["120", "132", "144"], "measure"),
    ("a 1-5 scale, one row each", ["1", "2", "3", "4", "5"], "dimension"),
    ("values that look like years", ["1950", "2010", "2040"], "date"),
    ("ratings, raw", list("3451245533214455"), "dimension"),
    ("doses", [str(d) for d in range(5, 105, 5)], "dimension"),
    ("store numbers", [str(1001 + i) for i in range(15)], "dimension"),
    ("ages with one missing", [str(a) for a in range(18, 71) if a != 40], "dimension"),
    ("regions", ["North", "South", "East", "West"], "dimension"),
    ("age bands", ["0-17", "18-24", "25-34", "65+"], "dimension"),
    ("month names", ["Jan", "Feb", "Mar", "Apr"], "dimension"),
    ("order references", ["ORD-1007", "ORD-1008", "ORD-1015"], "dimension"),
    ("numbers with a few n/a", ["12", "15", "n/a", "19", "22", "8", "31", "17", "40", "5"], "measure"),
    ("numbers, a third missing as text", ["12", "n/a", "n/a", "19", "22", "-"], "dimension"),
    ("countries", ["France", "Germany", "Lithuania", "Spain"], "geo"),
    ("country codes", ["LT", "LV", "EE", "PL", "DE"], "geo"),
    ("states", ["Texas", "Ohio", "New York", "Utah"], "geo"),
    ("cities, not in the lexicon", ["Vilnius", "Kaunas", "Riga"], "dimension"),
    ("two-letter words, half are codes", ["IT", "HR", "QA", "PR", "OK", "UX"], "dimension"),
    ("empty", ["", ""], "dimension"),
]


def cell_class(v):
    """The single class of a cell vector, for judging."""
    if v[0] < 0.5:
        return "empty"
    return GEO if v[4] > 0.5 else DT if v[2] > 0.5 else Y if v[3] > 0.5 else N if v[1] > 0.5 else TX


def main():
    print("== judged cells ==")
    wrong = 0
    for text, label in JUDGED_CELLS:
        got = cell_class(encode_cell(text))
        wrong += got != label
        if got != label:
            print(f"  {text!r:24} -> {got}  <-- MISMATCH, judged {label}")
    print(f"cells: {len(JUDGED_CELLS) - wrong}/{len(JUDGED_CELLS)} agree\n")

    print("== judged columns ==")
    wrong = 0
    for desc, texts, label in JUDGED_COLUMNS:
        cells = np.array([encode_cell(t) for t in texts])
        p = column_role(cells, texts)[0]
        got = ROLES[int(p.argmax())]
        wrong += got != label
        print(f"{desc:36s} {got:10s} {p.max():.2f}" + ("" if got == label else f"  <-- MISMATCH, judged {label}"))
    print(f"columns: {len(JUDGED_COLUMNS) - wrong}/{len(JUDGED_COLUMNS)} agree")


if __name__ == "__main__":
    main()
