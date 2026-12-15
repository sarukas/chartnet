"""Hand-wired type network: from the raw text of a table to the inputs
of the chart network, in one forward pass.

Nothing here parses a date or a number. The network reads characters:

    cell encoder    characters -> embedding -> convolution -> pooling -> MLP
                    one vector per cell: nonempty, number, date, year, geo,
                    digit, word; and a fingerprint of the cell's text
    orientation     are the records in rows (tall) or in columns (wide)?
    header          is the first row a header?
    distinct        an attention layer compares the fingerprints of a
                    column and counts the values not seen before
    column roles    measure | dimension | date | geo, per column
    relations       how each other dimension lies to the chosen one:
                    crossed with it, or a parent level of it
    slots           attention over the columns: which one is the dimension,
                    which ones colour and facet, which ones are measures

The header decision is a soft mask on the first row. The orientation
decision blends the readings of the table as it lies and turned.

Every weight is set by hand, except the fingerprint tables, which are
fixed random numbers. Code does two things that are not network: it
turns characters into indices, and it looks a cell up in the place table.
Number values, the spacing of a column and the smoothness of a measure
come from a recurrent number reader and a neighbour attention.

Run this file to judge the cell encoder, the column roles, the distinct
count, the number reader, spacing, smoothness, the place memory and the
date order.
"""
import itertools
import json
import pathlib

import numpy as np

import vocab
from layers import Layer, merge, r, read_out, softmax
from limits import MAX_COLOURS, MAX_FACET_COLUMNS, MAX_FACET_ROWS, OWN_NAMES

G = 6.0   # output gain, as in chart_net


# ---- cell encoder -------------------------------------------------------
# Character embedding: one row per ASCII code, one column per channel.
# Row 0 stands for every character outside ASCII and counts as a letter.
# A letter is on in the "letter" channel and in the channel of its own
# name, whatever its case; the digits 0-4 and 9 have channels of their own.
LETTERS = "abcdefghijklmnopqrstuvwxyz"
DIGIT_NAMES = {"0": "zero", "1": "one", "2": "two", "3": "three", "4": "four", "9": "nine"}
CHANNELS = ["digit", "letter", "dash", "slash", "dot", "colon", "comma", "space", "other", "plus",
            *DIGIT_NAMES.values(), *LETTERS, "value", "open"]     # value: what a digit is worth, 0 to 9; open: a bracket opens
CH = {c: i for i, c in enumerate(CHANNELS)}
SIGNS = {"-": "dash", "/": "slash", ".": "dot", ":": "colon", ",": "comma", " ": "space", "+": "plus"}
CHAR_EMB = np.zeros((128, len(CHANNELS)))
for code in range(1, 128):
    ch = chr(code)
    cls = "digit" if ch.isdigit() else "letter" if ch.isalpha() else SIGNS.get(ch, "other")
    CHAR_EMB[code, CH[cls]] = 1
    if ch in DIGIT_NAMES:
        CHAR_EMB[code, CH[DIGIT_NAMES[ch]]] = 1
    if ch.isdigit():
        CHAR_EMB[code, CH["value"]] = int(ch)
    if ch.lower() in LETTERS:
        CHAR_EMB[code, CH[ch.lower()]] = 1
CHAR_EMB[0, CH["letter"]] = 1
CHAR_EMB[ord("("), CH["open"]] = CHAR_EMB[ord("["), CH["open"]] = 1

# Convolution over the character sequence. A filter looks at 11 positions:
# the one before a spot, and ten from it on. ReLU, then summed over the cell.
TAPS = 11
FILTERS, FILTER_BIAS, FILTER_OUT = [], [], []


def conv_filter(out, taps, bias):
    """taps: {position: {channel: weight}}, position 0 being the one before."""
    w = np.zeros((TAPS, len(CHANNELS)))
    for pos, channels in taps.items():
        for c, v in channels.items():
            w[pos, CH[c]] = v
    FILTERS.append(w)
    FILTER_BIAS.append(bias)
    FILTER_OUT.append(out)


DIGIT, NO_DIGIT, NO_ALNUM = {"digit": 1}, {"digit": -1}, {"digit": -1, "letter": -1}
# a run of digits starts here; the sum over the cell is the number of digit groups
conv_filter("groups", {0: NO_DIGIT, 1: DIGIT}, 0)
# a year: 19dd or 20dd, with no digit before or after
for a, b in (("one", "nine"), ("two", "zero")):
    conv_filter("years", {0: NO_DIGIT, 1: {a: 1}, 2: {b: 1}, 3: DIGIT, 4: DIGIT, 5: NO_DIGIT}, -3)
# a year of 1500 to 1899: a 1, a digit worth 5 or more, two more digits. Such
# a year only counts inside a full date (1854-04-01): alone it may be any number.
# The three digits must all be there, so they weigh 10 each against a value of at most 9.
conv_filter("old_years", {0: {"digit": -10}, 1: {"one": 10}, 2: {"value": 1}, 3: {"digit": 10}, 4: {"digit": 10},
                          5: {"digit": -10}}, -34)
# a number written to four decimals or more, as a position is and a price is not   48.8566
conv_filter("fine", {1: {"dot": 1}, 2: DIGIT, 3: DIGIT, 4: DIGIT, 5: DIGIT}, -4)
# A date that no calendar has: after a year, a month above 12, or a day above 31.   2024-13-05  2024-02-45
YEAR4 = {i: {"digit": 200} for i in (1, 2, 3, 4)}
conv_filter("bad_date", {**YEAR4, 5: {"dash": 200, "slash": 200, "dot": 200}, 6: {"value": 10, "digit": 200},
                         7: {"value": 1, "digit": 200}, 8: {"dash": 200, "slash": 200, "dot": 200}}, -1612)
conv_filter("bad_date", {**YEAR4, 5: {"dash": 200, "slash": 200, "dot": 200}, 6: {"digit": 200}, 7: {"digit": 200},
                         8: {"dash": 200, "slash": 200, "dot": 200}, 9: {"value": 10, "digit": 200},
                         10: {"value": 1, "digit": 200}}, -2031)
# a sign after a digit: 65+ and 18-24 are not numbers, +5 and -12 are
conv_filter("late_sign", {1: DIGIT, 2: {"dash": 1, "plus": 1}}, -1)
# a minus that opens a number: -12, but not 18-24 or 2024-03
conv_filter("lead_minus", {0: NO_ALNUM, 1: {"dash": 1}, 2: DIGIT}, -1)
# Which part of 3/5/2024 is the day? A part above 12 cannot be a month. Two
# digits worth 13 or more, as the first part of the cell or as the second.
START = {c: -200 for c in CHANNELS[:10]}           # nothing before: the padding has no class
TENS, UNITS, MUST, SEP = {"value": 10, "digit": 200}, {"value": 1, "digit": 200}, {"digit": 200}, \
    {"slash": 200, "dot": 200, "dash": 200}
NO_MORE = {"digit": -200}
conv_filter("first_big", {0: START, 1: TENS, 2: UNITS, 3: NO_MORE}, -412)
conv_filter("second_big", {0: START, 1: MUST, 2: SEP, 3: TENS, 4: UNITS, 5: NO_MORE}, -812)
conv_filter("second_big", {0: START, 1: MUST, 2: MUST, 3: SEP, 4: TENS, 5: UNITS, 6: NO_MORE}, -1012)
# one filter per month and quarter word, as a whole word:  mar  march  q1
for word in vocab.MONTHS + vocab.QUARTERS:
    taps = {i + 1: {DIGIT_NAMES.get(ch, ch): 1} for i, ch in enumerate(word)}
    taps[0], taps[len(word) + 1] = NO_ALNUM, NO_ALNUM
    conv_filter("period_word", taps, -(len(word) - 1))
# the cell opens with a 1: with ten or thirteen digits and nothing else, a timestamp
conv_filter("lead_one", {0: START, 1: {"one": 1}}, 0)
# the cell opens with a zero and goes on with a digit: a code, since no quantity is written so   01  01001  007
conv_filter("lead_zero", {0: START, 1: {"zero": 1}, 2: DIGIT}, -1)
# digits that open a bracket are a note, not part of the name:  Europe (31)
conv_filter("bracketed", {1: {"open": 1}, 2: DIGIT}, -1)
FILTERS, FILTER_BIAS = np.array(FILTERS), np.array(FILTER_BIAS)
CONV_OUT = ["groups", "years", "old_years", "late_sign", "period_word", "lead_minus", "first_big", "second_big", "lead_one",
            "bracketed", "bad_date", "fine", "lead_zero"]
CONV_POOL = np.array([[out == name for out in FILTER_OUT] for name in CONV_OUT], dtype=float)


# Fingerprint: a vector that is the same for the same text and, in practice,
# different for different text. Each character adds the product of a random
# vector for the character and one for its position. Not hand-picked: fixed
# random numbers, used only to compare cells.
FP_DIM, FP_POSITIONS = 16, 64
_rng = np.random.default_rng(2026)
FP_CHAR = _rng.standard_normal((256, FP_DIM))
FP_POS = _rng.standard_normal((FP_POSITIONS, FP_DIM))

# A second fingerprint that does not see case: it uses the row of the small
# letter for a capital. "FRANCE" and "France" get the same one.
FOLD = np.array([ord(chr(c).lower()) if c < 128 else c for c in range(256)])


def fingerprint(text, fold=False):
    if not text:
        return np.zeros(FP_DIM)
    codes = np.array([ord(c) if ord(c) < 128 else 128 + ord(c) % 128 for c in text])
    if fold:
        codes = FOLD[codes]
    return (FP_CHAR[codes] * FP_POS[np.arange(len(codes)) % FP_POSITIONS]).sum(axis=0)


# Place memory: the folded fingerprint of every country, country code and
# US state. A cell attends to it with the equality score that counts
# distinct values: relu(1 - squared distance), 1 for the same text and 0
# for any other. The sum is the place bit.
PLACE_MEMORY = np.array([fingerprint(p, fold=True) for p in sorted(set(vocab.PLACE_NAMES))])
# The codes are kept as written, in capitals, and met with the fingerprint
# that sees case: "OK" is Oklahoma, "ok" is a word.
CODE_MEMORY = np.array([fingerprint(p) for p in sorted(set(vocab.PLACE_CODES))])
CODE_SQ = (CODE_MEMORY ** 2).sum(axis=1)


PLACE_SQ = (PLACE_MEMORY ** 2).sum(axis=1)


def place_bit(text, fp=None):
    fp = fingerprint(text, fold=True) if fp is None else fp
    as_written = fingerprint(text)
    name = np.maximum(1 - (PLACE_SQ + fp @ fp - 2 * PLACE_MEMORY @ fp), 0).sum()
    code = np.maximum(1 - (CODE_SQ + as_written @ as_written - 2 * CODE_MEMORY @ as_written), 0).sum()
    return float(name + code)


# What the cell MLP reads: the pooled channels, the pooled filters, the place bit.
POOLED = CHANNELS[:10] + CONV_OUT + ["place"]
COUNTS = {c: 1.0 for c in CHANNELS[:10]}
NON_DIGITS = {c: 1.0 for c in CHANNELS[1:10]}

C1 = Layer(POOLED)                                 # layer 1: "at least k" detectors
C1.at_least("any", COUNTS, 1)
C1.unit("length", COUNTS)                         # how many characters the cell has
C1.at_least("digit", {"digit": 1}, 1)
C1.at_least("non_digit", NON_DIGITS, 1)
C1.at_least("letter", {"letter": 1}, 1)
C1.at_least("letters3", {"letter": 1}, 3)
C1.at_least("dashes2", {"dash": 1}, 2)
C1.at_least("slash", {"slash": 1}, 1)
C1.at_least("slashes2", {"slash": 1}, 2)
C1.at_least("slashes3", {"slash": 1}, 3)
C1.at_least("dot", {"dot": 1}, 1)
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
C1.at_least("old_year", {"old_years": 1}, 1)
C1.at_least("bad_date", {"bad_date": 1}, 1)
C1.at_least("fine", {"fine": 1}, 1)
C1.at_least("lead_zero", {"lead_zero": 1}, 1)
C1.at_least("period_word", {"period_word": 1}, 1)
C1.at_least("place", {"place": 1}, 1)
C1.at_least("lead_minus", {"lead_minus": 1}, 1)
C1.at_least("first_big", {"first_big": 1}, 1)
C1.at_least("second_big", {"second_big": 1}, 1)
C1.at_least("lead_one", {"lead_one": 1}, 1)
C1.at_least("free_groups", {"groups": 1, "bracketed": -1}, 1)   # a group of digits that stands outside brackets
for k in (10, 11, 13, 14, 16, 17, 19, 20):
    C1.at_least(f"digits{k}", {"digit": 1}, k)
C1.freeze()

C2 = Layer(C1.names)                               # layer 2: AND gates
C2.unit("nonempty", r("any"))
C2.unit("length", {"length": 1})
# number: digits, and nothing that a plain number does not have      1,204.50  -3  12%
C2.unit("number", merge(r("digit"), r("letter", -1), r("slash", -1), r("colon", -1), r("dashes2", -1),
                        r("dots2", -1), r("loose_groups2", -1), r("space", -1), r("others2", -1),
                        r("late_sign", -1)))
# date A: a year, a date separator, a second group of digits         2024-03-05  5.3.2024  2024-Q1
C2.unit("date_a", merge(r("year"), r("date_sep"), r("groups2"), r("letters3", -1), r("bad_date", -1)), -2)
# date B: a year and a month or quarter word                         Mar 2024  Q1 2024
C2.unit("date_b", merge(r("year"), r("period_word")), -1)
# the same two with a year before 1900                               1854-04-01  Mar 1854
C2.unit("date_a_old", merge(r("old_year"), r("date_sep"), r("groups2"), r("letters3", -1), r("bad_date", -1)), -2)
C2.unit("date_b_old", merge(r("old_year"), r("period_word")), -1)
# date C: three groups of digits around two slashes                  3/5/24
C2.unit("date_c", merge(r("slashes2"), r("groups3"), r("letter", -1), r("slashes3", -1), r("groups4", -1)), -1)
# year: a year and nothing else                                      2024
C2.unit("year", merge(r("year"), r("groups2", -1), r("non_digit", -1)))
# a candidate year: 1500 to 1899 and nothing else. Alone it may be any number;
# whether a column of them is a time axis is read from the column.       1565
C2.unit("old", merge(r("old_year"), r("groups2", -1), r("non_digit", -1)))
C2.unit("geo", r("place"))
C2.unit("digit", r("free_groups"))                 # a label with a digit or a month in it;  not  Europe (31)
C2.unit("word", r("period_word"))                  # carries an order of its own: 18-24, Jan
C2.unit("minus", r("lead_minus"))
C2.unit("fine", r("fine"))                         # four decimals or more
C2.unit("led", r("lead_zero"))                     # opens with a zero and a digit
C2.unit("fraction", r("dot"))                      # a number with a decimal point is no count
C2.unit("day_first", r("first_big"))               # 25/3/2024: the first part is no month
C2.unit("month_first", r("second_big"))            # 3/25/2024
C2.unit("slashed", r("slashes2"))
# Seconds or milliseconds since 1970, as databases and JSON write a date: ten
# or thirteen digits that open with a 1, which is 2001 to 2033.   1136073600000
C2.unit("epoch_s", merge(r("digits10"), r("lead_one"), r("digits11", -1), r("non_digit", -1)), -1)
C2.unit("epoch_ms", merge(r("digits13"), r("lead_one"), r("digits14", -1), r("non_digit", -1)), -1)
# and the same in microseconds and nanoseconds, as data frames write it   1754006400000000
C2.unit("epoch_us", merge(r("digits16"), r("lead_one"), r("digits17", -1), r("non_digit", -1)), -1)
C2.unit("epoch_ns", merge(r("digits19"), r("lead_one"), r("digits20", -1), r("non_digit", -1)), -1)
C2.freeze()

C3 = Layer(C2.names)                               # layer 3: OR of the dates, clamped to 1
for name in ["nonempty", "length", "year", "old", "fine", "led", "geo", "digit", "word", "day_first", "month_first", "slashed", "epoch_s", "epoch_ms", "epoch_us",
             "epoch_ns"]:
    C3.unit(name, {name: 1})
C3.unit("number", {"number": 1, "epoch_s": -1, "epoch_ms": -1, "epoch_us": -1, "epoch_ns": -1})     # a timestamp is a date, not a number
C3.unit("whole", {"number": 1, "fraction": -1, "epoch_s": -1, "epoch_ms": -1, "epoch_us": -1, "epoch_ns": -1})
C3.unit("negative", {"number": 1, "minus": 1}, -1)  # a number below zero: no slice of a pie
DATES = {"date_a": 1, "date_b": 1, "date_a_old": 1, "date_b_old": 1, "date_c": 1, "epoch_s": 1, "epoch_ms": 1, "epoch_us": 1, "epoch_ns": 1}
C3.unit("date+", DATES)
C3.unit("date-", DATES, -1)
C3.freeze()
CELL_OUT = ["nonempty", "number", "date", "year", "geo", "digit", "word", "negative",
            "day_first", "month_first", "slashed", "whole", "epoch_s", "epoch_ms", "epoch_us", "epoch_ns", "old", "fine", "led", "length"]
C4 = read_out(C3, [{"nonempty": 1}, {"number": 1}, r("date"), {"year": 1}, {"geo": 1},
                   {"digit": 1}, {"word": 1}, {"negative": 1},
                   {"day_first": 1}, {"month_first": 1}, {"slashed": 1}, {"whole": 1},
                   {"epoch_s": 1}, {"epoch_ms": 1}, {"epoch_us": 1}, {"epoch_ns": 1}, {"old": 1}, {"fine": 1}, {"led": 1}, {"length": 1}])                          # layer 4: linear


def encode_cell(text):
    """Runs the cell encoder on one cell.
    Returns the 11 values of CELL_OUT and the fingerprint."""
    text = text.strip()
    codes = [ord(c) if ord(c) < 128 else 0 for c in text]
    x = np.zeros((len(codes) + TAPS, len(CHANNELS)))          # zero padding: 1 before, 10 after
    x[1:1 + len(codes)] = CHAR_EMB[codes]
    if codes:                                                 # every window of the cell at once
        windows = np.stack([x[t:t + TAPS] for t in range(len(codes))])
        conv = np.maximum(np.tensordot(windows, FILTERS, axes=([1, 2], [1, 2])) + FILTER_BIAS, 0).sum(axis=0)
    else:
        conv = np.zeros(len(FILTERS))
    # The fingerprint for comparing cells does not see case or runs of spaces: North, north and NORTH are one value.
    one = " ".join(text.split())
    fp = fingerprint(one, fold=True)
    pooled = np.concatenate([x.sum(axis=0)[:10], CONV_POOL @ conv, [place_bit(text, fp if one == text else None)]])
    return C4 @ C3(C2(C1(pooled))), fp


def encode(grid):
    """Encodes a rectangle of text. Returns cell vectors [rows, columns, 11]
    and fingerprints [rows, columns, FP_DIM]. A text that occurs again is
    not encoded again."""
    done = {}
    for row in grid:
        for t in row:
            if t not in done:
                done[t] = encode_cell(t)
    out = [[done[t] for t in row] for row in grid]
    return (np.array([[c[0] for c in row] for row in out]),
            np.array([[c[1] for c in row] for row in out]))


def pool(cells, weights=None):
    """Weighted mean of the cell vectors of a line. The weight of a cell is
    its nonempty value, times `weights` if given.
    Returns (total weight, the fractions of the other cell outputs)."""
    if len(cells) == 0:
        return 0.0, np.zeros(len(CELL_OUT) - 1)
    w = cells[:, 0] if weights is None else cells[:, 0] * weights
    total = w.sum()
    return total, (w @ cells[:, 1:]) / max(total, 1.0)


# ---- distinct values: equality attention --------------------------------
MAX_ROWS = 4000    # the comparison is quadratic; longer columns are cut here


def count_distinct(fp, weights):
    """Counts the distinct fingerprints of a line.

    Every cell attends to the cells before it. The attention score is
    relu(1 - squared distance): 1 for the same text, 0 for any other. A cell
    that finds no earlier match is a first occurrence, and the weighted sum
    of first occurrences is the number of distinct values."""
    fp, weights = fp[:MAX_ROWS], weights[:MAX_ROWS]
    # Rows with the same fingerprint have the same row of attention, so the
    # scores are worked out once per different fingerprint.
    kinds, kind = np.unique(fp, axis=0, return_inverse=True)
    kind = kind.reshape(-1)
    sq = (kinds * kinds).sum(axis=1)
    match = np.maximum(1 - (sq[:, None] + sq[None, :] - 2 * kinds @ kinds.T), 0)
    own = np.diagonal(match)
    if match.sum() - own.sum() > 1e-9:                    # two different texts match in part: every pair of cells counts
        seen_before = np.tril(match[kind][:, kind], -1) @ weights
    else:                                                 # nearly always: a fingerprint matches only itself
        order = np.argsort(kind, kind="stable")           # the cells of one fingerprint side by side, in file order
        earlier = np.cumsum(weights[order]) - weights[order]
        first = np.concatenate([[0], np.flatnonzero(np.diff(kind[order])) + 1])     # where each fingerprint starts
        earlier -= np.repeat(earlier[first], np.diff(np.concatenate([first, [len(order)]])))
        seen_before = np.zeros(len(fp))
        seen_before[order] = own[kind[order]] * earlier
    return float(weights @ np.maximum(1 - seen_before, 0))


# ---- number reader and smoothness -----------------------------------------
def read_number(text):
    """Reads the value of a number with a gated recurrent cell, one
    character at a time. Its state is the whole part, the fraction, the
    worth of the next fraction digit, and whether the point has passed:

        whole    <- whole * 10 + digit      while the point has not passed
        worth    <- worth / 10              for each digit after the point
        fraction <- fraction + digit * worth

    Anything that is not a digit or a point leaves the state alone, so the
    comma in 1,204 is skipped. The sign comes from the cell encoder."""
    whole = fraction = after = 0.0
    worth = 1.0
    for ch in text.strip():
        e = CHAR_EMB[ord(ch) if ord(ch) < 128 else 0]
        value, digit, dot = e[CH["value"]], e[CH["digit"]], e[CH["dot"]]
        whole = whole * (1 + 9 * digit * (1 - after)) + value * (1 - after)
        worth = worth * (1 - 0.9 * digit * after)
        fraction = fraction + value * after * worth
        after = max(after, dot)
    return whole + fraction


def number_value(text):
    """The value of one cell, or None if the cell encoder does not call it
    a number. The spec writer takes its numbers from here, so the data in
    a chart is what the network read."""
    cell, _ = encode_cell(text)
    if cell[CELL_OUT.index("number")] < 0.5:
        return None
    return read_number(text) * (1 - 2 * round(cell[CELL_OUT.index("negative")]))


def epoch_seconds(text):
    """Seconds since 1970 if the cell encoder calls the cell a timestamp,
    else None. The number reader reads the digits; the cell encoder says
    whether they count seconds, or thousandths, millionths or billionths."""
    cell, _ = encode_cell(text)
    stamp = cell[CELL_OUT.index("epoch_s"):CELL_OUT.index("epoch_s") + 4]
    unit = stamp @ np.array([1, 1e-3, 1e-6, 1e-9])
    return read_number(text) * unit if stamp.sum() > 0.5 else None


def read_values(grid, cells):
    """The value of every cell: zero unless the cell encoder calls it a
    number, negative if it found a leading minus."""
    v = np.array([[read_number(t) for t in row] for row in grid])
    return v * cells[:, :, CELL_OUT.index("number")] * (1 - 2 * cells[:, :, CELL_OUT.index("negative")])


NEXT_SHARP = 1e5


def layer_norm(v, w):
    """Mean 0 and spread 1 over the rows that count."""
    n = max(w.sum(), 1.0)
    centred = v - (w @ v) / n
    return centred / np.sqrt(max((w @ centred ** 2) / n, 1e-12))


def next_neighbour(zx, w):
    """Neighbour attention: every row attends to the row with the next
    larger value. Rows with a smaller or equal value are masked, and so
    are rows that do not count. Returns the attention and, per row,
    whether there is a larger value at all. This puts the rows in order
    without sorting them."""
    gap = zx[None, :] - zx[:, None]                     # how far row j lies to the right of row i
    valid = (gap > 1e-9) & (w[None, :] > 0.5)
    has_next = valid.any(axis=1)
    score = np.where(valid, -NEXT_SHARP * gap, -np.inf)
    score[~has_next] = 0.0
    score -= score.max(axis=1, keepdims=True)
    attention = np.exp(score)
    return attention / attention.sum(axis=1, keepdims=True), has_next


def mean_per_value(zx, y, w):
    """Equality attention on x: every row takes the mean y of the rows with its x."""
    same = np.abs(zx[None, :] - zx[:, None]) <= 1e-9
    return (same @ (w * y)) / np.maximum(same @ w, 1.0)


def roughness(x, y, weights):
    """How far y jumps between neighbouring values of x.

    Both columns are layer-normalised, so units do not matter. Rows with
    the same x attend to each other and take the mean of their y, so that
    many rows per value are read as the curve of their means. Then every
    row attends to the row with the next larger x, and the jump is the
    distance between its y and the y it attends to. The result is the
    mean jump. A curve of 40 points gives about 0.1, 12 points on a
    straight line 0.3, an unrelated cloud 1.1."""
    x, y, w = x[:MAX_ROWS], y[:MAX_ROWS], weights[:MAX_ROWS]
    if w.sum() < 3:
        return 0.0
    zx = layer_norm(x, w)
    zy = layer_norm(mean_per_value(zx, y, w), w)
    attention, has_next = next_neighbour(zx, w)
    jump = np.abs(zy - attention @ zy)
    counted = w * has_next
    return float(counted @ jump / max(counted.sum(), 1.0))


EVEN_K = 10.0     # a step that is 10% off the smallest step no longer counts as even


def even_spacing(x, weights):
    """How evenly the values of a column are spaced: 1 for 5, 10, 15, 20.

    Every row attends to the row with the next larger value, and its step
    is the distance to it. The steps are divided by the smallest step
    (a min-pool over the column), and a step counts as even if that
    ratio is 1: relu(1 - 10 |ratio - 1|). The result is the share of even
    steps. A scale with a few values missing still scores high; a measure
    scores near 0."""
    x, w = x[:MAX_ROWS], weights[:MAX_ROWS]
    if w.sum() < 2:
        return 0.0
    zx = layer_norm(x, w)
    attention, has_next = next_neighbour(zx, w)
    counted = w * has_next
    if counted.sum() < 1:
        return 0.0
    step = attention @ zx - zx
    smallest = step[counted > 0.5].min()
    even = np.maximum(1 - EVEN_K * np.abs(step / smallest - 1), 0)
    return float(counted @ even / counted.sum())


# A cloud: the measure jumps between neighbours.
ROUGH_AT = 0.38
CLOUD1 = Layer(["rough"])   # a measure that jumps between neighbours is a cloud, not a curve
CLOUD1.ramp("rough", {"rough": 1}, ROUGH_AT, 8.0)     # 0.32 is still a curve, 0.44 a cloud
CLOUD1.freeze()


def jumps(rough):
    on, off = CLOUD1(np.array([rough]))
    return on - off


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
PURE = Layer(PURITY.names)   # a column is pure if its cells are of one kind and there are enough of them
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
HEAD2 = Layer(HEAD1.names)   # evidence against a header: the first line reads like the lines below it
HEAD2.unit("against", {"number_over_numbers": 1, "year_over_others": -1, "date_over_dates": 1})
HEAD2.freeze()
ROWS2 = Layer(["rows"])   # a table needs two rows to have a header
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
# Inputs per column: the pooled cell fractions, the distinct count from the
# attention layer, and how evenly the values are spaced.
# Years by the column. A cell of four digits between 1500 and 1899 may be a
# year or any number. A column of them is a time axis if its values lie
# on an even grid: every year, every fifth, every decade. Prices of 1,200
# to 1,900 do not.
YEARS1 = Layer(["years", "grid"])
YEARS1.ramp("mostly", {"years": 1}, 0.85, 20.0)
YEARS1.ramp("grid", {"grid": 1}, 0.85, 20.0)
YEARS1.freeze()
YEARS2 = Layer(YEARS1.names)   # a column of years before 1900: mostly years and evenly spaced
YEARS2.unit("old_dates", merge(r("mostly"), r("grid")), -1)
YEARS2.freeze()
COLUMN_IN = ["number", "date", "year", "geo", "distinct", "grid", "old_dates", "length"]
LONG = 28.0                # characters in the average cell of a column of sentences
SHARE, K = 0.85, 20.0      # "nearly all cells": the ramp runs from 0.825 to 0.875
R1 = Layer(COLUMN_IN)   # the role of a column, layer 1: shares of numbers, dates and places, and how many distinct values
R1.ramp("numbers", {"number": 1}, SHARE, K)
R1.ramp("dates", {"date": 1, "year": 1, "old_dates": 1}, SHARE, K)
R1.ramp("places", {"geo": 1}, SHARE, K)
R1.ramp("grid", {"grid": 1}, SHARE, K)                       # evenly spaced values
R1.at_least("five", {"distinct": 1}, 5)
R1.at_least("four", {"distinct": 1}, 4)
R1.at_least("several", {"distinct": 1}, 2)
R1.at_least("many", {"distinct": 1}, 11)
R1.ramp("growing", {"distinct": 1}, 10, 1 / 20)              # distinct / 20, up to 1
R1.ramp("too_many", {"distinct": 1}, 40, 1 / 40)             # falls back to 0 from 20 to 60 values
# Long cells: names and categories average under 20 characters, notes,
# descriptions and links over 30. The ramp runs from 24 to 32.
R1.ramp("long", {"length": 1}, LONG, 1 / 8)
R1.freeze()
R2 = Layer(R1.names)   # the role of a column, layer 2: date, place, text, number, or a number that is a scale
R2.unit("date", r("dates"))
R2.unit("geo", merge(r("places"), r("dates", -1)))
R2.unit("number", merge(r("numbers"), r("dates", -1)))
# a scale: numbers on an even grid of 5 or more values act as a dimension   1..5, 5/10/15.., 18..70
# (with fewer, three totals that happen to rise evenly would pass for one)
R2.unit("scale", merge(r("numbers"), r("dates", -1), r("grid"), r("five")), -2)
R2.unit("text", merge(r("numbers", -1), r("dates", -1), r("places", -1)), 1)
# Prose: text whose cells are sentences, not names. A note, a description,
# a link. It says something about a row and is read on the point; it is a
# poor axis, and no colour and no panel. It takes the axis only where no
# column of names does.
R2.unit("prose", merge(r("long"), r("numbers", -1), r("dates", -1), r("places", -1)))
R2.unit("few", merge(r("several"), r("many", -1)))           # 2 to 10 values: good for colour
# Dates of fewer than 4 values are no time axis: two harvest years are a
# comparison, and stand to the other columns as names do.
R2.unit("date_label", merge(r("dates"), r("four", -1)))
# Among several date columns the one with most values is the time axis: the date, not its year.
R2.unit("long_date", merge(r("dates"), r("growing")), -1)
# detail: text or a place with many values, peaking at 20. The finest level
# of a hierarchy has the most values; an identifier has too many.
R2.unit("detail", merge(r("growing"), r("too_many", -1), r("numbers", -1), r("dates", -2)))
R2.unit("wide", merge(r("numbers"), r("many"), r("dates", -1)), -1)    # numbers of 11 values or more: enough to be measured
R2.freeze()
ROLES = ["measure", "dimension", "date", "geo"]
ROLE_W = read_out(R2, [{"number": G, "scale": -G}, {"text": G, "scale": G}, {"date": G}, {"geo": G}])


# Day first or month first, for a column of dates such as 3/5/2024. A part
# above 12 anywhere in the column settles it. With no such part, slashes
# mean month first, and dots or dashes day first.
ORDER1 = Layer(["day_first", "month_first", "slashed"])
ORDER1.ramp("day", {"day_first": 1}, 0.02, 25.0)
ORDER1.ramp("month", {"month_first": 1}, 0.02, 25.0)
ORDER1.ramp("slashed", {"slashed": 1}, 0.5, 20.0)
ORDER1.freeze()
DATE_ORDER = ["month first", "day first"]
ORDER_W = read_out(ORDER1, [{}, merge(r("day", 2 * G), r("month", -2 * G), r("slashed", -G))])
ORDER_B = np.array([0.0, G / 2])


def column_role(cells, fp, weights, grid):
    """Returns (role probabilities, layer-2 activations by name, rows, distinct,
    share of ordered labels, share of negative numbers, date order
    probabilities) for one column, given a weight per row."""
    rows, f = pool(cells, weights)
    distinct = count_distinct(fp, cells[:, 0] * weights)
    old_dates = YEARS2(YEARS1(np.array([f[1] + f[2] + f[CELL_OUT.index("old") - 1], grid])))[0]
    h = R2(R1(np.concatenate([f[:4], [distinct, grid, old_dates, f[CELL_OUT.index("length") - 1]]])))
    return softmax(ROLE_W @ h), dict(zip(R2.names, h)), rows, distinct, f[4] + f[5], f[6], \
        softmax(ORDER_W @ ORDER1(f[7:10]) + ORDER_B)


# ---- relations and slots ---------------------------------------------------
# Attention heads point at columns. Each also has a "none" option. The
# attention is sharp: two columns that are nearly as good must not share
# a slot, or the slot would read a blend of both.
SHARP = 1e5
POSITION = 0.2             # earlier columns win ties
NONE_DIMENSION, NONE_OTHER = 0.75, 1.0

# The dimension. A date beats a place or text, which beat a number. Among
# places and text the one with most detail wins. Among numbers a scale
# comes first, and a number only counts if there is another one left over
# to be the measure.
MULTI = Layer(["numbers"])
MULTI.at_least("multi", {"numbers": 1}, 2)
MULTI.freeze()
# A scale is the dimension because something is measured along it. A scale
# of many values that is the only number of a table with names in it has
# nothing measured along it: the names are the dimension and the scale is
# what is measured, as 46 answers from 0 to 100 for each of 5 phrases. A
# scale of a few values stays: answers from 1 to 5 are counted per answer.
ANY = Layer(["labels"])
ANY.at_least("labelled", {"labels": 1}, 1)
ANY.freeze()
LONE = Layer(["scale", "wide", "labelled", "multi"])   # a scale that is the only label of a wide table
LONE.unit("lone_scale", {"scale": 1, "wide": 1, "labelled": 1, "multi": -1}, -2)
LONE.freeze()
SLOT1 = Layer(["date", "geo", "text", "number", "scale", "detail", "multi", "date_label", "long_date", "lone_scale", "prose", "stamp"])   # how well a column suits the axis of the chart
SLOT1.unit("pass", {"date": 4, "geo": 2.5, "text": 2.5, "number": 0.5, "scale": 2.4, "detail": 0.5,
                    "date_label": -1.5, "long_date": 0.5, "lone_scale": -2.4, "prose": -1.5, "stamp": -2.5})
SLOT1.unit("number_with_company", {"number": 0.5, "multi": 0.5}, -0.5)
SLOT1.freeze()

# A code: a column of whole numbers that says what a row is about, not how
# much there is of something. Sex written as 1 and 2, the month beside a
# date. The column alone only makes it possible: whole numbers, each value
# at least twice. What decides is how it lies to the dimension:
#   crossed     every value of it occurs under every dimension value, as the
#               two sexes under every age group: a key of the table
#   attribute   the dimension has several rows per value, and the column
#               one value for all of them: the month of a date
# A code is set aside: it is no measure, and it may be a colour or a panel.
CODE1 = Layer(["number", "whole", "distinct", "rows"])
CODE1.ramp("whole", {"whole": 1}, 0.95, 20.0)
CODE1.at_least("twice", {"rows": 1, "distinct": -2}, 0)
CODE1.unit("number", {"number": 1})
CODE1.freeze()
CODE2 = Layer(CODE1.names)   # a whole number with few values is a code, not a quantity
CODE2.unit("code", merge(r("whole"), r("twice"), {"number": 1}), -2)
CODE2.freeze()
# A stamp: a date that describes the names and is no time axis. A column of
# names has several rows per name, and all the rows of a name carry one
# date: the day a price was checked, the year a shop opened. In a table
# over time the same name comes back under every date.
STAMP1 = Layer(["date", "names", "rows", "distinct", "pairs", "dates"])
STAMP1.at_least("repeats", {"rows": 1, "distinct": -2}, 0)              # two rows per name or more
STAMP1.at_least("one_each", {"distinct": 1.1, "pairs": -1}, 0)          # a name has one date
STAMP1.at_least("finer", {"distinct": 1, "dates": -2}, 0)               # and there are more names than dates
STAMP1.unit("date", {"date": 1})
STAMP1.unit("names", {"names": 1})
STAMP1.freeze()
STAMP2 = Layer(STAMP1.names)
STAMP2.unit("stamp", merge(r("repeats"), r("one_each"), r("finer"), {"date": 1, "names": 1}), -4)
STAMP2.freeze()
ASIDE1 = Layer(["code", "full", "pairs", "axis_distinct", "axis_rows", "is_axis"])   # a code beside the axis: does it cross the axis or describe it
ASIDE1.ramp("full", {"full": 1}, 0.95, 20.0)                          # pairs = its values x the dimension's
ASIDE1.at_least("splits", {"pairs": 1, "axis_distinct": -1}, 1)       # several values under one dimension value
ASIDE1.at_least("axis_repeats", {"axis_rows": 1, "axis_distinct": -1}, 1)
ASIDE1.unit("code", {"code": 1})
ASIDE1.unit("is_axis", {"is_axis": 1})
ASIDE1.freeze()
ASIDE2 = Layer(ASIDE1.names)   # crossed with the axis, or an attribute of its values
ASIDE2.unit("crossed", merge(r("full"), {"code": 1, "is_axis": -5}), -1)
ASIDE2.unit("attribute", merge(r("splits", -1), r("axis_repeats"), {"code": 1, "is_axis": -5}), -1)
ASIDE2.freeze()

# An identifier: a running number that only looks like a scale. Four things
# give it away together: the column is evenly spaced, every row has a value
# of its own (a rating from 3.1 to 4.9 repeats, a running number does not),
# the first other number jumps from one of its values to the next instead of
# following it, and a column of names says what each row is. Such a column is neither the
# dimension nor a measure; the names are the dimension.
NAMES = Layer(["names", "distinct", "rows", "multi"])
NAMES.at_least("own_names", {"distinct": 1, "rows": -OWN_NAMES}, 0)   # most rows have a name of their own
NAMES.unit("names", {"names": 1})
NAMES.unit("multi", {"multi": 1})
NAMES.freeze()
NAMED = Layer(NAMES.names)   # a column whose values name the rows
NAMED.unit("named", merge(r("own_names"), {"names": 1, "multi": 1}), -2)
NAMED.freeze()
UNIQUE = Layer(["distinct", "rows"])   # a value of its own in every row
UNIQUE.ramp("unique", {"distinct": 1, "rows": -1}, -1.5, 1.0)       # a value of its own in every row, or all but one
UNIQUE.freeze()
IDENT = Layer(["scale", "jumps", "named", "unique"])   # an identifier: a number that names rows and is not a quantity
IDENT.unit("identifier", {"scale": 1, "jumps": 1, "named": 1, "unique": 1}, -3)
IDENT.freeze()
# A key: whole numbers, one of its own in every row, rising down the table,
# beside names, and the first other number jumps along it instead of
# following it. A row number, an id from a database and a code such as a
# postcode are like that. A quantity that the table is sorted by is not: the
# end of a reign follows its start. It is set aside as an identifier is,
# also where its steps are uneven.
KEYED = Layer(["number", "whole", "unique", "rising", "named", "jumps"])
KEYED.ramp("whole", {"whole": 1}, 0.95, 20.0)
KEYED.ramp("rising", {"rising": 1}, 0.93, 50.0)                      # 92% of the steps go up: no; 94%: yes
KEYED.unit("number", {"number": 1})
KEYED.unit("unique", {"unique": 1})
KEYED.unit("named", {"named": 1})
KEYED.unit("jumps", {"jumps": 1})
KEYED.freeze()
KEY_NUMBER = Layer(KEYED.names)   # a whole number that rises with the rows and is unique: a key
KEY_NUMBER.unit("key", merge(r("whole"), r("rising"), {"number": 1, "unique": 1, "named": 1, "jumps": 1}), -5)
KEY_NUMBER.freeze()
# A key in no order: whole numbers, one of its own in every row, beside
# names, and crowded. Draw as many values from a range as it has rows, and
# some will fall on each other: about rows squared over twice the range.
# Where twenty such meetings are due and none happens, the numbers were not
# measured but handed out, as the ids of a database are. Populations and
# revenues are unique because their range is vast, and stay measures.
# A rank is unique and crowded too, but the other numbers follow it: an
# id says nothing about them, so the first other number must jump along it.
CROWDED = Layer(["number", "whole", "unique", "named", "meetings", "followed"])   # a number that never repeats though it should: handed out, not measured
CROWDED.ramp("whole", {"whole": 1}, 0.95, 20.0)
CROWDED.at_least("due", {"meetings": 1}, 20)                         # twenty pairs or more should have met: 30 shares between 55 and 96 give 11, and can all differ
CROWDED.unit("number", {"number": 1})
CROWDED.unit("unique", {"unique": 1})
CROWDED.unit("named", {"named": 1})
CROWDED.unit("followed", {"followed": 1})                            # another number runs smoothly along it
CROWDED.freeze()
HANDED_OUT = Layer(CROWDED.names)   # an id: whole, unique, crowded, beside names
HANDED_OUT.unit("key", merge(r("whole"), r("due"), {"number": 1, "unique": 1, "named": 1, "followed": -1}), -4)
HANDED_OUT.freeze()
# A code written with zeros in front: 01, 02 ... 95, or 01001. A few such
# cells are enough, since a quantity is never written so.
LED1 = Layer(["number", "led"])   # a column of numbers, some with a zero in front
LED1.ramp("some", {"led": 1}, 0.03, 100.0)                           # 3 cells in 100
LED1.unit("number", {"number": 1})
LED1.freeze()
LED2 = Layer(LED1.names)   # the numbers are codes: not a measure
LED2.unit("coded", merge(r("some"), {"number": 1}), -1)
LED2.freeze()
# A row number: it starts at 0 or 1 and goes up by exactly 1 in every row,
# beside names. It only repeats the order of the rows, whatever the other
# numbers do along it.
ROW_NUMBER = Layer(["number", "by_one", "first", "named"])
ROW_NUMBER.ramp("by_one", {"by_one": 1}, 0.995, 200.0)               # every step, not most
ROW_NUMBER.ramp("from_start", {"first": -1}, -1.5, 1.0)              # the first value is 1 or less
ROW_NUMBER.unit("number", {"number": 1})
ROW_NUMBER.unit("named", {"named": 1})
ROW_NUMBER.freeze()
ROW_NUMBER2 = Layer(ROW_NUMBER.names)   # a column that counts the rows from the start
ROW_NUMBER2.unit("row_number", merge(r("by_one"), r("from_start"), {"number": 1, "named": 1}), -3)
ROW_NUMBER2.freeze()
NAMES_GAIN = 2.5        # lifts the names of the rows (2.5) above a scale (3.4) and a date (4.5)

# How another text or place column lies to the dimension, from three counts:
# its distinct values, the dimension's, and the distinct pairs of the two.
#   crossed   its values repeat under several dimension values, and the
#             other way round: the same products under every region
#   parent    every dimension value has one value of it: the region of a country
FILLED = 0.75    # the share of the combinations with the axis that must occur for panels
REL1 = Layer(["pairs", "axis_distinct", "distinct", "candidate", "axis_categorical", "is_axis", "ordered", "full"])
# Panels are a grid, and a grid is worth drawing where most of it is filled:
# 5 billing periods under 52 categories with 112 of the 260 combinations
# are 52 panels that are mostly empty.
REL1.ramp("filled", {"full": 1}, FILLED, 20.0)
REL1.at_least("axis_repeats", {"pairs": 1, "axis_distinct": -1}, 1)
REL1.at_least("value_repeats", {"pairs": 1, "distinct": -1}, 1)
REL1.at_least("several", {"distinct": 1}, 2)
# ten hues can be told apart; values with an order of their own (hours, years,
# age bands) are a gradient, and that holds for as many as panels would
REL1.at_least("over_colours", {"distinct": 1, "ordered": -(MAX_FACET_ROWS - MAX_COLOURS)}, MAX_COLOURS + 1)
REL1.at_least("over_columns", {"distinct": 1}, MAX_FACET_COLUMNS + 1)
REL1.at_least("over_rows", {"distinct": 1}, MAX_FACET_ROWS + 1)
REL1.ramp("size", {"distinct": 1}, MAX_FACET_ROWS / 2, 1 / MAX_FACET_ROWS)     # distinct / 60, up to 1
for name in ["candidate", "axis_categorical", "is_axis", "ordered"]:
    REL1.unit(name, {name: 1})
REL1.freeze()
REL2 = Layer(REL1.names)   # how a column relates to the axis: crossed with it, its parent, or one to one
REL2.unit("crossed", merge(r("axis_repeats"), r("value_repeats"), {"candidate": 1, "is_axis": -5}), -2)
# a parent only splits bars: a quarter must not cut a line over its months
REL2.unit("parent", merge(r("value_repeats"), r("axis_repeats", -1), r("several"),
                          {"candidate": 1, "axis_categorical": 1, "is_axis": -5}), -3)
REL2.unit("few", merge(r("several"), r("over_colours", -1)))
REL2.unit("fits_rows", r("over_rows", -1), 1)
REL2.unit("fits_columns", r("over_columns", -1), 1)
REL2.unit("size", r("size"))
REL2.unit("filled", r("filled"))
# many colours are hard to tell apart, unless they are steps of one gradient
REL2.unit("colour_size", merge(r("size"), {"ordered": -1}))
# one value of it for each value of the dimension, and one of the dimension for each of its own
REL2.unit("one_to_one", merge(r("axis_repeats", -1), r("value_repeats", -1), {"is_axis": -5}), 1)
REL2.freeze()
REL3 = Layer(REL2.names)   # where such a column goes: colour, panels, or nowhere
REL3.unit("colour_crossed", {"crossed": 1, "few": 1}, -1)
REL3.unit("colour_parent", {"parent": 1, "few": 1}, -1)
REL3.unit("facet_crossed", {"crossed": 1, "fits_rows": 1, "filled": 1}, -2)
REL3.unit("facet_parent", {"parent": 1, "fits_rows": 1}, -1)
REL3.unit("facet_size", {"crossed": 1, "parent": 1, "fits_rows": 1, "size": 1, "filled": 1}, -3)
REL3.unit("facet2", {"crossed": 1, "fits_columns": 1, "filled": 1}, -2)
REL3.unit("size", {"size": 1})
REL3.unit("colour_size", {"colour_size": 1})
REL3.unit("parent", {"parent": 1})
REL3.unit("one_to_one", {"one_to_one": 1})
REL3.freeze()


def attend(scores, none):
    return softmax(SHARP * np.append(scores, none))


TIE = 1.0          # how sharply two candidates of a slot are compared: equal scores are 50%
EXPLAINS = 1.2     # what a column explains of the measure, in units of the slot score
FAR = 3.0          # a margin that leaves a runner-up under 5%
RUNNERS = 3        # the candidates for the axis that are followed up
AXIS_PLACEMENTS = ["axis", "axis2", "axis3"]
COLOUR_PLACEMENTS = ["colour", "colour2"]


def tie(margin):
    """The probability of a runner-up of a slot, from how far its score
    lies below the winner's: a softmax over the pair, read at a low
    sharpness. It is at most 50%."""
    return float(1 / (1 + np.exp(TIE * max(margin, 0.0))))


def explains(fp, values, counted, distinct):
    """What a column explains of a measure: the share of its variance that
    lies between the values of the column. Equality attention gives every
    row the mean of the rows with the same value. The share is adjusted for
    the number of values, so that a column with a value of its own for
    every row explains nothing."""
    fp, v, w = fp[:MAX_ROWS], values[:MAX_ROWS], counted[:MAX_ROWS]
    total = w.sum()
    if total < 3:
        return 0.0
    same = matches(fp, fp)
    mean = (same @ (w * v)) / np.maximum(same @ w, 1e-9)
    centre = w @ v / total
    spread = w @ (v - centre) ** 2
    if spread <= 1e-12:
        return 0.0
    within = w @ (v - mean) ** 2 / spread
    return float(max(1 - within * (total - 1) / max(total - distinct, 1.0), 0.0))


def slots(roles, relate, identifier, named, stamp, placement=None):
    """roles: one dict of layer-2 role activations per column.
    identifier: per column, how much it is a running number and not a scale.
    named: per column, how much it names the rows: one name for most of them.
    stamp: per column, how much it is a date that only describes the names.
    relate: a function from the dimension attention to the REL3 activations
    of every column, as a dict of arrays.

    placement: None for the reading the network prefers; "axis", "axis2"
    and "axis3" put the first, second or third runner-up of the dimension
    on the axis; "colour" and "colour2" let the colour change places with
    the first or the second facet.

    Returns the attention of each slot over columns + none, the measure
    weight of each column, the relation activations, and the candidates:
    the runners-up of the dimension and of the colour, each with how far
    its score lies below the winner's."""
    n = len(roles)
    m = MULTI(np.array([sum(c["number"] for c in roles)]))
    multi = m[0] - m[1]
    position = POSITION * np.arange(n) / max(n, 1)
    a = ANY(np.array([sum(c["text"] + c["geo"] for c in roles)]))
    labelled = a[0] - a[1]
    s = np.array([SLOT1(np.array([c["date"], c["geo"], c["text"], c["number"], c["scale"], c["detail"],
                                  multi, c["date_label"], c["long_date"],
                                  LONE(np.array([c["scale"], c["wide"], labelled, multi]))[0], c["prose"], stamp[k]])).sum()
                  for k, c in enumerate(roles)]) \
        - position + NAMES_GAIN * named
    best = attend(s, NONE_DIMENSION)
    # The runners-up: the same attention, pushed off the columns that came before.
    runners, taken = [], best[:n].copy()
    for _ in range(RUNNERS):
        runners.append(attend(s - 5 * taken, NONE_DIMENSION))
        taken = taken + runners[-1][:n]
    dim = runners[AXIS_PLACEMENTS.index(placement)] if placement in AXIS_PLACEMENTS else best
    rel = relate(dim)
    # A runner-up that has one value for each value of the dimension, and the
    # other way round, is the same axis under other labels: no candidate.
    axis = [dict(column=a, margin=best[:n] @ s - a[:n] @ s,
                 open=(1 - best[n]) * (1 - a[n]) * (1 - a[:n] @ rel["one_to_one"])) for a in runners]

    # Colour: the crossed column with the fewest values, 2 to 10.
    colour1 = attend(3 * rel["colour_crossed"] - 9 * rel["colour_size"] - position, NONE_OTHER)
    # First facet: the nearest parent level, else the crossed column with the
    # most values. It may run down the page, so it may have up to 60.
    facet1 = attend(5 * rel["facet_parent"] + 3 * rel["facet_crossed"] + 1.2 * rel["facet_size"]
                    - 5 * colour1[:n] - position, NONE_OTHER)
    # Second facet: another crossed column, of at most 4 values, for the columns.
    facet2 = attend(3 * rel["facet2"] - 5 * colour1[:n] - 5 * facet1[:n] - position, NONE_OTHER)
    # Colour, if still free: a further parent level, such as the region of a city.
    colour2 = attend(3 * rel["colour_parent"] - 5 * facet1[:n] - 5 * (1 - colour1[n]) - position, NONE_OTHER)
    colour = colour1 + colour2
    colour[n] = colour1[n] + colour2[n] - 1
    # How good a colour would a facet be? As good as the column that has
    # the colour, or as leaving the colour empty, is a tie.
    as_colour = np.append(3 * np.maximum(rel["colour_crossed"], rel["colour_parent"]) - 9 * rel["colour_size"] - position, NONE_OTHER)
    colours = [dict(column=f, margin=colour @ as_colour - f[:n] @ as_colour[:n], open=1 - f[n]) for f in (facet1, facet2)]
    if placement == "colour":
        colour, facet1 = facet1, colour
    if placement == "colour2":
        colour, facet2 = facet2, colour

    measures = np.maximum(np.array([c["number"] for c in roles]) - dim[:n] - identifier - rel["aside"], 0)
    return dict(dim=dim, colour=colour, facet1=facet1, facet2=facet2, best=best, axis=axis, colours=colours), measures, rel


# Measures that can share an axis. The first measure sets an axis. Another
# measure joins it if its values come near the range of the first: within
# half the size of the first's largest value. Rates around 3.7 and rates
# around 0.27 do not share an axis, and neither do revenue and a head count.
# It must also be large enough to be seen there: its largest value at least
# a tenth of the first's, so that life expectancy does not join income.
# And it must leave the first one visible: at most four times its size, so
# that kilowatt-hours in the thousands do not flatten costs in the hundreds.
# The measures left over set axes of their own in the same way, so that
# every measure lands in one group and every group can be drawn.
NEAR = 0.5
SEEN, ROOM = 0.1, 4.0
TOGETHER1 = Layer(["below_top", "above_bottom", "size", "measure"])   # does a measure fit on the axis of the first measure: the ranges overlap and the sizes are alike
TOGETHER1.ramp("below_top", {"below_top": 1}, -NEAR, 20.0)          # its lowest value is not far above the first's highest
TOGETHER1.ramp("above_bottom", {"above_bottom": 1}, -NEAR, 20.0)    # its highest value is not far below the first's lowest
TOGETHER1.ramp("seen", {"size": 1}, SEEN, 20.0)                     # its largest value is not tiny next to the first's
TOGETHER1.ramp("fits", {"size": -1}, -ROOM, 5.0)                    # and does not dwarf the first
TOGETHER1.unit("measure", {"measure": 1})
TOGETHER1.freeze()
TOGETHER2 = Layer(TOGETHER1.names)   # the measure joins the axis of the first
TOGETHER2.unit("joins", merge(r("below_top"), r("above_bottom"), r("seen"), r("fits"), {"measure": 1}), -4)
TOGETHER2.freeze()


BESIDE = 0.25      # more than the order of the columns (0.2), less than what makes a measure (0.5)


def share_axis(values, counted, first, measure_w):
    """Which measures join the first one on its axis. Min and max pooling
    give the range of every column; the attention `first` reads the range
    of the first measure, and all ranges are divided by its largest value."""
    n = values.shape[1]
    lo = np.array([values[counted[:, c] > 0.5, c].min(initial=np.inf) for c in range(n)])
    hi = np.array([values[counted[:, c] > 0.5, c].max(initial=-np.inf) for c in range(n)])
    lo, hi = np.where(np.isfinite(lo), lo, 0.0), np.where(np.isfinite(hi), hi, 0.0)
    lo1, hi1 = first[:n] @ lo, first[:n] @ hi
    size = max(abs(lo1), abs(hi1), 1e-12)
    x = np.stack([(hi1 - lo) / size, (hi - lo1) / size, np.maximum(np.abs(lo), np.abs(hi)) / size, measure_w], axis=1)
    return TOGETHER2(TOGETHER1(x))[:, 0]


def axis_groups(values, counted, measure_w):
    """The measures in groups that share an axis each. The same layers run
    once per axis: an attention head picks the first measure that has no
    axis yet, the measures near it join, and they leave the pool."""
    n = len(measure_w)
    free, groups = measure_w.copy(), []
    while free.max(initial=0) > 0.5:
        # the first column that is more a measure than not: a ramp at one half, then the order of the columns
        lead = attend(np.clip((free - 0.5) * 1e6, 0, 1) - POSITION * np.arange(n) / max(n, 1), 0.5)
        joins = np.maximum(share_axis(values, counted, lead, free), lead[:n])     # the lead is on its own axis
        groups.append(joins)
        free = np.maximum(free - joins - lead[:n], 0)
    return groups


# A measure that repeats an earlier column cell for cell, such as a column
# of labels for the same numbers, is not a second measure. Equality
# attention compares the two cells of every row; a column is a copy if all
# its cells that have a value find their match.
COPY = Layer(["same", "measure"])
COPY.ramp("copy", {"same": 1}, 0.97, 50.0)
COPY.unit("measure", {"measure": 1})
COPY.freeze()
OWN = Layer(COPY.names)   # a measure of its own: not a copy of another
OWN.unit("own", merge(r("copy", -1), {"measure": 1}))
OWN.freeze()

# A cross table: the dimension and the colour hold the same set of values
# (from CHF, EUR ... to CHF, EUR ...). The values of both columns in one
# line have as many distinct values as each column alone. One name in
# twenty may be spelled differently on the two sides (Washington, and
# Washington D.C.): the two counts weigh 1.05 each, and the unit is read
# up to 1.
SQUARE = Layer(["both", "dimension", "colour"])   # the dimension and the colour hold the same names
SQUARE.unit("square", {"both": -2, "dimension": 1.05, "colour": 1.05}, 1)
SQUARE.freeze()

# Evidence, in the numbers alone, that values are parts of a whole or are
# ratios. FLAT says that a spread or a remainder is nothing next to the
# values (under half a percent); ALL is a soft AND of three conditions.
#   total       a measure equals the sum of two others, or of all others, in every row
#   shares      the values of every dimension value, or of every row of measure columns, add up to the same total
#   reciprocal  in a cross table, the value from A to B times the value from B to A is 1
FLAT = Layer(["spread"])
FLAT.unit("flat", {"spread": -200}, 1)
FLAT.freeze()
ALL = Layer(["a", "b", "c"])   # three conditions hold together
ALL.unit("all", {"a": 1, "b": 1, "c": 1}, -2)
ALL.freeze()
INVERSE = Layer(["product"])   # is the product of two columns 1: one is the inverse of the other
INVERSE.unit("over", {"product": 50}, -50)
INVERSE.unit("under", {"product": -50}, 50)
INVERSE.freeze()
ONE = Layer(INVERSE.names)   # the product is 1
ONE.unit("one", {"over": -1, "under": -1}, 1)       # the product is 1, within two percent
ONE.freeze()
MAX_SUMS = 8       # sums are tried over the first measures only: the search is cubic


def flat(spread):
    return float(FLAT(np.array([spread]))[0])


def matches(a, b):
    """Equality attention between two lines of fingerprints: 1 for the same text, 0 for any other."""
    a, b = a[:MAX_ROWS], b[:MAX_ROWS]
    return np.maximum(1 - ((a * a).sum(axis=1)[:, None] + (b * b).sum(axis=1)[None, :] - 2 * a @ b.T), 0)


def sums(values, counted, measure_w):
    """Which measures are the total of others: 1 for a column that equals
    the sum of two other measures, or of all the others, in every row."""
    n = len(measure_w)
    some = [c for c in range(n) if measure_w[c] > 0.5][:MAX_SUMS]
    total = np.zeros(n)
    for c in some:
        others = [a for a in some if a != c]
        tries = [(a, b) for i, a in enumerate(others) for b in others[i + 1:]] + ([tuple(others)] if len(others) > 2 else [])
        for parts in tries:
            rows = counted[:, [c, *parts]].min(axis=1) > 0.5
            if rows.sum() >= 3:
                rest = np.abs(values[rows][:, list(parts)].sum(axis=1) - values[rows, c]).max()
                total[c] = max(total[c], flat(rest / max(np.abs(values[rows, c]).max(), 1e-12)))
    return total


# ---- one reading of the table --------------------------------------------
# The spread. One measure, a few groups, and many rows in each: the mean of
# a group is one way to read such a table, and how the values lie within
# each group is the other. Where a group has 16 rows or more, the spread is
# the reading that loses least: the measure goes on the axis, in bins, and
# each group gets a panel. From 8 rows a group the spread is offered.
#   one        exactly one measure
#   text       the dimension is text or a place
#   groups     2 to about 20 of them
#   deep       rows per group: 0 at 8, 1 at 16
#   varied     the measure takes 12 values or more, enough for bins
#   split      a colour or a panel is in use: the table has more keys
SPREAD1 = Layer(["measures", "text", "groups", "per_group", "values", "split"])
SPREAD1.at_least("some", {"measures": 1}, 1)
SPREAD1.at_least("several", {"measures": 1}, 2)
SPREAD1.at_least("two", {"groups": 1}, 2)
SPREAD1.ramp("few", {"groups": -1}, -20.5, 0.25)
SPREAD1.ramp("deep", {"per_group": 1}, 12.0, 1 / 8)
SPREAD1.at_least("varied", {"values": 1}, 12)
SPREAD1.unit("text", {"text": 1})
SPREAD1.unit("split", {"split": 1})
SPREAD1.freeze()
SPREAD2 = Layer(SPREAD1.names)   # the table is one measure spread over several columns
SPREAD2.unit("spread", merge(r("some"), r("several", -1), r("two"), r("few"), r("deep"), r("varied"), {"text": 1, "split": -1}), -5)
SPREAD2.freeze()
SECOND = 0.3       # the mean per group stays a fair second reading, however clear the spread

# A span: exactly two measures, and in every row the first is not above the
# second, and in most rows below it. A start and an end, a low and a high.
SPAN1 = Layer(["measures", "not_above", "below"])
SPAN1.at_least("two", {"measures": 1}, 2)
SPAN1.at_least("three", {"measures": 1}, 3)
SPAN1.ramp("never_above", {"not_above": 1}, 0.995, 200.0)
SPAN1.ramp("mostly_below", {"below": 1}, 0.85, 20.0)
SPAN1.freeze()
SPAN2 = Layer(SPAN1.names)   # two or three measures form a range: one is never above the other
SPAN2.unit("span", merge(r("two"), r("three", -1), r("never_above"), r("mostly_below")), -2)
SPAN2.freeze()

# A position: a column of numbers within 90 either way under a name that
# ends in "lat" or "latitude", and one within 180 under a name that ends in
# "lon", "long", "lng" or "longitude". The numbers alone cannot say it: two
# columns of decimals between -90 and 90 are as often rates. So this is
# read from the header, as a place is read from a lexicon, and the numbers
# can only take it back.
LATITUDE, LONGITUDE = ("lat", "latitude"), ("lon", "long", "lng", "longitude")
PLACE = Layer(["latitude", "longitude"])   # a latitude and a longitude together are a position
PLACE.unit("position", {"latitude": 1, "longitude": 1}, -1)
PLACE.freeze()

# A position without such names. The numbers can say it after all, if four
# things hold together for two columns that stand side by side: most cells
# of both are written to four decimals or more, as a position is and a rate is not; one
# stays within 90 either way and the other within 180; and, read as places,
# the rows lie on land. The last is a memory, as the place names are: a grid
# of 2 by 2 degrees that says where the land is (tools/land.py makes it from
# the outlines). Two columns of fine decimals from a laboratory fall into
# the sea as often as not; the cities, shops and stations of a table do not.
# Two more things speak against it, since rates of exchange are fine
# decimals too and lie where they fall: a third column of fine decimals,
# for then no two of them are a pair; and a date as the dimension, for a
# table of rows in time is a series, not a set of places.
# Which of the two is the latitude: the one that cannot be the longitude,
# or else the order that puts more rows on land, or else the first.
LAND_FILE = json.loads((pathlib.Path(__file__).parent / "land.json").read_text())
LAND_STEP = LAND_FILE["step"]
LAND = np.array([[float(cell) for cell in row] for row in LAND_FILE["rows"]])
LAT_FIRST = 0.05          # what the usual order, latitude first, is worth beside the share on land
PLACED1 = Layer(["fine_a", "fine_b", "inside", "land", "numbers", "fine_columns", "dated"])   # two columns side by side: could they be a latitude and a longitude
PLACED1.ramp("fine_a", {"fine_a": 1}, 0.6, 20.0)      # most of the cells: one in ten ends in a zero that is not written
PLACED1.ramp("fine_b", {"fine_b": 1}, 0.6, 20.0)
PLACED1.ramp("on_land", {"land": 1}, 0.8, 20.0)
PLACED1.unit("inside", {"inside": 1})
PLACED1.unit("numbers", {"numbers": 1})
PLACED1.at_least("third", {"fine_columns": 1}, 3)          # more columns of fine decimals than the two
PLACED1.unit("dated", {"dated": 1})                        # the dimension is a date
PLACED1.freeze()
PLACED2 = Layer(PLACED1.names)   # they are: fine decimals, in range, on land
PLACED2.unit("position", merge(r("fine_a"), r("fine_b"), r("on_land"), r("third", -1), {"inside": 1, "numbers": 1, "dated": -1}), -4)
PLACED2.freeze()


def on_land(lat, lon, w):
    """The share of the rows that lie on land: each row looks its cell up in the grid."""
    row = np.clip(((lat + 90) // LAND_STEP).astype(int), 0, LAND.shape[0] - 1)
    column = np.clip(((lon + 180) // LAND_STEP).astype(int), 0, LAND.shape[1] - 1)
    return float((w * LAND[row, column]).sum() / max(w.sum(), 1.0))

# An hour of the day: whole numbers from 0 to 24, thirteen different ones or
# more. Twelve could be the months and fewer could be anything; the days of
# a month and the weeks of a year go beyond 24. Beside a date such a column
# is the second part of one moment.
HOUR1 = Layer(["number", "whole", "inside", "distinct"])   # a column of hours of the day
HOUR1.ramp("whole", {"whole": 1}, 0.95, 20.0)
HOUR1.at_least("several", {"distinct": 1}, 13)
HOUR1.unit("number", {"number": 1})
HOUR1.unit("inside", {"inside": 1})
HOUR1.freeze()
HOUR2 = Layer(HOUR1.names)   # whole numbers, all from 0 to 24, several of them
HOUR2.unit("hours", merge(r("whole"), r("several"), {"number": 1, "inside": 1}), -3)
HOUR2.freeze()

# A cross table written wide: the titles of the measure columns are the
# values of the dimension, as in a table of distances between cities. Then
# the table is one measure between pairs of the same names, and it is read
# again in its long form: a row for each pair.
ACROSS1 = Layer(["measures", "named", "text", "colour", "header"])   # a wide table whose column titles repeat its row names
ACROSS1.at_least("several", {"measures": 1}, 3)
ACROSS1.at_least("all", {"named": 1, "measures": -0.85}, 0)    # nearly every title is a value of the dimension
ACROSS1.unit("text", {"text": 1})
ACROSS1.unit("no_colour", {"colour": -1}, 1)
ACROSS1.unit("header", {"header": 1})
ACROSS1.freeze()
ACROSS2 = Layer(ACROSS1.names)   # the table is a cross table: read it in its long form
ACROSS2.unit("across", merge(r("several"), r("all"), {"text": 1, "no_colour": 1, "header": 1}), -4)
ACROSS2.freeze()


def coordinate(text, words):
    """1 if the letters of a header end in one of the words."""
    letters = "".join(ch for ch in text.lower() if ch.isalpha())
    return float(letters.endswith(words))


KEY = Layer(["dimension", "colour", "facet1", "facet2"])   # a row counts if none of its key cells is missing
KEY.unit("all", {"dimension": 1, "colour": 1, "facet1": 1, "facet2": 1}, -3)   # a row counts if no key cell is missing
KEY.freeze()


def pointed(attention, n):
    """The column an attention points at, or None if it points at "none"."""
    return int(attention.argmax()) if attention.argmax() < n else None


def read(grid, cells, fp, placement=None):
    """Reads the table as it lies: header, roles, relations, slots, and the
    inputs of the chart network. Nothing is cut: the header is a soft mask
    on row 0."""
    n_rows, n = cells.shape[:2]
    p_header = header(cells)
    weights = np.ones(n_rows)
    weights[0] = 1 - p_header[0]
    rows_total = weights.sum()
    here = cells[:, :, 0] * weights[:, None]

    values = read_values(grid, cells)
    is_number = cells[:, :, CELL_OUT.index("number")]
    p_roles, acts, rows, distinct, ordered, negative, date_order = [], [], [], [], [], [], []
    for c in range(n):
        grid_stat = even_spacing(values[:, c], weights * is_number[:, c])
        p, a, r_, d, o, neg, order = column_role(cells[:, c], fp[:, c], weights, grid_stat)
        p_roles.append(p), acts.append(a), rows.append(r_), distinct.append(d), ordered.append(o), negative.append(neg), date_order.append(order)
    rows, distinct, ordered = np.array(rows), np.array(distinct), np.array(ordered)
    get = lambda key: np.array([a[key] for a in acts])
    gather = lambda attention: np.einsum("rcd,c->rd", fp, attention[:n])
    present = lambda attention: here @ attention[:n] + attention[n] * weights

    # What can stand to the dimension as names do: text, places, dates of a few values.
    label = get("text") + get("geo") + get("date_label") - get("prose")
    led_cells = cells[:, :, CELL_OUT.index("led")]
    led = np.array([LED2(LED1(np.array([acts[c]["number"], (weights * is_number[:, c] * led_cells[:, c]).sum() / max(rows[c], 1.0)])))[0]
                    for c in range(n)])
    whole_share = np.array([(weights * cells[:, c, CELL_OUT.index("whole")]).sum() / max(rows[c], 1.0) for c in range(n)])
    code = np.array([CODE2(CODE1(np.array([acts[c]["number"], whole_share[c], distinct[c], rows[c]])))[0] for c in range(n)])

    def relate(dim):
        """Counts the distinct pairs of the dimension with every column by
        equality attention on the joined fingerprints, and runs the
        relation layers."""
        axis_fp, axis_here = gather(dim), here @ dim[:n]
        axis_distinct = dim[:n] @ distinct
        axis_categorical = dim[:n] @ label
        axis_rows = dim[:n] @ rows
        out, aside = [], []
        for c in range(n):
            both = np.maximum(axis_here + here[:, c] - 1, 0)
            pairs = count_distinct(np.concatenate([axis_fp, fp[:, c]], axis=1), both)
            full = pairs / max(axis_distinct * distinct[c], 1.0)
            aside.append(max(ASIDE2(ASIDE1(np.array([code[c], full, pairs, axis_distinct, axis_rows, dim[c]]))).max(),
                             led[c] * (1 - dim[c])))
            # A column that holds the very names of the dimension stands across it, as in a cross table:
            # like a column with an order it can be the colour beyond ten values, since it will be a second axis.
            mirror = 0.0
            if abs(distinct[c] - axis_distinct) < 0.5 and distinct[c] <= MAX_FACET_ROWS and label[c] * axis_categorical > 0.5:    # for speed: else the gate is shut
                union = count_distinct(np.concatenate([axis_fp, fp[:, c]]), np.concatenate([axis_here, here[:, c]]))
                mirror = min(SQUARE(np.array([union, axis_distinct, distinct[c]]))[0], 1.0) * (1 - dim[c])
            out.append(REL3(REL2(REL1(np.array([pairs, axis_distinct, distinct[c],
                                                label[c] + aside[c], axis_categorical, dim[c], min(ordered[c] + mirror, 1.0), full])))))
        return dict(zip(REL3.names, np.array(out).T), aside=np.array(aside))

    # Is a scale a running number? The first other number is read along it.
    m = MULTI(np.array([sum(a["number"] for a in acts)]))
    names = np.array([NAMED(NAMES(np.array([acts[c]["text"] + acts[c]["geo"] - acts[c]["prose"], distinct[c], rows[c], m[0] - m[1]])))[0]
                      for c in range(n)])
    named = names.max(initial=0.0)
    # the same without asking for a second number: a crowded key is one also where it is the only number
    beside = max((NAMED(NAMES(np.array([acts[c]["text"] + acts[c]["geo"] - acts[c]["prose"], distinct[c], rows[c], 1.0])))[0] for c in range(n)), default=0.0)
    identifier = np.zeros(n)
    for c in range(n):
        if acts[c]["number"] * beside < 0.5:
            continue                                    # for speed: the gates below would be shut
        u = UNIQUE(np.array([distinct[c], rows[c]]))
        w = weights * is_number[:, c]
        span = float(values[w > 0, c].max() - values[w > 0, c].min()) + 1 if (w > 0).any() else 1.0
        other = next((b for b in range(n) if b != c and acts[b]["number"] > 0.5), None)
        crowded = lambda followed: HANDED_OUT(CROWDED(np.array([acts[c]["number"], whole_share[c], u[0] - u[1], beside,
                                                                rows[c] ** 2 / (2 * span), followed])))[0]
        identifier[c] = crowded(0.0)
        if other is None:
            continue
        if identifier[c] > 0.5:                         # for speed: the roughness only where the gate is open
            identifier[c] = crowded(1 - jumps(roughness(values[:, c], values[:, other], w * is_number[:, other])))
        steps = w[1:] * w[:-1]
        rising = (steps * (values[1:, c] > values[:-1, c])).sum() / max(steps.sum(), 1.0)
        by_one = (steps * (values[1:, c] - values[:-1, c] == 1)).sum() / max(steps.sum(), 1.0)
        first = abs(float(values[int(np.argmax(w > 0)), c])) if w.any() else 9.0
        counts = max(identifier[c], ROW_NUMBER2(ROW_NUMBER(np.array([acts[c]["number"], by_one, first, named])))[0])
        identifier[c] = counts
        if acts[c]["scale"] < 0.5 and (u[0] - u[1]) * rising < 0.5:
            continue                                    # for speed again: the roughness is the costly part
        both = weights * is_number[:, c] * is_number[:, other]
        jump = jumps(roughness(values[:, c], values[:, other], both))
        identifier[c] = max(counts, KEY_NUMBER(KEYED(np.array([acts[c]["number"], whole_share[c], u[0] - u[1], rising, named, jump])))[0],
                            IDENT(np.array([acts[c]["scale"], jump, named, u[0] - u[1]]))[0])
    stamp = np.zeros(n)
    for d in range(n):
        for c in range(n):
            if acts[d]["date"] * (label[c] - acts[c]["date_label"]) < 0.5 or c == d:
                continue                                # for speed: the gate would be shut
            both = np.maximum(here[:, d] + here[:, c] - 1, 0)
            pairs = count_distinct(np.concatenate([fp[:, c], fp[:, d]], axis=1), both)
            stamp[d] = max(stamp[d], STAMP2(STAMP1(np.array([acts[d]["date"], label[c] - acts[c]["date_label"], rows[c],
                                                             distinct[c], pairs, distinct[d]])))[0])
    att, measure_w, rel = slots(acts, relate, identifier, names, stamp, placement)
    same = np.zeros(n)
    for c in range(n):
        for b in range(c):
            match = np.maximum(1 - ((fp[:, c] - fp[:, b]) ** 2).sum(axis=1), 0)
            same[c] = max(same[c], (here[:, c] * match).sum() / max(here[:, c].sum(), 1.0))
    on_show = np.minimum(measure_w + same, 1)     # a measure, or a column that repeats one: on show already
    measure_w = OWN(COPY(np.stack([same, measure_w], axis=1)))[:, 0]
    dim, colour, facet1, facet2 = att["dim"], att["colour"], att["facet1"], att["facet2"]

    # Mean or spread? Read from the slots as they came out. The reading that
    # wins is the one the network gives; the placement "spread" asks for the other.
    first = attend(measure_w - POSITION * np.arange(n) / max(n, 1), 0.5)
    spread_tie, as_spread, measured = 0.0, False, measure_w
    if placement in (None, "spread"):
        groups_n = dim[:n] @ distinct
        p_spread = float(SPREAD2(SPREAD1(np.array([
            measure_w.sum(), dim[:n] @ label, groups_n, (dim[:n] @ rows) / max(groups_n, 1.0), first[:n] @ distinct,
            3 - colour[n] - facet1[n] - facet2[n]])))[0])
        as_spread = (p_spread > 0.5) != (placement == "spread")
        spread_tie = max(1 - p_spread, SECOND) if p_spread > 0.5 else p_spread
        candidates_spread = pointed(first, n) if spread_tie >= 0.01 else None
    if as_spread:
        # The measure takes the axis, the groups become the panels, and nothing is left to measure: the rows are counted.
        none = np.append(np.zeros(n), 1.0)
        dim, colour, facet1, facet2 = first, none, att["best"], none
        att = dict(att, dim=dim, colour=colour, facet1=facet1, facet2=facet2)
        measure_w = np.zeros(n)
        rel = dict(rel, parent=np.zeros(n))
        for c in att["axis"] + att["colours"]:
            c["open"] = 0.0

    # Rows per mark: the attention heads gather the fingerprints of their
    # columns for each row, and the equality attention counts distinct keys.
    key_fp = np.concatenate([gather(a) for a in (dim, colour, facet1, facet2)], axis=1)
    key_w = KEY(np.stack([present(a) for a in (dim, colour, facet1, facet2)], axis=1))[:, 0]
    key_repeats = key_w.sum() - count_distinct(key_fp, key_w)

    # Smoothness of the first measure along the dimension.
    first = attend(measure_w - POSITION * np.arange(n) / max(n, 1), 0.5)

    # The ties: how likely each runner-up is, against the column that won.
    # A candidate for the axis gains by what it explains of the first
    # measure, and loses by what the winner explains: the column that the
    # numbers differ along most is the one a reader wants to compare.
    # A column that is a measure of the chart is no candidate: set against
    # another measure it is a scatter, which is an alternative of its own.
    # One that lies too far back to reach 5%, whatever it explains, is not followed up.
    for c in att["axis"]:
        c["open"] *= (1 - c["column"][:n] @ on_show) * (c["margin"] - EXPLAINS <= FAR)
    told = lambda a: explains(gather(a), values @ first[:n], weights * (is_number @ first[:n]) * (here @ a[:n]), a[:n] @ distinct)
    told_best = told(att["best"]) if any(c["open"] > 0.5 for c in att["axis"]) else 0.0
    axis_ties = [c["open"] * tie(c["margin"] - EXPLAINS * (told(c["column"]) - told_best)) if c["open"] > 0.5 else 0.0
                 for c in att["axis"]]
    colour_ties = [c["open"] * tie(c["margin"]) for c in att["colours"]]
    candidates = {name: (pointed(c["column"], n) if t >= 0.01 else None)
                  for name, c, t in zip(AXIS_PLACEMENTS + COLOUR_PLACEMENTS, att["axis"] + att["colours"], axis_ties + colour_ties)}
    candidates["spread"] = candidates_spread if placement in (None, "spread") else None
    both = weights * (is_number @ dim[:n]) * (is_number @ first[:n])
    rough = roughness(values @ dim[:n], values @ first[:n], both)
    cloud = jumps(rough)

    line_fp = np.concatenate([gather(dim), gather(colour)])
    line_w = np.concatenate([here @ dim[:n], here @ colour[:n]])
    square = min(SQUARE(np.array([count_distinct(line_fp, line_w), dim[:n] @ distinct, colour[:n] @ distinct]))[0], 1.0) \
        * (1 - colour[n])

    groups = axis_groups(values, weights[:, None] * is_number, measure_w)
    # How many powers of ten the values span that one colour scale would show,
    # if all of them are above zero: the first measure, or without a colour
    # column the measures that share its place, which are then the colours.
    shown = max(groups, key=lambda g: g.sum(), default=first[:n]) if colour[n] > 0.5 else first[:n]
    span = values[weights[:, None] * is_number * shown[None, :] > 0.5]
    orders = float(np.log10(span.max() / span.min())) if len(span) and span.min() > 0 else 0.0
    floor = float(span.min() / span.max()) if len(span) and span.min() > 0 else 0.0
    # The same span where some value is not above zero: how far the sizes of the values lie apart, zeros left
    # out. The largest is set against the size that one value in ten lies below, not against the smallest:
    # a single profit of 0.1 among profits of 10 and 20 is no wide range.
    sizes = np.sort(np.abs(span[span != 0]))
    reach = float(np.log10(sizes[-1] / sizes[(len(sizes) - 1) // 10])) if len(span) and span.min() <= 0 and len(sizes) else 0.0
    # How lopsided the first measure is: the mean of its cubed, layer-normalised values. 0 for a bell, 2 for incomes.
    lone_w = weights * (is_number @ first[:n] > 0.5)
    skew = abs(float(lone_w @ layer_norm(values @ first[:n], lone_w) ** 3)) / lone_w.sum() if lone_w.sum() >= 8 else 0.0
    together = max((g.sum() for g in groups), default=0.0)

    # Do the values add up, or are they ratios? Answered from the numbers.
    counted = weights[:, None] * is_number
    whole_cells = cells[:, :, CELL_OUT.index("whole")]
    whole = measure_w @ ((weights[:, None] * whole_cells).sum(axis=0) / np.maximum(counted.sum(axis=0), 1.0)) \
        / max(measure_w.sum(), 1.0)
    total = sums(values, counted, measure_w)
    v1, m = values @ first[:n], min(n_rows, MAX_ROWS)
    w1 = (weights * (is_number @ first[:n]) * (here @ dim[:n]))[:m]
    dim_fp, colour_fp = gather(dim)[:m], gather(colour)[:m]
    spread = lambda t, w: (t[w > 0.5].max() - t[w > 0.5].min()) / max(np.abs(t[w > 0.5]).max(), 1e-12) if (w > 0.5).any() else 1.0
    per_value = matches(dim_fp, dim_fp) @ (w1 * v1[:m])          # the total of each dimension value, by attention
    largest = max(groups, key=lambda g: g.sum(), default=np.zeros(n)) * (1 - total)
    in_row = counted[:, largest > 0.5].min(axis=1, initial=1.0) * weights
    shares = max(
        ALL(np.array([flat(spread(per_value, w1)), 1 - colour[n], min(max(dim[:n] @ distinct - 1, 0), 1)]))[0],
        ALL(np.array([flat(spread(values @ largest, in_row)), colour[n], min(max(largest.sum() - 1, 0), 1)]))[0]
        * min(max(in_row.sum() - 1, 0), 1))
    w2 = w1 * (here @ colour[:n])[:m]
    swapped = matches(dim_fp, colour_fp) * matches(colour_fp, dim_fp)       # the row that runs the other way
    paired = np.minimum(swapped @ w2, 1) * w2
    one = ONE(INVERSE((v1[:m] * (swapped @ (w2 * v1[:m])))[:, None]))[:, 0]
    reciprocal = square * (paired @ one) / max(paired.sum(), 1.0)

    # The measures for the axes and the size of a scatter: each attention is
    # pushed off the columns the ones before it took, and leans away from
    # the measures that share an axis with them, which say much the same.
    beside = lambda a: next((g for g in groups if g @ a[:n] > 0.5), np.zeros(n))
    second = attend(measure_w - 5 * first[:n] - BESIDE * beside(first) - POSITION * np.arange(n) / max(n, 1), 0.5)
    third = attend(measure_w - 5 * first[:n] - 5 * second[:n] - BESIDE * (beside(first) + beside(second))
                   - POSITION * np.arange(n) / max(n, 1), 0.5)
    # A span, read on the first two measures in the order of the columns.
    pair = [c for c in range(n) if measure_w[c] > 0.5][:2]
    span = 0.0
    if len(pair) == 2:
        w = weights * is_number[:, pair[0]] * is_number[:, pair[1]]
        a, b = values[:, pair[0]], values[:, pair[1]]
        span = float(SPAN2(SPAN1(np.array([measure_w.sum(), (w * (a <= b)).sum() / max(w.sum(), 1.0),
                                           (w * (a < b)).sum() / max(w.sum(), 1.0)])))[0])
    # A position, from the header and the range of the numbers.
    inside = lambda c, limit: float(not (weights * is_number[:, c] * (np.abs(values[:, c]) > limit)).any())
    lat = np.array([p_header[0] * get("number")[c] * coordinate(grid[0][c], LATITUDE) * inside(c, 90) for c in range(n)])
    lon = np.array([p_header[0] * get("number")[c] * coordinate(grid[0][c], LONGITUDE) * inside(c, 180) * (1 - lat[c]) for c in range(n)])
    position = float(PLACE(np.array([lat.max(initial=0.0), lon.max(initial=0.0)]))[0])
    place = (int(lat.argmax()), int(lon.argmax())) if position > 0.5 else None
    if place is None:
        # Or from the numbers alone: two columns side by side, tried both ways round.
        fine_cells = cells[:, :, CELL_OUT.index("fine")]
        fine = [(weights * is_number[:, c] * fine_cells[:, c]).sum() / max((weights * is_number[:, c]).sum(), 1.0) for c in range(n)]
        best = 0.0
        for a in range(n - 1):
            if min(fine[a], fine[a + 1]) < 0.5:
                continue                                # for speed: the gate below would be shut
            w = weights * is_number[:, a] * is_number[:, a + 1]
            for k, (la, lo) in enumerate(((a, a + 1), (a + 1, a))):
                land = on_land(values[:, la], values[:, lo], w)
                found = float(PLACED2(PLACED1(np.array([fine[la], fine[lo], inside(la, 90) * inside(lo, 180), land,
                                                        get("number")[la] * get("number")[lo], sum(f >= 0.5 for f in fine),
                                                        dim[:n] @ get("date")])))[0])
                score = found * (land + LAT_FIRST * (1 - k))
                if score > best:
                    best, position, place = score, found, ((la, lo) if found > 0.5 else None)

    # An hour of the day in the colour, beside a date on the axis: the two are one moment.
    hourly = np.array([HOUR2(HOUR1(np.array([get("number")[c], whole_share[c], inside(c, 24) * float(not (weights * is_number[:, c] * (values[:, c] < 0)).any()),
                                             distinct[c]])))[0] for c in range(n)])
    hours = float((dim[:n] @ get("date")) * (colour[:n] @ hourly))

    # A cross table written wide: the titles of the measures are values of the dimension.
    wide = [c for c in range(n) if measure_w[c] > 0.5]
    titled = matches(fp[0, wide], gather(dim)) @ (here @ dim[:n])[:MAX_ROWS] if wide else np.zeros(0)
    across = float(ACROSS2(ACROSS1(np.array([len(wide), np.minimum(titled, 1).sum(), dim[:n] @ label, 1 - colour[n], p_header[0]])))[0])

    x = np.array([
        dim[:n] @ get("date"), dim[:n] @ get("number"), dim[:n] @ (get("text") + get("geo")),
        dim[:n] @ distinct + dim[n],                       # no dimension: one group
        dim[:n] @ (rows - distinct) + dim[n] * (rows_total - 1),
        dim[:n] @ rows + dim[n] * rows_total,
        1 - colour[n], colour[:n] @ distinct, key_repeats, measure_w.sum(),
        1 - facet1[n], facet1[:n] @ distinct, facet1[:n] @ rel["parent"], 1 - facet2[n],
        dim[:n] @ ordered,
        measure_w @ np.array(negative),                    # share of negative cells, over the measures
        colour[:n] @ ordered,
        p_header[0] * (measure_w @ np.minimum(cells[0, :, CELL_OUT.index("digit")]
                                             + cells[0, :, CELL_OUT.index("word")], 1)) / max(measure_w.sum(), 1.0),
        cloud,
        together,                                          # the most measures that share one axis
        len(groups),                                       # the axes the measures need
        square,                                            # the dimension and the colour hold the same values
        orders,                                            # powers of ten between the smallest and largest value
        whole,                                             # share of the measure cells that are whole numbers
        total.max(initial=0.0),                            # a measure is the sum of others
        shares,                                            # the values add up to the same total everywhere
        reciprocal,                                        # a cross table of ratios: there times back is 1
        *axis_ties,                                        # how likely each runner-up for the dimension is
        *colour_ties,                                      # how likely the first and the second facet are as the colour
        spread_tie,                                        # how likely the other of mean and spread is
        span,                                              # two measures, the first never above the second
        position,                                          # a latitude and a longitude
        dim[:n] @ get("geo"),                              # the dimension is a place by its name
        floor,                                             # the smallest value of the first measure over its largest
        hours,                                             # the colour is the hour of the day of a date on the axis
        skew,                                              # how lopsided the first measure is
        reach,                                             # powers of ten between the sizes of the values, where some are not above zero
    ])
    return dict(candidates=candidates, place=place, across=across, spread=as_spread, measured=measured, aside=rel["aside"], p_header=p_header, p_roles=p_roles, measure_w=measure_w, groups=groups, total=total, inputs=x, rows=rows_total, rough=rough,
                date_order=date_order, measure_slots=[first, second, third],
                acts=acts, **att)


def forward(grid, placement=None):
    """The whole type network. Returns the orientation probabilities and the
    two readings of the table: as it lies (tall) and turned (wide).
    `placement` asks for another placement of the columns: see slots()."""
    cells, fp = encode(grid)
    p = orientation(cells)
    turned = [list(row) for row in zip(*grid)]
    # A reading that would weigh less than 1% in the mixture is not made.
    return p, [read(grid, cells, fp, placement) if p[0] >= 0.01 else None,
               read(turned, cells.transpose(1, 0, 2), fp.transpose(1, 0, 2), placement) if p[1] >= 0.01 else None]


# ---- judging ------------------------------------------------------------
N, DT, Y, TX, GEO = "number", "date", "year", "text", "geo"
JUDGED_CELLS = [
    ("1234", N), ("3.5", N), ("-12", N), ("1,204", N), ("1,204,500.25", N), ("12%", N), ("$40", N),
    ("0", N), ("007", N), ("+5", N), (".5", N), ("5-", TX), ("1e-5", TX),
    ("2024", Y), ("1999", Y), ("2100", N), ("1850", N), ("20245", N), ("2024.5", N),
    ("2024-03-05", DT), ("2024/03/05", DT), ("05.03.2024", DT), ("3/5/2024", DT), ("3/5/24", DT),
    ("2024-03", DT), ("2024-Q1", DT), ("Q3 2024", DT), ("Mar 2024", DT), ("March 5, 2024", DT),
    ("5 Mar 2024", DT), ("2024-03-05T10:00:00Z", DT), ("2024-03-05 10:00", DT), ("1 Sept 1999", DT),
    ("1136073600000", DT), ("1136073600", DT), ("1754006400000000", DT), ("1754006400000000000", DT),
    ("17540064000000000", N), ("3754006400000000", N), ("2136073600000", N), ("113607360000", N), ("1136073600.5", N),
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
    ("every fifth year from 1565: years before 1900 on an even grid", [str(1565 + 5 * i) for i in range(20)], "date"),
    ("prices between 1,500 and 1,900 in no order", ["1520", "1875", "1610", "1790", "1555", "1699", "1831"], "measure"),
    ("years with months that no calendar has", ["2024-13-05", "2024-14-01", "2024-02-45", "2024-15-20"], "dimension"),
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


def IN(name):
    """The place of one input of the chart network, by its name."""
    import chart_net
    return chart_net.INPUTS.index(name)


def cell_class(v):
    """The single class of a cell vector, for judging."""
    if v[0] < 0.5:
        return "empty"
    return GEO if v[4] > 0.5 else DT if v[2] > 0.5 else Y if v[3] > 0.5 else N if v[1] > 0.5 else TX


def main():
    print("== judged cells ==")
    wrong = 0
    for text, label in JUDGED_CELLS:
        got = cell_class(encode_cell(text)[0])
        wrong += got != label
        if got != label:
            print(f"  {text!r:24} -> {got}  <-- MISMATCH, judged {label}")
    print(f"cells: {len(JUDGED_CELLS) - wrong}/{len(JUDGED_CELLS)} agree\n")

    print("== judged columns ==")
    wrong = 0
    for desc, texts, label in JUDGED_COLUMNS:
        cells, fp = encode([[t] for t in texts])
        spacing = even_spacing(read_values([[t] for t in texts], cells)[:, 0], cells[:, 0, CELL_OUT.index("number")])
        p = column_role(cells[:, 0], fp[:, 0], np.ones(len(texts)), spacing)[0]
        got = ROLES[int(p.argmax())]
        wrong += got != label
        print(f"{desc:36s} {got:10s} {p.max():.2f}" + ("" if got == label else f"  <-- MISMATCH, judged {label}"))
    print(f"columns: {len(JUDGED_COLUMNS) - wrong}/{len(JUDGED_COLUMNS)} agree")

    print("\n== distinct counts: attention against an exact count ==")
    rng = np.random.default_rng(1)
    alphabet = list("abcdeXYZ0123456789-/. ,")
    columns = [texts for _, texts, _ in JUDGED_COLUMNS]
    for size in (50, 300, 1500):          # random short strings: many near-duplicates
        columns.append(["".join(rng.choice(alphabet, rng.integers(1, 5))) for _ in range(size)])
    columns.append([str(i) for i in range(3000)])
    columns.append(["x" * i for i in range(1, 130)])     # longer than the position table
    wrong = 0
    for texts in columns:
        cells, fp = encode([[t] for t in texts])
        got = count_distinct(fp[:, 0], cells[:, 0, 0])
        exact = len({t.strip() for t in texts if t.strip()})
        if abs(got - exact) > 1e-6:
            wrong += 1
            print(f"  {len(texts)} cells: attention {got:.3f}, exact {exact}  <-- MISMATCH")
    print(f"distinct: {len(columns) - wrong}/{len(columns)} agree")

    print("\n== number reader: the recurrent cell against the value a person reads ==")
    numbers = [("0", 0), ("7", 7), ("42", 42), ("1,204.50", 1204.5), ("-3", -3), ("-0.25", -0.25), ("12%", 12),
               ("$1,000,000", 1e6), ("0.075", 0.075), ("3.14159", 3.14159), ("007", 7), ("+5", 5), ("1002", 1002),
               ("65+", None), ("18-24", None), ("n/a", None), ("2024-03-05", None), ("abc", None), ("", None),
               ("1.2.3", None)]
    wrong = 0
    for text, value in numbers:
        got = number_value(text)
        ok = got is None if value is None else got is not None and abs(got - value) < 1e-9
        wrong += not ok
        if not ok:
            print(f"  {text!r}: read {got}, judged {value}  <-- MISMATCH")
    print(f"numbers: {len(numbers) - wrong}/{len(numbers)} agree")

    print("\n== even spacing: scale or measure ==")
    ones = lambda v: np.ones(len(v))
    spaced = [("1 to 5", [1, 2, 3, 4, 5], True), ("doses in steps of 5, shuffled", [20, 5, 15, 10, 30, 25], True),
              ("ages 18 to 70, a few missing", [a for a in range(18, 71) if a not in (33, 47, 61)], True),
              ("0.1 to 0.9", [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9], True),
              ("ratings, 80 raw rows", list(rng.integers(1, 6, 80)), True),
              ("revenue figures", [120, 95, 143, 88, 101, 77, 134], False),
              ("random measure", list(rng.uniform(0, 1000, 40)), False),
              ("powers of two", [1, 2, 4, 8, 16, 32, 64], False)]
    wrong = 0
    for desc, v, even in spaced:
        got = even_spacing(np.array(v, float), ones(v))
        ok = (got > SHARE) == even
        wrong += not ok
        print(f"{desc:36s} {got:.2f}" + ("" if ok else f"  <-- MISMATCH, judged {'even' if even else 'uneven'}"))
    print(f"spacing: {len(spaced) - wrong}/{len(spaced)} agree")

    print("\n== smoothness: curve or cloud ==")
    x40, x12, xn = np.sort(rng.uniform(0, 100, 40)), np.linspace(0, 11, 12), rng.normal(size=80)
    noise = rng.normal(size=80)
    shapes = [("straight line, 12 points", x12, 3 * x12 + 2, False),
              ("s-curve, 40 irregular points", x40, 1 / (1 + np.exp(-(x40 - 50) / 10)), False),
              ("s-curve with 5% noise", x40, 1 / (1 + np.exp(-(x40 - 50) / 10)) + rng.normal(0, 0.05, 40), False),
              ("parabola, 40 points", x40, (x40 - 50) ** 2, False),
              ("unrelated cloud", xn, noise, True),
              ("cloud, correlation 0.5", xn, 0.5 * xn + np.sqrt(0.75) * noise, True),
              ("cloud, correlation 0.8", xn, 0.8 * xn + 0.6 * noise, True),
              ("spend by 60 ages, 50 noisy rows for each", np.repeat(np.arange(60.0), 50),
               np.repeat(np.arange(60.0), 50) ** 1.5 + rng.normal(0, 60, 3000), False),
              ("80 lengths, 4 animals each, unrelated", np.repeat(np.arange(80.0), 4), rng.normal(size=320), True),
              ("zigzag over 15 ids", np.arange(15.0), np.array([50, 70, 45, 110, 150, 55, 75, 95, 58, 110, 52, 115,
                                                                80, 112, 145.0]), True)]
    wrong = 0
    for desc, x, y, cloud in shapes:
        got = roughness(x, y, ones(x))
        ok = (got > ROUGH_AT) == cloud
        wrong += not ok
        print(f"{desc:42s} {got:.2f}" + ("" if ok else f"  <-- MISMATCH, judged {'cloud' if cloud else 'curve'}"))
    print(f"smoothness: {len(shapes) - wrong}/{len(shapes)} agree")

    print("\n== place memory and date order ==")
    places = [("France", 1), ("FRANCE", 1), ("france", 1), ("LT", 1), ("Texas", 1), ("United Kingdom", 1),
              ("OK", 1), ("USA", 1), ("DEU", 1),
              ("ok", 0), ("no", 0), ("in", 0), ("Francia", 0), ("Paris", 0), ("Franc", 0), ("Francee", 0), ("North", 0), ("", 0)]
    orders = [("day above 12", ["3/5/2024", "25/5/2024", "7/6/2024"], "day first"),
              ("month position above 12", ["3/5/2024", "5/25/2024", "7/6/2024"], "month first"),
              ("slashes, nothing above 12", ["3/5/2024", "4/5/2024", "7/6/2024"], "month first"),
              ("dots, nothing above 12", ["3.5.2024", "4.5.2024", "7.6.2024"], "day first"),
              ("dots, month position above 12", ["3.15.2024", "4.5.2024"], "month first"),
              ("two-digit years", ["3/5/24", "4/5/24", "7/6/24"], "month first"),
              ("year first", ["2024-03-25", "2024-04-13"], "day first")]
    wrong = 0
    for text, bit in places:
        got = place_bit(text)
        wrong += abs(got - bit) > 1e-6
        if abs(got - bit) > 1e-6:
            print(f"  place {text!r}: {got:.2f}, judged {bit}  <-- MISMATCH")
    for desc, texts, label in orders:
        cells, fp = encode([[t] for t in texts])
        p = column_role(cells[:, 0], fp[:, 0], np.ones(len(texts)), 0.0)[-1]
        got = DATE_ORDER[int(p.argmax())]
        wrong += got != label
        print(f"{desc:36s} {got:12s} {p.max():.2f}" + ("" if got == label else f"  <-- MISMATCH, judged {label}"))
    print(f"places and date order: {len(places) + len(orders) - wrong}/{len(places) + len(orders)} agree")

    # What the reading says about the measures. Every table that came out
    # wrong so far lacked one of these, so each is judged here on a small
    # table of its own: (description, header, rows, expected).
    print("\n== measures: copies, axes, sums, shares, ratios, cross tables, labels ==")
    months = [f"2025-{m:02d}" for m in range(1, 9)]
    names = ["North", "South", "East", "West", "Centre", "Coast", "Hills", "Plain"]
    pairs = [(a, b) for a in names[:3] for b in names[:3]]
    jig = [0.0, 0.31, 0.12, 0.77, 0.45, 0.93, 0.26, 0.58, 0.69]      # so that no column of numbers is an even scale
    tables = [
        ("revenue and cost of one size", ["month", "revenue", "cost"],
         [[m, round(100 + 90 * jig[i]), round(80 + 60 * jig[7 - i])] for i, m in enumerate(months)], dict(groups=[[1, 2]])),
        ("income and life expectancy", ["area", "income", "life expectancy"],
         [[n, round(22000 + 70000 * jig[i]), round(75 + 9 * jig[7 - i], 1)] for i, n in enumerate(names)], dict(groups=[[1], [2]])),
        ("two costs and kilowatt-hours", ["month", "base", "above", "kwh"],
         [[m, round(30 + 250 * jig[i]), round(20 + 130 * jig[i]), round(300 + 2000 * jig[i])] for i, m in enumerate(months)],
         dict(groups=[[1, 2], [3]])),
        ("rates, inverse rates, day counts", ["month", "units", "inverse", "days"],
         [[m, 3.7 + 0.1 * i, round(1 / (3.7 + 0.1 * i), 4), 20 + i % 4] for i, m in enumerate(months)],
         dict(groups=[[1], [2], [3]])),
        ("a column of labels for the rate", ["from", "to", "rate", "label"],
         [[a, b, 1 + jig[i], "" if a == b else 1 + jig[i]] for i, (a, b) in enumerate(pairs)],
         dict(groups=[[2]], square=True)),
        ("nearly a copy: one cell differs", ["month", "revenue", "booked"],
         [[m, round(100 + 90 * jig[i]), round(100 + 90 * jig[i]) + (i == 3)] for i, m in enumerate(months)], dict(groups=[[1, 2]])),
        ("regions against products", ["region", "product", "revenue"],
         [[a, ["Pens", "Ink", "Paper"][i % 3], round(10 + 40 * jig[i])] for i, (a, _) in enumerate(pairs)],
         dict(square=False, reciprocal=False, whole=True)),
        ("growth in percent, with decimals", ["area", "growth"],
         [[n, round(2 + 9 * jig[i], 1)] for i, n in enumerate(names)], dict(whole=False, parts=False, shares=False)),
        ("head counts", ["area", "staff"],
         [[n, round(20 + 300 * jig[i])] for i, n in enumerate(names)], dict(whole=True)),
        ("two parts and their total", ["month", "base", "above", "cost"],
         [[m, round(30 + 250 * jig[i], 2), round(20 + 130 * jig[7 - i], 2),
           round(30 + 250 * jig[i], 2) + round(20 + 130 * jig[7 - i], 2)] for i, m in enumerate(months)],
         dict(parts=True, total=[3], whole=False)),
        ("three columns, none the sum of the others", ["month", "north", "south", "west"],
         [[m, round(30 + 250 * jig[i], 2), round(20 + 130 * jig[7 - i], 2), round(60 + 90 * jig[(i + 3) % 8], 2)]
          for i, m in enumerate(months)], dict(parts=False, total=[])),
        ("market shares that add up to 100", ["year", "brand", "share"],
         [[y, b, v] for y, vs in zip(["2022", "2023", "2024"], [(41.5, 33.2, 25.3), (39.1, 35.4, 25.5), (36.6, 38.0, 25.4)])
          for b, v in zip(["Alpha", "Beta", "Gamma"], vs)], dict(shares=True, whole=False)),
        ("shares in columns", ["year", "alpha", "beta", "gamma"],
         [[y, *vs] for y, vs in zip(["2021", "2022", "2023", "2024"],
                                    [(0.42, 0.33, 0.25), (0.415, 0.332, 0.253), (0.391, 0.354, 0.255), (0.366, 0.38, 0.254)])],
         dict(shares=True)),
        ("revenue with cents by month and area", ["month", "area", "revenue"],
         [[m, a, round(100 + 90 * jig[i] + 40 * k, 2)] for i, m in enumerate(months[:4]) for k, a in enumerate(names[:3])],
         dict(shares=False, whole=False, parts=False)),
        ("counts in brackets after the names", ["area", "sales"],
         [[f"{n} ({3 * i + 1})", round(20 + 30 * jig[i])] for i, n in enumerate(names)], dict(ordered=False)),
        ("age bands", ["age", "sales"],
         [[b, round(20 + 30 * jig[i])] for i, b in enumerate(["18-24", "25-34", "35-44", "45-54", "55-64", "65+"])],
         dict(ordered=True)),
        ("ratios around 1 over four decades", ["from", "to", "rate"],
         [[a, b, [1, 0.005, 0.9, 190, 1, 170, 1.1, 0.006, 1][i]] for i, (a, b) in enumerate(pairs)],
         dict(square=True, wide=True, reciprocal=False)),
        ("cross rates: there times back is 1", ["from", "to", "rate"],
         [[a, b, round({"North": 1, "South": 4.4675, "East": 174.42}[b] / {"North": 1, "South": 4.4675, "East": 174.42}[a], 9)]
          for a, b in pairs], dict(square=True, reciprocal=True)),
        ("distances over three decades", ["from", "to", "km"],
         [[a, b, [3, 40, 900, 40, 3, 5000, 900, 5000, 3][i]] for i, (a, b) in enumerate(pairs)],
         dict(square=True, wide=True, reciprocal=False)),
    ]
    wrong = 0
    for desc, head, rows, want in tables:
        grid = [head] + [[str(v) for v in row] for row in rows]
        p_orientation, readings = forward(grid)
        rd = readings[int(p_orientation.argmax())]
        x = rd["inputs"]
        got = dict(groups=[[c for c in range(len(head)) if g[c] > 0.5] for g in rd["groups"]],
                   total=[c for c in range(len(head)) if rd["total"][c] > 0.5],
                   ordered=x[IN("ordered_labels")] > 0.5, square=x[IN("square")] > 0.5, wide=x[IN("orders")] >= 2, whole=x[IN("whole")] > 0.95, parts=x[IN("parts")] > 0.5,
                   shares=x[IN("shares")] > 0.5, reciprocal=x[IN("reciprocal")] > 0.8)
        bad = {k: got[k] for k in want if got[k] != want[k]}
        wrong += bool(bad)
        print(f"{desc:36s} " + ", ".join(f"{k} = {got[k]}" for k in want) + (f"  <-- MISMATCH, judged {want}" if bad else ""))
    print(f"measures: {len(tables) - wrong}/{len(tables)} agree")

    print("\n== ties: could another column be the axis, or the colour? the mean or the spread? ==")
    prods, chans = ["Pens", "Ink", "Paper", "Glue", "Tape"], ["web", "shop", "phone", "post"]
    val = lambda *k: round(20 + 300 * jig[sum(7 * i + 3 * i * i for i in k) % 9] + sum(k), 1)
    cross = lambda *lists: [list(t) for t in itertools.product(*lists)]
    ties = [
        ("4 regions x 5 products: either is the axis", ["region", "product", "revenue"],
         [[a, b, val(i)] for i, (a, b) in enumerate(cross(names[:4], prods))], dict(axis=True, colour=False)),
        ("8 months x 4 regions: the date is the axis", ["month", "region", "revenue"],
         [[a, b, val(i)] for i, (a, b) in enumerate(cross(months, names[:4]))], dict(axis=False, colour=False)),
        ("8 months x 3 regions x 4 channels: either is the colour", ["month", "region", "channel", "revenue"],
         [[a, b, c, val(i)] for i, (a, b, c) in enumerate(cross(months, names[:3], chans))], dict(axis=False, colour=True)),
        ("8 months x 3 regions x 12 stores: 12 are no colours", ["month", "region", "store", "revenue"],
         [[a, b, c, val(i)] for i, (a, b, c) in enumerate(cross(months, names[:3], [f"Store {chr(65 + k)}x" for k in range(12)]))],
         dict(axis=False, colour=False)),
        ("8 areas within 3 countries: the country could be the colour", ["country", "area", "staff"],
         [[["Aland", "Borland", "Corland"][i % 3], n, val(i)] for i, n in enumerate(names)], dict(colour=True)),
        ("4 regions x 5 products, revenue set by the product", ["region", "product", "revenue"],
         [[a, b, 100 * (prods.index(b) + 1) + jig[i % 9]] for i, (a, b) in enumerate(cross(names[:4], prods))],
         dict(axis=True, strong=True)),
        ("5 products x 4 regions, revenue set by the product", ["product", "region", "revenue"],
         [[a, b, 100 * (prods.index(a) + 1) + jig[i % 9]] for i, (a, b) in enumerate(cross(prods, names[:4]))],
         dict(axis=True, strong=False)),
        ("8 months, each with the day its period closed", ["month", "closed", "revenue"],
         [[m, f"{m}-28", val(i)] for i, m in enumerate(months)], dict(axis=False)),
        ("4 regions x 5 products x 4 channels: three candidates", ["region", "product", "channel", "revenue"],
         [[a, b, c, val(i)] for i, (a, b, c) in enumerate(cross(names[:4], prods, chans))], dict(axis=True, third=True)),
        ("months and nothing else", ["month", "revenue"], [[m, val(i)] for i, m in enumerate(months)],
         dict(axis=False, colour=False)),
        # mean or spread
        ("2 groups of 40 measurements: the spread", ["group", "value"],
         [[g, round(50 + 20 * k + 37 * ((i * 7919) % 97) / 97, 2)] for k, g in enumerate(["treated", "control"]) for i in range(40)],
         dict(spread=True, other=True)),
        ("3 groups of 10: between mean and spread", ["group", "value"],
         [[g, round(50 + 20 * k + 37 * ((i * 7919) % 97) / 97, 2)] for k, g in enumerate(["a", "b", "c"]) for i in range(10)],
         dict(spread=False, other=True)),
        ("4 regions, 5 rows each: the mean", ["region", "revenue"], [[names[i % 4], val(i)] for i in range(20)],
         dict(spread=False, other=False)),
        ("30 groups of 40 measurements: too many panels", ["group", "value"],
         [[f"site {k}", round(50 + k + 37 * ((i * 7919) % 97) / 97, 2)] for k in range(30) for i in range(40)],
         dict(spread=False, other=False)),
        ("2 groups of 40 answers on a scale of 1 to 5: nothing to bin", ["group", "answer"],
         [[g, 1 + (i * 7 + k) % 5] for k, g in enumerate(["treated", "control"]) for i in range(40)], dict(spread=False, other=False)),
        ("2 groups x 2 sexes, 40 measurements each: more keys than one", ["group", "sex", "value"],
         [[g, s_, round(50 + 37 * ((i * 7919) % 97) / 97, 2)] for g in ["treated", "control"] for s_ in ["f", "m"] for i in range(40)],
         dict(spread=False, other=False)),
    ]
    wrong = 0
    for desc, head, rows, want in ties:
        grid = [head] + [[str(v) for v in row] for row in rows]
        p_orientation, readings = forward(grid)
        reading = readings[int(p_orientation.argmax())]
        x = reading["inputs"]
        got = dict(axis=x[IN("axis_tie")] >= 0.2, colour=x[IN("colour_tie")] >= 0.2, strong=x[IN("axis_tie")] >= 0.4, third=x[IN("axis2_tie")] >= 0.2,
                   spread=reading["spread"], other=x[IN("spread_tie")] >= 0.2)
        bad = {k: got[k] for k in want if got[k] != want[k]}
        wrong += bool(bad)
        print(f"{desc:60s} axis {x[IN("axis_tie")]:.2f} {x[IN("axis2_tie")]:.2f} {x[IN("axis3_tie")]:.2f}, colour {x[IN("colour_tie")]:.2f} {x[IN("colour2_tie")]:.2f}, {'spread' if got['spread'] else 'mean'}, the other {x[IN("spread_tie")]:.2f}" + (f"  <-- MISMATCH, judged {want}" if bad else ""))
    print(f"ties: {len(ties) - wrong}/{len(ties)} agree")

    # What the numbers and the titles say without a name to go by.
    print("\n== found by value: positions, hours of the day, cross tables written wide ==")
    towns = ["Vilnius", "Kaunas", "Riga", "Tallinn", "Tartu", "Warsaw", "Gdansk", "Minsk"]
    north = [54.6872, 54.8985, 56.9496, 59.4370, 58.3780, 52.2297, 54.3520, 53.9006]
    east = [25.2797, 23.9036, 24.1052, 24.7536, 26.7290, 21.0122, 18.6466, 27.5590]
    west = [-87.6298, -95.3698, -104.9903, -112.0740, -84.3880, -93.2650, -97.7431, -90.0715]
    up = [41.8781, 29.7604, 39.7392, 33.4484, 33.7490, 44.9778, 30.2672, 29.9511]
    days = [f"2025-03-{d:02d}" for d in range(1, 6)]
    found = [
        ("towns with two unnamed columns of fine decimals", ["town", "y", "x", "sales"],
         [[t, north[i], east[i], round(20 + 300 * jig[i])] for i, t in enumerate(towns)], dict(place=(1, 2))),
        ("the longitude first, where it cannot be a latitude", ["town", "a", "b", "sales"],
         [[t, west[i], up[i], round(20 + 300 * jig[i])] for i, t in enumerate(towns)], dict(place=(2, 1))),
        ("fine readings of a laboratory: they fall into the sea", ["sample", "first", "second", "yield"],
         [[f"S{i + 1}", round(-38.1234 + 3.7 * jig[i], 4), round(-148.5678 + 31 * jig[7 - i], 4), round(20 + 300 * jig[i])]
          for i in range(8)], dict(place=None)),
        ("two rates below one", ["sample", "rate", "share", "yield"],
         [[f"S{i + 1}", round(0.1234 + 0.8 * jig[i], 4), round(0.0567 + 0.9 * jig[7 - i], 4), round(20 + 300 * jig[i])]
          for i in range(8)], dict(place=None)),
        ("the same towns, written to two decimals", ["town", "y", "x", "sales"],
         [[t, round(north[i], 2), round(east[i], 2), round(20 + 300 * jig[i])] for i, t in enumerate(towns)], dict(place=None)),
        ("three rates of exchange by the month, all on land", ["month", "eur", "pln", "sek"],
         [[m, round(54.1234 + jig[i] / 10, 4), round(24.5678 + jig[7 - i] / 10, 4), round(25.4321 + jig[(i + 3) % 8] / 10, 4)]
          for i, m in enumerate(months)], dict(place=None)),
        ("two rates of exchange by the month", ["month", "eur", "pln"],
         [[m, round(54.1234 + jig[i] / 10, 4), round(24.5678 + jig[7 - i] / 10, 4)] for i, m in enumerate(months)], dict(place=None)),
        ("three columns of fine decimals for each town", ["town", "a", "b", "c"],
         [[t, north[i], east[i], round(east[i] + 1.2345, 4)] for i, t in enumerate(towns)], dict(place=None)),
        ("a reading for each hour of five days", ["day", "hour", "temperature"],
         [[d, h, round(5 + 8 * jig[(3 * k + h) % 9] + h / 4, 1)] for k, d in enumerate(days) for h in range(24)], dict(hours=True)),
        ("twelve months of five years", ["year", "month", "temperature"],
         [[y, m, round(5 + 8 * jig[(3 * k + m) % 9] + m / 2, 1)] for k, y in enumerate(range(2020, 2025)) for m in range(1, 13)],
         dict(hours=False)),
        ("thirty sensors on five days", ["day", "sensor", "temperature"],
         [[d, h, round(5 + 8 * jig[(3 * k + h) % 9] + h / 4, 1)] for k, d in enumerate(days) for h in range(1, 31)], dict(hours=False)),
        ("every half hour", ["day", "hour", "temperature"],
         [[d, h / 2, round(5 + 8 * jig[(3 * k + h) % 9] + h / 4, 1)] for k, d in enumerate(days) for h in range(48)], dict(hours=False)),
        ("distances between five towns, a column for each", ["town", *towns[:5]],
         [[a, *[0 if a == b else round(100 + 700 * jig[(3 * i + 5 * k) % 9]) for k, b in enumerate(towns[:5])]]
          for i, a in enumerate(towns[:5])], dict(across=True)),
        ("regions against products, a column for each product", ["region", "Pens", "Ink", "Paper", "Glue"],
         [[a, *[round(100 + 700 * jig[(3 * i + 5 * k) % 9]) for k in range(4)]] for i, a in enumerate(names[:5])], dict(across=False)),
        ("towns with two measures that are named as towns", ["town", "Vilnius", "Riga"],
         [[a, round(100 + 700 * jig[i]), round(100 + 700 * jig[7 - i])] for i, a in enumerate(towns[:5])], dict(across=False)),
    ]
    wrong = 0
    for desc, head, rows, want in found:
        grid = [head] + [[str(v) for v in row] for row in rows]
        p_orientation, readings = forward(grid)
        reading = readings[int(p_orientation.argmax())]
        got = dict(place=reading["place"], hours=reading["inputs"][IN("hours")] > 0.5, across=reading["across"] > 0.5)
        bad = {k: got[k] for k in want if got[k] != want[k]}
        wrong += bool(bad)
        print(f"{desc:54s} " + ", ".join(f"{k} = {got[k]}" for k in want) + (f"  <-- MISMATCH, judged {want}" if bad else ""))
    print(f"found by value: {len(found) - wrong}/{len(found)} agree")

    # Numbers that were handed out, not measured: no chart should add them up.
    print("\n== codes and keys: a zero in front, a number that never repeats though it should ==")
    person = lambda i: f"{'BCDFGHJKLM'[i % 10]}{'aeiou'[i % 5]}{'nrstl'[(i // 5) % 5]}{'aeiou'[(i // 25) % 5]} {'NPRSTVZ'[i % 7]}{'aeiou'[(i // 7) % 5]}{'kmnt'[(i // 35) % 4]}{i}"
    spread_out = lambda i, top: 1 + (i * 7919 + 13) % top                 # unique below 7919 rows where top is no multiple of 7919
    keyed = [
        ("shops with a postal code that opens with a zero", ["shop", "code", "sales"],
         [[f"Shop {t}", f"0{1000 + 37 * i}", round(20 + 300 * jig[i])] for i, t in enumerate(names)], dict(code=False, sales=True)),
        ("the same codes, none with a zero in front", ["shop", "code", "sales"],
         [[f"Shop {t}", f"{11000 + round(30000 * jig[i])}", round(20 + 300 * jig[i])] for i, t in enumerate(names)], dict(code=True, sales=True)),
        ("rates below one: the zero stands before a point", ["shop", "rate", "sales"],
         [[f"Shop {t}", round(0.05 + 0.9 * jig[i], 3), round(20 + 300 * jig[i])] for i, t in enumerate(names)], dict(rate=True, sales=True)),
        ("300 people with a number each out of 2,000, and a year of birth", ["id", "name", "born"],
         [[spread_out(i, 2000), person(i), 1900 + (i * 37) % 90] for i in range(300)], dict(id=False)),
        ("300 songs with their rank in two years, the second near the first", ["name", "rank then", "rank now"],
         [[person(i), 1 + (i * 7) % 300, 1 + ((i * 7) % 300 // 6 * 6 + (5 - (i * 7) % 300 % 6))] for i in range(300)], {"rank now": True}),
        ("300 people and their number, nothing else", ["name", "id"],
         [[person(i), spread_out(i, 2000)] for i in range(300)], dict(id=False)),
        ("300 customers and what each spent, up to a million", ["name", "spent"],
         [[person(i), spread_out(i, 1000000)] for i in range(300)], dict(spent=True)),
        ("30 countries and a share in whole per cent, all different, between 55 and 96", ["name", "share"],
         [[person(i), 55 + (i * 11) % 42] for i in range(30)], dict(share=True)),
        ("40 players and their scores, all different, up to 500", ["name", "score"],
         [[person(i), spread_out(i, 500)] for i in range(40)], dict(score=True)),
        ("300 people and their weight to one decimal, all different", ["name", "weight"],
         [[person(i), spread_out(i, 2000) / 10 + 40] for i in range(300)], dict(weight=True)),
        ("8 towns and their people", ["town", "people"],
         [[t, round(40000 + 500000 * jig[i])] for i, t in enumerate(towns)], dict(people=True)),
    ]
    wrong = 0
    for desc, head, rows, want in keyed:
        grid = [head] + [[str(v) for v in row] for row in rows]
        p_orientation, readings = forward(grid)
        reading = readings[int(p_orientation.argmax())]
        got = {k: bool(reading["measure_w"][head.index(k)] > 0.5) for k in want}
        bad = {k: got[k] for k in want if got[k] != want[k]}
        wrong += bool(bad)
        print(f"{desc:62s} " + ", ".join(f"{k}: {'measure' if got[k] else 'set aside'}" for k in want) + (f"  <-- MISMATCH, judged {want}" if bad else ""))
    print(f"codes and keys: {len(keyed) - wrong}/{len(keyed)} agree")

    print("\n== sentences and stamps: text that is read on the point, a date that describes the names ==")
    said = ["billed per seat and cancelled at any time in the first month", "the price is shown before tax and holds for new customers",
            "includes priority support and a shared workspace for the team", "the limit resets on the first day of every calendar month"]
    tools = ["Postbird", "Inkwell", "Quill", "Huddle", "Vaulty", "Shelf"]
    tiers = ["Free", "Starter", "Team", "Business"]
    plans = [(t, k) for t in tools for k in tiers]
    day = lambda t: f"2025-03-{3 + tools.index(t) % 3:02d}"
    read = [
        ("24 plans with a note for each", ["tool", "plan", "price", "note"],
         [[t, k, round(5 + 60 * jig[i % len(jig)]), f"{said[i % 4]} ({t.lower()} {k.lower()})"] for i, (t, k) in enumerate(plans)],
         dict(dim="tool", colour="plan")),
        ("the note stands first", ["note", "tool", "plan", "price"],
         [[f"{said[i % 4]} ({t.lower()} {k.lower()})", t, k, round(5 + 60 * jig[i % len(jig)])] for i, (t, k) in enumerate(plans)],
         dict(dim="tool", colour="plan")),
        ("four notes that repeat are no colour", ["tool", "plan", "price", "note"],
         [[t, k, round(5 + 60 * jig[i % len(jig)]), said[tiers.index(k)]] for i, (t, k) in enumerate(plans)],
         dict(dim="tool", colour="plan")),
        ("a link for each tool", ["link", "tool", "plan", "price"],
         [[f"https://www.example.com/{t.lower()}/pricing-and-plans", t, k, round(5 + 60 * jig[i % len(jig)])] for i, (t, k) in enumerate(plans)],
         dict(dim="tool")),
        ("8 questions of a survey and nothing else to name the rows", ["question", "agree"],
         [[f"{q} at the place where I work, most of the time", round(20 + 70 * jig[i])] for i, q in enumerate(
             ["I am heard", "I can grow", "I am paid fairly", "I know the plan", "I trust my lead", "I have the tools", "I can rest", "I would stay"])],
         dict(dim="question")),
        ("the day each tool was checked", ["checked", "tool", "plan", "price"],
         [[day(t), t, k, round(5 + 60 * jig[i % len(jig)])] for i, (t, k) in enumerate(plans)], dict(dim="tool")),
        ("the same tools in each of four months", ["month", "tool", "price"],
         [[f"2025-{m:02d}-01", t, round(5 + 60 * jig[(i + m) % len(jig)])] for m in range(1, 5) for i, t in enumerate(tools)], dict(dim="month")),
        ("an order on a day of its own for every row", ["ordered", "customer", "amount"],
         [[f"2025-03-{1 + i:02d}", tools[i % 6], round(5 + 60 * jig[i % len(jig)])] for i in range(24)], dict(dim="ordered")),
    ]
    wrong = 0
    for desc, head, rows, want in read:
        grid = [head] + [[str(v) for v in row] for row in rows]
        p_orientation, readings = forward(grid)
        reading = readings[int(p_orientation.argmax())]
        got = {k: ([*head, None][int(reading[k].argmax())]) for k in want}
        bad = {k: got[k] for k in want if got[k] != want[k]}
        wrong += bool(bad)
        print(f"{desc:62s} " + ", ".join(f"{k}: {got[k]}" for k in want) + (f"  <-- MISMATCH, judged {want}" if bad else ""))
    print(f"sentences and stamps: {len(read) - wrong}/{len(read)} agree")


if __name__ == "__main__":
    main()
