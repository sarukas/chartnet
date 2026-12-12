"""Hand-wired input network: from text as it was pasted to a clean table.

Data arrives in many spellings. This network decides which spelling it is,
and one cleanup function then rewrites every cell from those decisions:

    format         lines of JSON objects, or delimited text: the share of
                   lines that open and close with a brace
    delimiter      comma, semicolon, tab or pipe: a recurrent cell counts
                   each candidate per line, outside quotes, and a head
                   picks the one that every line has equally often
    cell encoder   characters -> embedding -> convolution -> pooling -> MLP:
                   is the cell a number if the point is the decimal sign?
                   if the comma is? does it carry a label, before or after?
                   is it wrapped in quotes? is it a word for "no value"?
    decimal sign   one decision for the table: a cell that is a number
                   under one reading only is evidence for that reading
    units          a label on a number counts if its line agrees on it:
                   an equality attention counts the distinct labels of
                   each column and each row

The cleanup turns a "no value" cell into an empty one, a number into
digits with a point, and strips wrapping quotes. The labels it takes off
the numbers are reported per column and row, for the titles of a chart.
The type network then reads the clean table.

Run this file to judge the delimiter, the cells, the decimal sign, the
units and the cleanup as a whole.
"""
import csv
import io
import json
import unicodedata
from decimal import Decimal

import numpy as np

import vocab
from layers import Layer, merge, r, read_out, softmax
from type_net import FOLD, FP_CHAR, FP_DIM, FP_POSITIONS, FP_POS, count_distinct

G = 6.0

# ---- characters -----------------------------------------------------------
CHANNELS = ["digit", "letter", "dot", "comma", "space", "dash", "plus", "slash", "colon", "quote", "other", "paren"]
CH = {c: i for i, c in enumerate(CHANNELS)}
SIGNS = {".": "dot", ",": "comma", " ": "space", "\t": "space", "-": "dash", "+": "plus", "/": "slash",
         ":": "colon", '"': "quote", "'": "quote", "`": "quote", "(": "paren", ")": "paren"}
CHAR_EMB = np.zeros((128, len(CHANNELS)))
for code in range(1, 128):
    ch = chr(code)
    CHAR_EMB[code, CH["digit" if ch.isdigit() else "letter" if ch.isalpha() else SIGNS.get(ch, "other")]] = 1
CHAR_EMB[0, CH["letter"]] = 1           # row 0: every other character outside ASCII

# Characters outside ASCII that are a spelling of an ASCII one.
SAME_AS = {**dict.fromkeys("\u00a0\u202f\u2009\u2007", " "), **dict.fromkeys("\u2212\u2013", "-"),
           **dict.fromkeys("\u201c\u201d\u201e\u00ab\u00bb", '"'), **dict.fromkeys("\u2018\u2019\u201a", "'")}


def char_index(c):
    """The row of the embedding for a character. Code, not network: it
    turns a character into an index. A currency sign takes the row of $."""
    if ord(c) < 128:
        return ord(c)
    if c in SAME_AS:
        return ord(SAME_AS[c])
    return ord("$") if unicodedata.category(c) == "Sc" else 0


# ---- delimiter head -------------------------------------------------------
DELIMITERS = [",", ";", "\t", "|", " "]
DELIMITER_NAMES = ["comma", "semicolon", "tab", "pipe", "space"]
# When two candidates fit equally well: a tab or a semicolon is rare inside
# a value, a comma is common (1,5;2,3 is two cells, not three). A space is
# in most values, so it is the delimiter only where nothing else fits.
DELIMITER_BIAS = np.array([0.0, 0.1, 0.15, 0.05, -0.3])
MAX_LINES = 200

SAME1 = Layer(["count", "first"])   # does a line have a delimiter as often as the first line: more, fewer, at all
SAME1.unit("more", {"count": 1, "first": -1})
SAME1.unit("fewer", {"count": -1, "first": 1})
SAME1.at_least("present", {"count": 1}, 1)
SAME1.freeze()
SAME2 = Layer(SAME1.names)   # as many as the first line, and at least one
SAME2.unit("same", {"more": -1, "fewer": -1}, 1)           # as many as the reference line
SAME2.unit("present", r("present"))
SAME2.freeze()
FITS = Layer(["same", "present"])   # a delimiter fits if the lines agree on its count
FITS.unit("fits", {"same": 1, "present": 1}, -1)           # every line has it, and equally often
FITS.freeze()


def count_delimiters(text):
    """A gated recurrent cell over the characters. Its state is whether a
    quote is open, and one count per candidate for the current line:

        open   <- open + quote - 2 * open * quote
        count  <- count + candidate * (1 - open)

    A line break outside quotes closes the line. Returns one row of counts
    per line that is not blank."""
    lines, counts, open_, blank = [], np.zeros(len(DELIMITERS)), 0.0, True
    for c in text:
        quote = float(c == '"')
        open_ = open_ + quote - 2 * open_ * quote
        if c in "\r\n" and open_ < 0.5:
            if not blank:
                lines.append(counts)
                if len(lines) == MAX_LINES:
                    break
            counts, blank = np.zeros(len(DELIMITERS)), True
            continue
        counts = counts + np.array([c == d for d in DELIMITERS]) * (1 - open_)
        blank = blank and c.isspace()
    else:
        if not blank:
            lines.append(counts)
    return np.array(lines).reshape(-1, len(DELIMITERS))


def delimiter(text):
    """Probabilities over DELIMITERS. The reference line is the second, the
    first line of values: a header may be one name short (see split)."""
    counts = count_delimiters(text)
    if len(counts) == 0:
        return softmax(G * DELIMITER_BIAS)
    z = []
    for d in range(len(DELIMITERS)):
        per_line = SAME2(SAME1(np.stack([counts[:, d], np.full(len(counts), counts[min(1, len(counts) - 1), d])], axis=1)))
        z.append(FITS(per_line.mean(axis=0))[0])           # mean pooling over the lines
    return softmax(G * (np.array(z) + DELIMITER_BIAS))


# ---- format head --------------------------------------------------------------
# JSON, one object per line or one array of objects, against delimited text.
FORMAT = ["delimited", "json"]
FORMAT1 = Layer(["objects", "array"])   # JSON or delimited text
FORMAT1.ramp("objects", {"objects": 1}, 0.85, 20.0)       # nearly every line is {...}
FORMAT1.unit("array", {"array": 1})                        # or the whole text is [...]
FORMAT1.freeze()
FORMAT_W = read_out(FORMAT1, [{}, merge(r("objects", 2 * G), {"array": 2 * G})])
FORMAT_B = np.array([0.0, -G])


def text_format(text):
    """Probabilities over FORMAT."""
    lines = [l.strip() for l in text.splitlines()[:MAX_LINES] if l.strip()]
    objects = np.mean([l[0] == "{" and l.rstrip(",")[-1:] == "}" for l in lines]) if lines else 0.0
    whole = text.strip()
    array = float(whole[:1] == "[" and whole[-1:] == "]")
    return softmax(FORMAT_W @ FORMAT1(np.array([objects, array])) + FORMAT_B)


def number_text(v):
    """A number as digits with a point, never with an exponent."""
    t = repr(v)
    t = format(Decimal(t), "f") if "e" in t else t
    return t[:-2] if t.endswith(".0") else t


def cell_text(v):
    if v is None:
        return ""
    if isinstance(v, bool):
        return "true" if v else "false"
    if isinstance(v, (int, float)):
        return number_text(v)
    return v if isinstance(v, str) else json.dumps(v, separators=(",", ":"), ensure_ascii=False)


def grid_from_records(records):
    """Objects with named values -> a rectangle of text: the names, then one
    row per object. This is also the way in for the result of a query."""
    names = list(dict.fromkeys(k for rec in records for k in rec))
    return [names] + [[cell_text(rec.get(k)) for k in names] for rec in records]


def parse_json(text):
    """The objects in the text, or None if it does not parse. Code: the head
    has decided that it is JSON."""
    try:
        whole = json.loads(text)
        records = whole if isinstance(whole, list) else [whole]
    except ValueError:
        try:
            records = [json.loads(l.strip().rstrip(",")) for l in text.splitlines() if l.strip()]
        except ValueError:
            return None
    return records if records and all(isinstance(rec, dict) for rec in records) else None


# ---- cell encoder -----------------------------------------------------------
TAPS = 8          # one position before a spot, seven from it on
FILTERS, FILTER_BIAS, FILTER_OUT = [], [], []


def conv_filter(out, taps, bias):
    w = np.zeros((TAPS, len(CHANNELS)))
    for pos, channels in taps.items():
        for c, v in channels.items():
            w[pos, CH[c]] = v
    FILTERS.append(w)
    FILTER_BIAS.append(bias)
    FILTER_OUT.append(out)


D, ND, LABEL = {"digit": 1}, {"digit": -1}, {"letter": 1, "other": 1}
EDGE = {c: -200 for c in CHANNELS}                         # the padding has no class
conv_filter("groups", {0: ND, 1: D}, 0)                     # a run of digits starts here
# a minus that opens a number:  -12  -$40   but not 18-24 or A-12
conv_filter("lead_minus", {0: {"digit": -1, "letter": -1, "other": -1}, 1: {"dash": 1}, 2: D}, -1)
conv_filter("lead_minus", {0: {"digit": -1, "letter": -1, "other": -1}, 1: {"dash": 1}, 2: {"other": 1}, 3: D}, -2)
conv_filter("late_sign", {1: D, 2: {"dash": 1, "plus": 1}}, -1)           # 65+  18-24
# Three more ways to write a number below zero: a minus after the currency sign, a minus at the end, and
# brackets around the number, as accounts have them.                       $-40   40-   (40)   ($40)
conv_filter("lead_minus", {0: EDGE, 1: {"other": 1}, 2: {"dash": 1}, 3: D}, -2)
conv_filter("trail_minus", {1: D, 2: {"dash": 1}, 3: EDGE}, -1)
conv_filter("bracketed", {0: EDGE, 1: {"paren": 1}, 2: D}, -1)
conv_filter("bracketed", {0: EDGE, 1: {"paren": 1}, 2: {"other": 1}, 3: D}, -2)
# an apostrophe between digits with exactly three after it separates thousands   1'204
conv_filter("tick", {1: D, 2: {"quote": 1}, 3: D, 4: D, 5: D, 6: ND}, -4)
# A separator of thousands has three digits after it. One with 1, 2 or 4
# digits after it is a decimal sign, or no number at all.
for sep in ("comma", "dot", "space"):
    S = {sep: 1}
    conv_filter(f"{sep}_short", {1: D, 2: S, 3: D, 4: ND}, -2)
    conv_filter(f"{sep}_short", {1: D, 2: S, 3: D, 4: D, 5: ND}, -3)
    conv_filter(f"{sep}_short", {1: D, 2: S, 3: D, 4: D, 5: D, 6: D}, -5)
for sep in ("comma", "dot"):
    conv_filter(f"{sep}_open", {1: D, 2: {sep: 1}, 3: ND}, -1)            # nothing after it:  12,
conv_filter("inner_space", {1: D, 2: {"space": 1}, 3: D}, -2)             # 1 204
# where a label meets the number: after it (12 kg, 40€) or before it (EUR 40, $40)
conv_filter("label_after", {1: D, 2: LABEL}, -1)
conv_filter("label_after", {1: D, 2: {"space": 1}, 3: LABEL}, -2)
conv_filter("label_before", {1: LABEL, 2: D}, -1)
conv_filter("label_before", {1: LABEL, 2: {"space": 1}, 3: D}, -2)
conv_filter("label_before", {1: {"other": 1}, 2: {"dash": 1}, 3: D}, -2)       # $-40
conv_filter("opens_quoted", {0: EDGE, 1: {"quote": 1}}, 0)
conv_filter("closes_quoted", {1: {"quote": 1}, 2: EDGE}, 0)
FILTERS, FILTER_BIAS = np.array(FILTERS), np.array(FILTER_BIAS)
CONV_OUT = list(dict.fromkeys(FILTER_OUT))
CONV_POOL = np.array([[out == name for out in FILTER_OUT] for name in CONV_OUT], dtype=float)


def fingerprint(text, keep):
    """The fingerprint of the kept characters of a text, without case."""
    fp, t = np.zeros(FP_DIM), 0
    for c, k in zip(text, keep):
        if k:
            code = ord(c) if ord(c) < 128 else 128 + ord(c) % 128
            fp += FP_CHAR[FOLD[code]] * FP_POS[t % FP_POSITIONS]
            t += 1
    return fp


# Two memories, read by the equality attention of the type network: the
# words for "no value", and the currencies.
ALL = lambda text: [True] * len(text)
NULL_MEMORY = np.array([fingerprint(w, ALL(w)) for w in vocab.NULLS])
CURRENCY_MEMORY = np.array([fingerprint(w, ALL(w)) for w in vocab.CURRENCIES])
# A third memory holds the multipliers, each with a value: the power of ten
# it stands for. The attention that finds the word also reads its power.
MULTIPLIER_MEMORY = np.array([fingerprint(w, ALL(w)) for w in vocab.MULTIPLIERS])
MULTIPLIER_POWER = np.array([float(p) for p in vocab.MULTIPLIERS.values()])
MULTIPLIER_SURE = np.array([float(w in vocab.SURE_MULTIPLIERS) for w in vocab.MULTIPLIERS])


def attend(memory, fp):
    """The equality score of a fingerprint against each entry of a memory."""
    return np.maximum(1 - ((memory - fp) ** 2).sum(axis=1), 0)


def recall(memory, fp):
    return float(attend(memory, fp).sum())


POOLED = CHANNELS + CONV_OUT + ["null", "currency", "mult", "sure"]
I1 = Layer(POOLED)                                         # layer 1: "at least k" detectors
for name, weights, k in [
        ("any", {c: 1 for c in CHANNELS}, 1), ("digit", {"digit": 1}, 1), ("label", LABEL, 1),
        ("dots2", {"dot": 1}, 2), ("commas2", {"comma": 1}, 2), ("dashes2", {"dash": 1}, 2),
        ("slash", {"slash": 1}, 1), ("colon", {"colon": 1}, 1), ("late_sign", {"late_sign": 1, "trail_minus": -1}, 1),
        # digit groups that a point, a comma or a space between digits does not explain
        ("loose_groups2", {"groups": 1, "dot": -1, "comma": -1, "inner_space": -1, "tick": -1}, 2),
        ("comma_short", {"comma_short": 1}, 1), ("comma_open", {"comma_open": 1}, 1),
        ("dot_short", {"dot_short": 1}, 1), ("dot_open", {"dot_open": 1}, 1),
        ("space_short", {"space_short": 1}, 1),
        ("after", {"label_after": 1}, 1), ("after2", {"label_after": 1}, 2),
        ("before", {"label_before": 1}, 1), ("before2", {"label_before": 1}, 2),
        ("opens", {"opens_quoted": 1}, 1), ("closes", {"closes_quoted": 1}, 1),
        ("null", {"null": 1}, 1), ("currency", {"currency": 1}, 1), ("mult", {"mult": 1}, 1), ("sure", {"sure": 1}, 1), ("minus", {"lead_minus": 1, "trail_minus": 1, "bracketed": 1}, 1)]:
    I1.at_least(name, weights, k)
I1.freeze()

I2 = Layer(I1.names)                                       # layer 2: AND gates
NOT_A_NUMBER = merge(r("slash", -1), r("colon", -1), r("dashes2", -1), r("late_sign", -1),
                     r("loose_groups2", -1), r("space_short", -1))
# A number if the point is the decimal sign: one point at most, and every comma has three digits after it.
I2.unit("point", merge(r("digit"), NOT_A_NUMBER, r("dots2", -1), r("comma_short", -1), r("comma_open", -1)))
# A number if the comma is: one comma at most, and every point has three digits after it.
I2.unit("comma", merge(r("digit"), NOT_A_NUMBER, r("commas2", -1), r("dot_short", -1), r("dot_open", -1)))
I2.unit("bare", r("label", -1), 1)                         # digits and signs only
I2.unit("suffix", merge(r("after"), r("after2", -1), r("before", -1)))               # 12 kg
I2.unit("prefix", merge(r("before"), r("before2", -1), r("after", -1), r("currency")), -1)   # EUR 40
# a currency before the number and a multiplier after it:  $3.5M
I2.unit("both", merge(r("before"), r("before2", -1), r("after"), r("after2", -1), r("currency"), r("mult")), -3)
I2.unit("mult", r("mult"))
I2.unit("sure", r("sure"))
I2.unit("null", r("null"))
I2.unit("value", merge(r("any"), r("null", -1)))
I2.unit("wrapped", merge(r("opens"), r("closes")), -1)
I2.unit("minus", r("minus"))
I2.freeze()

I3 = Layer(I2.names)                                       # layer 3: the readings of the cell
for sign, other in (("point", "comma"), ("comma", "point")):
    I3.unit(f"bare_{sign}", {sign: 1, "bare": 1}, -1)
    I3.unit(f"labelled_{sign}", {sign: 1, "suffix": 1, "prefix": 1, "both": 1}, -1)
    I3.unit(f"only_{sign}", {sign: 1, other: -1})          # a number under this reading and not under the other
for name in ["null", "value", "wrapped", "minus", "mult", "sure"]:
    I3.unit(name, {name: 1})
I3.unit("tail", {"suffix": 1, "both": 1})                  # a label stands after the number
I3.freeze()
CELL_OUT = I3.names
OUT = {name: i for i, name in enumerate(CELL_OUT)}


def is_label(classes):
    return [CHANNELS[k] in ("letter", "other") for k in classes]


def after_digit(classes):
    """Per character: has a digit come before it? A one-bit state, set by the first digit."""
    seen, out = False, []
    for k in classes:
        out.append(seen)
        seen = seen or CHANNELS[k] == "digit"
    return out


def encode_cell(text):
    """Returns the values of CELL_OUT, the fingerprint of the cell's label,
    and the power of ten of a multiplier after the number."""
    emb = CHAR_EMB[[char_index(c) for c in text]].reshape(-1, len(CHANNELS))
    classes = emb.argmax(axis=1)
    x = np.zeros((len(text) + TAPS, len(CHANNELS)))
    x[1:1 + len(text)] = emb
    if len(text):
        windows = np.stack([x[t:t + TAPS] for t in range(len(text))])
        conv = np.maximum(np.tensordot(windows, FILTERS, axes=([1, 2], [1, 2])) + FILTER_BIAS, 0).sum(axis=0)
    else:
        conv = np.zeros(len(FILTERS))
    label = fingerprint(text, is_label(classes))
    whole = fingerprint(text, [CHANNELS[k] != "quote" for k in classes])
    # The label is read in two parts, with a state that a digit sets: what
    # stands before the number may be a currency, what stands after it a multiplier.
    late = after_digit(classes)
    front = fingerprint(text, [l and not d for l, d in zip(is_label(classes), late)])
    back = attend(MULTIPLIER_MEMORY, fingerprint(text, [l and d for l, d in zip(is_label(classes), late)]))
    pooled = np.concatenate([emb.sum(axis=0), CONV_POOL @ conv,
                             [recall(NULL_MEMORY, whole), recall(CURRENCY_MEMORY, front), back.sum(), MULTIPLIER_SURE @ back]])
    return I3(I2(I1(pooled))), label, float(MULTIPLIER_POWER @ back)


# ---- decimal sign -----------------------------------------------------------
DECIMAL = ["point", "comma"]
SIGN1 = Layer(["only_point", "only_comma"])   # the decimal sign: point or comma
SIGN1.ramp("comma", {"only_comma": 1, "only_point": -1}, 0.0, 1.0)     # which reading has more cells of its own
SIGN1.freeze()
W_EVIDENCE, W_SEMICOLON = 2 * G, G / 2      # with no evidence: comma in a semicolon file, else point


def decimal_sign(cells, p_semicolon):
    """One decision for the table, from the sum over all cells."""
    h = SIGN1(np.array([cells[:, :, OUT["only_point"]].sum(), cells[:, :, OUT["only_comma"]].sum()]))
    z = W_EVIDENCE * (h[0] - h[1] - 0.5) + W_SEMICOLON * (p_semicolon - 0.5)
    return softmax(np.array([-z, z]))


# ---- units --------------------------------------------------------------------
# A label on a number counts if the line agrees on it: nearly all cells of
# the line are numbers, and their labels are one and the same. The first
# cell of a line may be its name and is left out; of the rest there must be
# two at least, or there is nothing to agree with.
LINE1 = Layer(["share", "labels", "cells"])
LINE1.ramp("most", {"share": 1}, 0.85, 20.0)
LINE1.at_least("several", {"cells": 1}, 2)
LINE1.at_least("one", {"labels": 1}, 1)
LINE1.at_least("two", {"labels": 1}, 2)
LINE1.freeze()
LINE2 = Layer(LINE1.names)   # a line is a header if its cells are labels where the lines below have values
LINE2.unit("agrees", merge(r("most"), r("one"), r("several"), r("two", -1)), -2)
LINE2.freeze()
TAKE1 = Layer(["labelled", "column", "row"])   # a cell of a label row or label column: is it a label to keep
TAKE1.ramp("either", {"column": 1, "row": 1}, 0.5, 1.0)
TAKE1.unit("labelled", {"labelled": 1})
TAKE1.freeze()
TAKE2 = Layer(TAKE1.names)   # keep the label
TAKE2.unit("take", merge(r("either"), {"labelled": 1}), -1)
TAKE2.freeze()


# A multiplier is not a unit: 12k and 3.5M in one column are 12,000 and
# 3,500,000. All of one kind they can stay a unit, and "5 m" may be metres.
# So a line is scaled only where the labels after its numbers are all
# multipliers and the line mixes them: two different ones, or one that has
# no other meaning beside numbers without any.
SCALE1 = Layer(["share", "cells", "labels", "tails", "mult", "sure", "bare"])   # a line of numbers with multipliers: what it holds
SCALE1.ramp("most", {"share": 1}, 0.85, 20.0)
SCALE1.at_least("several", {"cells": 1}, 2)
SCALE1.at_least("two", {"labels": 1}, 2)
SCALE1.at_least("all", {"mult": 1, "tails": -1}, 0)        # every label after a number is a multiplier
SCALE1.at_least("some", {"mult": 1}, 1)
SCALE1.at_least("sure", {"sure": 1}, 1)
SCALE1.at_least("bare", {"bare": 1}, 1)
SCALE1.freeze()
SCALE2 = Layer(SCALE1.names)   # the line is scaled: its multipliers are mixed, with each other or with plain numbers
SCALE2.unit("mixed", merge(r("most"), r("several"), r("all"), r("some"), r("two")), -4)
SCALE2.unit("beside_plain", merge(r("most"), r("several"), r("all"), r("sure"), r("bare")), -4)
SCALE2.freeze()


# A cell lies in a column and in a row, and the two may disagree. Two
# different multipliers in a line settle it. One multiplier beside plain
# numbers gives way where the crossing line agrees on a unit: budgets all
# in k beside head counts stay "12" with the unit k.
APPLY = Layer(["column_mixed", "column_beside", "column_agrees", "row_mixed", "row_beside", "row_agrees"])   # which line decides for a cell
APPLY.unit("column_mixed", {"column_mixed": 1})
APPLY.unit("column_beside", {"column_beside": 1, "row_agrees": -1})
APPLY.unit("row_mixed", {"row_mixed": 1})
APPLY.unit("row_beside", {"row_beside": 1, "column_agrees": -1})
APPLY.freeze()


def line_scales(value, number, labelled, label_fp, tail, mult, sure, bare):
    """One line of cells: are its numbers written with multipliers that must be
    worked out? Returns (mixed, beside plain numbers)."""
    w = np.ones(len(value))
    if len(value) > 1:
        w[0] = 0
    share = (w * number).sum() / max((w * value).sum(), 1.0)
    labels = count_distinct(label_fp, w * labelled)
    return SCALE2(SCALE1(np.array([share, (w * value).sum(), labels, w @ tail, w @ mult, w @ sure, w @ bare])))


def line_agrees(value, number, labelled, label_fp):
    """One line of cells: does it agree on one label?"""
    w = np.ones(len(value))
    if len(value) > 1:
        w[0] = 0
    share = (w * number).sum() / max((w * value).sum(), 1.0)
    labels = count_distinct(label_fp, w * labelled)
    return LINE2(LINE1(np.array([share, labels, (w * value).sum()])))[0]


# ---- the cleanup ------------------------------------------------------------
# What becomes of a character of a number, per reading: kept, or written as a point.
KEEP = read_out({c: i for i, c in enumerate(CHANNELS)}, [{"digit": 1}, {"digit": 1}])
AS_POINT = read_out({c: i for i, c in enumerate(CHANNELS)}, [{"dot": 1}, {"comma": 1}])


def rewrite_number(text, sign, minus):
    emb = CHAR_EMB[[char_index(c) for c in text]]
    keep, point = emb @ KEEP[sign], emb @ AS_POINT[sign]
    return ("-" if minus > 0.5 else "") + "".join(c if k > 0.5 else "." if p > 0.5 else "" for c, k, p in zip(text, keep, point))


def label_of(text, front_only=False):
    """The label on a number; with front_only, what stands before the number: the currency of a scaled value."""
    classes = CHAR_EMB[[char_index(c) for c in text]].argmax(axis=1)
    keep = [not (front_only and late) for late in after_digit(classes)]
    return "".join(c for c, k, f in zip(text, classes, keep) if f and CHANNELS[k] in ("letter", "other", "space")).strip()


def shift_point(number, power):
    """Moves the decimal point of a clean number to the right: 3.5 by 6 is 3500000."""
    minus, digits = number[:1] == "-", number.lstrip("-")
    whole, _, fraction = digits.partition(".")
    fraction = fraction.ljust(power, "0")
    whole, fraction = (whole + fraction[:power]).lstrip("0") or "0", fraction[power:]
    return ("-" if minus else "") + whole + ("." + fraction if fraction else "")


def clean_grid(raw, p_semicolon=0.0):
    """Runs the cell encoder, the decimal head and the unit attention on a
    rectangle of text, and rewrites every cell. Returns the clean rectangle
    and what was decided."""
    raw = [[c.strip() for c in row] for row in raw]
    width = max((len(row) for row in raw), default=0)
    raw = [row + [""] * (width - len(row)) for row in raw]
    info = dict(decimal="point", p_decimal=[1.0, 0.0], nulls=0, numbers=0, quoted=0,
                column_units=[""] * width, row_units=[""] * len(raw))
    if not raw or not width:
        return [], info
    done = {}
    for row in raw:
        for t in row:
            if t not in done:
                done[t] = encode_cell(t)
    cells = np.array([[done[t][0] for t in row] for row in raw])
    label_fp = np.array([[done[t][1] for t in row] for row in raw])
    power = [[done[t][2] for t in row] for row in raw]
    p_decimal = decimal_sign(cells, p_semicolon)
    sign = int(p_decimal.argmax())
    bare, labelled = cells[:, :, OUT[f"bare_{DECIMAL[sign]}"]], cells[:, :, OUT[f"labelled_{DECIMAL[sign]}"]]
    value = cells[:, :, OUT["value"]]
    columns = [line_agrees(value[:, c], bare[:, c] + labelled[:, c], labelled[:, c], label_fp[:, c]) for c in range(width)]
    rows = [line_agrees(value[i], bare[i] + labelled[i], labelled[i], label_fp[i]) for i in range(len(raw))]
    tail, mult, sure = (cells[:, :, OUT[name]] * labelled for name in ("tail", "mult", "sure"))
    scaled_columns = [line_scales(value[:, c], bare[:, c] + labelled[:, c], labelled[:, c], label_fp[:, c],
                                  tail[:, c], mult[:, c], sure[:, c], bare[:, c]) for c in range(width)]
    scaled_rows = [line_scales(value[i], bare[i] + labelled[i], labelled[i], label_fp[i],
                               tail[i], mult[i], sure[i], bare[i]) for i in range(len(raw))]

    out = []
    for i, row in enumerate(raw):
        out.append([])
        for c, text in enumerate(row):
            cell = cells[i, c]
            apply = APPLY(np.array([*scaled_columns[c], columns[c], *scaled_rows[i], rows[i]]))
            by_column, by_row = min(apply[0] + apply[1], 1.0), min(apply[2] + apply[3], 1.0)
            scaled = by_column + by_row > 0.5
            take = TAKE2(TAKE1(np.array([labelled[i, c], columns[c] + by_column, rows[i] + by_row])))[0]
            if cell[OUT["null"]] > 0.5:
                info["nulls"] += 1
                text = ""
            elif bare[i, c] > 0.5 or take > 0.5:
                new = rewrite_number(text, sign, cell[OUT["minus"]])
                if scaled and mult[i, c] > 0.5:
                    new = shift_point(new, round(power[i][c]))
                info["numbers"] += new != text
                if take > 0.5:
                    if columns[c] + by_column > 0.5 and not info["column_units"][c]:
                        info["column_units"][c] = label_of(text, scaled)
                    if rows[i] + by_row > 0.5 and not info["row_units"][i]:
                        info["row_units"][i] = label_of(text, scaled)
                text = new
            elif cell[OUT["wrapped"]] > 0.5:
                info["quoted"] += 1
                text = text[1:-1].strip()
            out[-1].append(text)
    info.update(decimal=DECIMAL[sign], p_decimal=p_decimal.tolist())
    return tidy(out, info)


def tidy(grid, info):
    """Drops the rows that are empty, and the columns that are empty below
    their first cell, now that the words for "no value" are gone: a name
    over nothing is not a column."""
    keep_r = [i for i, row in enumerate(grid) if any(row)]
    below = 1 if len(keep_r) > 1 else 0
    keep_c = [c for c in range(len(grid[0]) if grid else 0) if any(grid[i][c] for i in keep_r[below:])]
    info["row_units"] = [info["row_units"][i] for i in keep_r]
    info["column_units"] = [info["column_units"][c] for c in keep_c]
    return [[grid[i][c] for c in keep_c] for i in keep_r], info


def split(text, delimiter_char):
    """Cuts text into cells at the delimiter, with "..." around a cell that
    holds one. Code: the head has decided what the delimiter is. A first
    line that is one cell short of every other line names the columns after
    the first, as R writes a table with row names: it gets an empty name in
    front."""
    rows = [row for row in csv.reader(io.StringIO(text, newline=""), delimiter=delimiter_char) if row]
    if len(rows) > 1 and all(len(row) == len(rows[0]) + 1 for row in rows[1:]):
        rows[0] = [""] + rows[0]
    return rows


def clean(text):
    """Text as pasted -> (clean rectangle of text, what was decided)."""
    text = text.lstrip("\ufeff")
    p_format = text_format(text)
    records = parse_json(text) if p_format[1] > 0.5 else None
    if records is not None:
        grid, info = clean_grid(grid_from_records(records))
        info.update(format="json", p_format=p_format.tolist())
        return grid, info
    p = delimiter(text)
    d = int(p.argmax())
    grid, info = clean_grid(split(text, DELIMITERS[d]), p_semicolon=p[DELIMITERS.index(";")])
    info.update(format=DELIMITER_NAMES[d], p_format=p.tolist())
    return grid, info


# ---- judging ----------------------------------------------------------------
JUDGED_DELIMITERS = [
    ("a,b,c\n1,2,3\n4,5,6", "comma"), ("a;b;c\n1;2;3\n4;5;6", "semicolon"), ("a\tb\tc\n1\t2\t3", "tab"),
    ("a|b|c\n1|2|3", "pipe"),
    ("name;price\nbolt;1,5\nnut;0,25", "semicolon"),               # decimal commas in a semicolon file
    ("1,5;2,3\n0,5;1,7\n2,2;9,1", "semicolon"),                    # and no header to tell them apart
    ('name,note\n"Smith; John",ok\n"Lee; Ann",ok', "comma"),       # semicolons inside quotes
    ("city\tnote\nVilnius\ta, b, c\nKaunas\td", "tab"),            # commas inside values
    ("a,b\n\n1,2\n\n3,4\n", "comma"),                              # blank lines
    ("month;north;south\r\n2025-01;1.204,50;980,00\r\n2025-02;1.310,00;1.002,25", "semicolon"),
    ("just one column\nof text\nhere", "tab"),                     # nothing to cut: any answer is harmless
    ('a,b\n"line one\nline two",2\nx,3', "comma"),                 # a line break inside quotes
    ('date value\n2013-04-28 135.98\n2013-04-29 147.49', "space"),  # cut by spaces
    ('"East Asia" "Europe"\n"East Asia" 1.6 0.6\n"Europe" 0 2.1', "space"),   # spaces inside quotes, a header one short
    ('"lat","lon"\n"1",18.2,-70.3\n"2",39.1,-84.5\n"3",1.5,2.5', "comma"),      # a header one short
    ("first name, last name, age\nAnn Lee, Smith Jones, 41\nBo Ek, Li Wu, 7", "comma"),  # as many spaces as commas
]
P, C = 0, 1
JUDGED_NUMBERS = [    # text, decimal sign, what the cleanup writes (None: not a bare number)
    ("1234", P, "1234"), ("1,204", P, "1204"), ("1,204,500.25", P, "1204500.25"), ("3.5", P, "3.5"),
    ("-12", P, "-12"), ("+5", P, "5"), (".5", P, ".5"), ("1 204.5", P, "1204.5"), ("1\u00a0204", P, "1204"),
    ("\u221212.5", P, "-12.5"), ("007", P, "007"),
    ("(40)", P, "-40"), ("(1,204.50)", P, "-1204.50"), ("40-", P, "-40"), ("1'204", P, "1204"), ("2'300'000.5", P, "2300000.5"),
    ("5'11", P, None), ("18-24", P, None), ("65+", P, None),
    ("1.204,50", C, "1204.50"), ("12,5", C, "12.5"), ("1.204.500", C, "1204500"), ("-0,25", C, "-0.25"),
    ("1 204,50", C, "1204.50"), ("1.204", C, "1204"), ("1204", C, "1204"),
    ("12,5", P, None), ("1.204,50", P, None), ("1,204.50", C, None), ("1.204.500", P, None),
    ("2024-03-05", P, None), ("05.03.2024", P, None), ("05.03.2024", C, None), ("3/5/2024", P, None),
    ("18-24", P, None), ("65+", P, None), ("10:30", P, None), ("555-123-4567", P, None), ("12 5", P, None),
    ("1e-5", P, None), ("ORD-1007", P, None), ("north", P, None), ("", P, None), ("12 kg", P, None),
]
JUDGED_LABELS = [     # text, is it a number with a label (under the point reading)
    ("12 kg", 1), ("12kg", 1), ("40 EUR", 1), ("40€", 1), ("15%", 1), ("1,204.50 USD", 1), ("-12 kg", 1),
    ("3 stars", 1), ("24h", 1), ("$40", 1), ("$ 40", 1), ("$-40", 1), ("\u20ac-3.5", 1), ("€1,204", 1), ("EUR 40", 1), ("-$40", 1), ("US$ 40", 1), ("$3.5M", 1), ("€12k", 1), ("3.5M", 1),
    ("$3.5 kg", 0), ("x3.5M", 0),
    ("Room 12", 0), ("Store 7", 0), ("Q1", 0), ("v1.2", 0), ("Mar 2024", 0), ("5 Mar 2024", 0), ("A-12", 0),
    ("ORD-1007", 0), ("2024-Q1", 0), ("Q3 2024", 0), ("12 kg 5", 0), ("(40)", 0), ("#12", 0), ("1234", 0),
    ("north", 0), ("1st of 3", 0),
]
JUDGED_NULLS = [("NULL", 1), ("null", 1), ("N/A", 1), ("n/a", 1), ("NA", 1), ("NaN", 1), ("-", 1), ("--", 1),
                ("None", 1), ("nil", 1), ("#N/A", 1), ("?", 1), ("(null)", 1), ("'NULL'", 1), ('"null"', 1),
                ("\\N", 1), ("", 0), ("0", 0), ("no", 0), ("nothing", 0), ("Nan Province", 0), ("-5", 0),
                ("north", 0)]
JUDGED_TABLES = [
    ("semicolons and decimal commas",
     "month;revenue\n2025-01;1.204,50\n2025-02;980,00\n2025-03;1.310,25",
     "semicolon", "comma", [["month", "revenue"], ["2025-01", "1204.50"], ["2025-02", "980.00"], ["2025-03", "1310.25"]],
     ["", ""]),
    ("ambiguous 1.204 in a semicolon file: thousands",
     "a;b\nx;1.204\ny;2.950", "semicolon", "comma", [["a", "b"], ["x", "1204"], ["y", "2950"]], ["", ""]),
    ("ambiguous 1,204 in a tab file: thousands",
     "a\tb\nx\t1,204\ny\t2,950", "tab", "point", [["a", "b"], ["x", "1204"], ["y", "2950"]], ["", ""]),
    ("one decimal comma settles the column",
     "a\tb\nx\t1,204\ny\t12,5", "tab", "comma", [["a", "b"], ["x", "1.204"], ["y", "12.5"]], ["", ""]),
    ("a unit after the number, a currency before it",
     "item,weight,price\nbolt,12 kg,€ 4.50\nnut,3 kg,€ 0.25\nrod,40 kg,€ 12.00",
     "comma", "point", [["item", "weight", "price"], ["bolt", "12", "4.50"], ["nut", "3", "0.25"], ["rod", "40", "12.00"]],
     ["", "kg", "€"]),
    ("labels that differ are not a unit",
     "id,address\n1,12 Main St\n2,4 Oak Ave\n3,7 Elm Rd",
     "comma", "point", [["id", "address"], ["1", "12 Main St"], ["2", "4 Oak Ave"], ["3", "7 Elm Rd"]], ["", ""]),
    ("words for no value, in three spellings",
     "month,revenue\n2025-01,120\n2025-02,NULL\n2025-03,n/a\n2025-04,-\n2025-05,150",
     "comma", "point", [["month", "revenue"], ["2025-01", "120"], ["2025-02", ""], ["2025-03", ""], ["2025-04", ""],
                        ["2025-05", "150"]], ["", ""]),
    ("a column of nothing is dropped",
     "a,b,c\n1,NULL,2\n3,NULL,4", "comma", "point", [["a", "c"], ["1", "2"], ["3", "4"]], ["", ""]),
    ("quotes: around a delimiter, doubled, single, and left over",
     "name,note,n\n\"Smith, John\",\"said \"\"hi\"\"\",'12'\n'Lee', \"plain\",'7'",
     "comma", "point", [["name", "note", "n"], ["Smith, John", 'said "hi"', "12"], ["Lee", "plain", "7"]], ["", "", ""]),
    ("percent after, in every row",
     "segment;share\nA;12,5 %\nB;7,25 %\nC;80,25 %", "semicolon", "comma",
     [["segment", "share"], ["A", "12.5"], ["B", "7.25"], ["C", "80.25"]], ["", "%"]),
    ("records in columns: the row agrees on the unit",
     "month,Jan,Feb,Mar\nrevenue,€10,€12,€13\nweight,5 kg,6 kg,7 kg", "comma", "point",
     [["month", "Jan", "Feb", "Mar"], ["revenue", "10", "12", "13"], ["weight", "5", "6", "7"]], ["", "", "", ""]),
    ("a plain number among numbers with a unit",
     "x,y\na,5 kg\nb,6\nc,7 kg\nd,8 kg\ne,9 kg\nf,10 kg\ng,11 kg", "comma", "point",
     [["x", "y"], ["a", "5"], ["b", "6"], ["c", "7"], ["d", "8"], ["e", "9"], ["f", "10"], ["g", "11"]], ["", "kg"]),
    ("JSON lines: names from the keys, null as no value",
     '{"m":"2025-01","v":3.72,"note":null}\n{"m":"2025-02","v":-0.0093,"note":null}\n{"m":"2025-03","v":1e-7,"note":null}',
     "json", "point", [["m", "v"], ["2025-01", "3.72"], ["2025-02", "-0.0093"], ["2025-03", "0.0000001"]], ["", ""]),
    ("a JSON array, with a key that comes late",
     '[{"a": "x", "n": 1204},\n {"a": "y", "n": 2950, "ok": true}]',
     "json", "point", [["a", "n", "ok"], ["x", "1204", ""], ["y", "2950", "true"]], ["", "", ""]),
    ("text that opens with a brace is not JSON",
     "{draft},n\n{a},1\n{b},2", "comma", "point", [["{draft}", "n"], ["{a}", "1"], ["{b}", "2"]], ["", ""]),
    ("multipliers of two kinds in one column, some with a currency",
     "company,revenue,staff\nA,$12k,40\nB,$3.5M,1.2k\nC,$900,15\nD,$1.25bn,30k", "comma", "point",
     [["company", "revenue", "staff"], ["A", "12000", "40"], ["B", "3500000", "1200"], ["C", "900", "15"], ["D", "1250000000", "30000"]],
     ["", "$", ""]),
    ("one multiplier throughout stays a unit",
     "team,budget\na,12k\nb,15k\nc,9k", "comma", "point", [["team", "budget"], ["a", "12"], ["b", "15"], ["c", "9"]], ["", "k"]),
    ("one multiplier throughout, beside a plain column: still a unit",
     "team,budget,staff\na,12k,40\nb,15k,55\nc,9k,31", "comma", "point",
     [["team", "budget", "staff"], ["a", "12", "40"], ["b", "15", "55"], ["c", "9", "31"]], ["", "k", ""]),
    ("records in columns: the row is scaled",
     "company,A,B,C\nrevenue,12k,3.5M,900\nstaff,40,1200,15", "comma", "point",
     [["company", "A", "B", "C"], ["revenue", "12000", "3500000", "900"], ["staff", "40", "1200", "15"]], ["", "", "", ""]),
    ("m beside plain numbers may be metres",
     "x,length\na,5 m\nb,6\nc,7 m\nd,8 m\ne,9 m\nf,10 m\ng,11 m", "comma", "point",
     [["x", "length"], ["a", "5"], ["b", "6"], ["c", "7"], ["d", "8"], ["e", "9"], ["f", "10"], ["g", "11"]], ["", "m"]),
    ("a multiplier with a decimal comma and one below one",
     "land;einwohner\nA;1,5 Mio\nB;830\nC;0,25 Mio\nD;12,75 Mio\nE;4 Mio\nF;2 Mio\nG;3 Mio", "semicolon", "comma",
     [["land", "einwohner"], ["A", "1500000"], ["B", "830"], ["C", "250000"], ["D", "12750000"], ["E", "4000000"], ["F", "2000000"], ["G", "3000000"]], ["", ""]),
    ("dates and identifiers stay as they are",
     "date;id;v\n05.03.2024;ORD-1007;1,5\n06.03.2024;ORD-1008;2,5", "semicolon", "comma",
     [["date", "id", "v"], ["05.03.2024", "ORD-1007", "1.5"], ["06.03.2024", "ORD-1008", "2.5"]], ["", "", ""]),
]


def main():
    wrong = 0
    for text, label in JUDGED_DELIMITERS:
        p = delimiter(text)
        got = DELIMITER_NAMES[int(p.argmax())]
        wrong += got != label
        print(f"{text[:34]!r:40s} {got:10s} {p.max():.2f}" + ("" if got == label else f"  <-- MISMATCH, judged {label}"))
    print(f"delimiters: {len(JUDGED_DELIMITERS) - wrong}/{len(JUDGED_DELIMITERS)} agree\n")

    wrong = 0
    for text, sign, want in JUDGED_NUMBERS:
        cell, *_ = encode_cell(text)
        got = rewrite_number(text, sign, cell[OUT["minus"]]) if cell[OUT[f"bare_{DECIMAL[sign]}"]] > 0.5 else None
        wrong += got != want
        if got != want:
            print(f"  {text!r} with decimal {DECIMAL[sign]}: {got!r}, judged {want!r}  <-- MISMATCH")
    print(f"numbers: {len(JUDGED_NUMBERS) - wrong}/{len(JUDGED_NUMBERS)} agree")
    wrong = 0
    for text, want in JUDGED_LABELS:
        got = encode_cell(text)[0][OUT["labelled_point"]]
        wrong += abs(got - want) > 1e-6
        if abs(got - want) > 1e-6:
            print(f"  label on {text!r}: {got:.2f}, judged {want}  <-- MISMATCH")
    print(f"labels: {len(JUDGED_LABELS) - wrong}/{len(JUDGED_LABELS)} agree")
    wrong = 0
    for text, want in JUDGED_NULLS:
        got = encode_cell(text)[0][OUT["null"]]
        wrong += abs(got - want) > 1e-6
        if abs(got - want) > 1e-6:
            print(f"  no value {text!r}: {got:.2f}, judged {want}  <-- MISMATCH")
    print(f"words for no value: {len(JUDGED_NULLS) - wrong}/{len(JUDGED_NULLS)} agree\n")

    wrong = 0
    for desc, text, d, sign, want, units in JUDGED_TABLES:
        grid, info = clean(text)
        got = (info["format"], info["decimal"], grid, info["column_units"])
        ok = got == (d, sign, want, units)
        wrong += not ok
        print(f"{desc:52s} {info['format']:9s} {max(info['p_format']):.2f}  {info['decimal']:5s} "
              f"{max(info['p_decimal']):.2f}" + ("" if ok else f"  <-- MISMATCH\n   got  {got}\n   want {(d, sign, want, units)}"))
    print(f"tables: {len(JUDGED_TABLES) - wrong}/{len(JUDGED_TABLES)} agree")


if __name__ == "__main__":
    main()
