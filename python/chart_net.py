"""Hand-wired chart network and its judging harness.

No training loop. Every weight below was chosen by hand so that the
network computes a soft version of a small decision procedure. Its
output is eight groups of logits ("heads"), each a softmax over the
allowed values of one part of a Vega-Lite spec:

    mark                bar | line | text
    dimension.channel   y | x
    dimension.type      nominal | ordinal | temporal | quantitative
    measure.aggregate   none | mean
    color               none | series | measures
    facet1              none | row | nested row | column
    facet2              none | column
    sort                none | ascending | -measure

The dimension is the column that the measure is shown against. A time
series is a line with the dimension on x. A snapshot (one result split
by a dimension) is horizontal bars: the dimension on y, the measure on x.
A single value, with nothing to split it by, is shown as text.

Colour splits the chart by a second dimension. In a long table that is
a series column (month, region, revenue); in a wide table it is the
measure columns themselves (month, north, south, east).

Facets split it into panels by a third and a fourth. A page scrolls, so
panels go down the page (rows) unless there are few of them and they are
bars, which compare best side by side (columns). A nested row is a
parent level of the dimension: each panel has its own axis, with only
the children of that parent.

The harness measures the network against (a) the crisp reference rule it
was compiled from and (b) a suite of cases labelled by judgement, so
the weights can be tweaked by inspection.
"""
import itertools

import numpy as np

from layers import Layer, join, merge, r, read_out
from limits import MAX_COLOURS, MAX_FACET_COLUMNS, OWN_NAMES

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
    "series",           # a colour column was found
    "series_distinct",  # distinct values of the colour column
    "key_repeats",      # rows minus distinct (dimension, colour, facets) keys
    "measures",         # number of measure columns
    "facet1",           # a first facet column was found
    "facet1_distinct",  # its distinct values
    "facet1_nested",    # it is a parent level of the dimension
    "facet2",           # a second facet column was found
    "ordered_labels",   # share of dimension labels with a digit or a month in them
    "negative",         # share of measure cells below zero
    "series_ordered",   # share of the colour column's labels with a digit or a month in them
    "measures_ordered", # the same for the names of the measure columns
    "cloud",            # the first measure jumps between neighbouring values of the dimension, one row per value
    "together",         # the largest number of measure columns that share one axis
    "groups",           # number of axes the measure columns need: 1 if they all lie near each other
    "square",           # the dimension and the colour hold the same set of values: a cross table
    "orders",           # powers of ten between the smallest and the largest value of the first measure; 0 if any is not above zero
    "whole",            # share of the measure cells that are whole numbers: counts add up
    "parts",            # a measure column is the sum of others, in every row
    "shares",           # the values add up to the same total for every dimension value, or in every row
    "reciprocal",       # a cross table of ratios: the value from A to B times the value from B to A is 1
    "axis_tie",         # the probability of the runner-up for the dimension: 0.5 if two columns are as good
    "axis2_tie",        # the same for the second runner-up
    "axis3_tie",        # and for the third
    "colour_tie",       # the probability of the first facet as the colour
    "colour2_tie",      # and of the second facet
    "spread_tie",       # the probability of the other reading of one measure in groups: the spread, or the mean
    "span",             # exactly two measures, and the first is never above the second: a start and an end
    "position",         # a latitude and a longitude were found: the rows are places
    "geo",              # the dimension is a place by its name: a country or a state
    "floor",            # the smallest value of the first measure over its largest; 0 if any is not above zero
    "hours",            # the colour column holds the hour of the day, beside a date on the axis
    "skew",             # how lopsided the first measure is: 0 for a bell, 2 and more for incomes or waiting times
    "reach",            # powers of ten between the largest size of a value of the first measure and the size one value in ten lies below, zeros left out; 0 if all are above zero
]
PLACEMENTS = ["axis", "axis2", "axis3", "colour", "colour2", "spread"]
CLOSE = 0.2         # a runner-up with 1 chance in 5 is worth showing
TOLERANCE = 0.005   # 1 repeat per 200 rows is not yet "values repeat"

# Layer 1 (ReLU): ramps and flags. A ramp is a pair of units, relu(z + .5)
# and relu(z - .5), whose difference clamps z + .5 to [0, 1]. Steps on the
# same count share units.
L1 = Layer(INPUTS, share=True)
L1.at_least("enough_dates", {"distinct": 1}, 4)             # dates read as a series from 4 points
L1.ramp("enough_numbers", {"distinct": 1}, 11.5, 0.5)       # numbers need 12 to read as a curve; 11 is a near miss
L1.at_least("several", {"distinct": 1}, 2)
L1.at_least("cloud_points", {"distinct": 1}, 12)            # a scatter needs 12 points; a step, not a slope
L1.at_least("repeats", {"repeats": 1, "rows": -TOLERANCE}, 1)       # values of the dimension repeat
L1.at_least("most_repeat", {"repeats": 1, "rows": -(1 - OWN_NAMES)}, 1)      # fewer names than 6 for 10 rows
L1.at_least("key_repeats", {"key_repeats": 1, "rows": -TOLERANCE}, 1)  # several rows fall on one mark
L1.at_least("some_measures", {"measures": 1}, 1)            # with no measure at all, the rows are counted
L1.at_least("several_measures", {"measures": 1}, 2)
L1.at_least("over2_measures", {"measures": 1}, 3)           # a scatter needs exactly 2 measures, bubbles 3
L1.at_least("over3_measures", {"measures": 1}, 4)
# What shares an axis can be shown as colours on it. Measures on scales of their
# own (a rate and a head count) still make a scatter, but not a set of lines.
L1.at_least("several_together", {"together": 1}, 2)
# Up to 3 measures on one axis can be set against each other; more are one
# quantity in several columns, unless the measures need several axes: each
# further axis allows 4 more. 7 small numbers among the 11 of a car, on 4 axes, are no such table.
L1.at_least("over3_together", {"together": 1, "groups": -4}, 0)
L1.at_least("over4_together", {"together": 1}, 5)           # stacked columns: at most 4 parts
L1.at_least("many_together", {"together": 1}, MAX_COLOURS + 1)
# Every measure is drawn. Those that do not fit on one axis get panels of their own.
L1.at_least("several_groups", {"groups": 1}, 2)
L1.at_least("over4_measures", {"measures": 1}, 5)           # panels side by side: at most 4
L1.at_least("over4_series", {"series_distinct": 1}, 5)
L1.at_least("facet1_over_columns", {"facet1_distinct": 1}, MAX_FACET_COLUMNS + 1)
L1.unit("temporal", {"temporal": 1, "categorical": -1})     # categorical inhibits
L1.unit("numeric", {"numeric": 1, "categorical": -1})
L1.unit("categorical", {"categorical": 1})
L1.unit("has_series", {"series": 1})                        # the type network fills this slot only with 2 to 10 values
L1.unit("facet1", {"facet1": 1})
L1.unit("facet1_nested", {"facet1_nested": 1})
L1.unit("facet2", {"facet2": 1})
L1.unit("cloud", {"cloud": 1})
L1.ramp("ordered_labels", {"ordered_labels": 1}, 0.5, 20.0)     # 18-24, 65+, Jan, Feb: the file knows the order
L1.ramp("series_ordered", {"series_ordered": 1}, 0.5, 20.0)     # the colours have an order: 18-24, Q1, 2023
L1.ramp("measures_ordered", {"measures_ordered": 1}, 0.5, 20.0)
L1.ramp("square", {"square": 1}, 0.5, 20.0)
L1.ramp("wide_reach", {"reach": 1}, 2.0, 5.0)              # the same where zero or values below it rule a log scale out
L1.ramp("skewed", {"skew": 1}, 1.5, 5.0)                    # a long tail: a few rows pull the mean away from where most rows lie
L1.ramp("wide_range", {"orders": 1}, 2.0, 5.0)              # a factor of 100 or more: a linear colour would show one cell
# Evidence in the numbers that the values are parts of a whole, or ratios.
L1.ramp("whole", {"whole": 1}, 0.95, 20.0)                  # all whole numbers: counts
L1.ramp("parts", {"parts": 1}, 0.5, 20.0)
L1.ramp("shares", {"shares": 1}, 0.5, 20.0)
L1.ramp("reciprocal", {"reciprocal": 1}, 0.8, 10.0)
L1.ramp("negative", {"negative": 1}, 0.02, 25.0)            # any real share of values below zero
# Conditions for the alternatives. These are slow ramps, so that the score
# of an alternative falls off, and does not drop.
L1.ramp("many_points", {"distinct": 1}, 24.5, 1 / 24)       # columns: fine up to 12, gone by 36
L1.ramp("many_slices", {"distinct": 1}, 6.5, 0.5)           # a pie: fine up to 5, weak at 6, gone at 8
L1.ramp("many_marks", {"rows": 1, "key_repeats": -1}, 165, 1 / 270)   # a table: 30 rows read well, 300 do not
L1.ramp("enough_points", {"distinct": 1}, 4.5, 0.5)         # a cloud: weak at 5 points, full from 6
# Another placement of the columns is offered where the runner-up of a slot
# has a probability of 20% or more. The probability itself is carried
# forward: it ranks the placement among the alternatives.
# The forms that are no bars, lines or points of their own.
L1.unit("span", {"span": 1})
L1.unit("position", {"position": 1})
L1.unit("hours", {"hours": 1})
L1.at_least("six", {"distinct": 1}, 6)                      # a range needs some rows to show an order
L1.at_least("three_values", {"distinct": 1}, 3)             # a treemap of two tiles says nothing
L1.unit("geo", {"geo": 1})
L1.at_least("many_places", {"distinct": 1}, 26)             # bars of 25 places read well; beyond that the map shows more
L1.at_least("five_each", {"key_repeats": 5, "rows": -4}, 0)  # 5 rows or more for each mark: enough for a box
L1.at_least("eight_each", {"key_repeats": 8, "rows": -7}, 0)  # 8 rows or more: enough for the curve of a distribution
L1.ramp("crowded", {"rows": 1}, 1000, 1 / 500)              # points start to hide each other: none at 750, all at 1,250
# What the spec is told beyond its marks: where the axis starts, how fine the bins are, and so on.
L1.ramp("high_floor", {"floor": 1}, 0.5, 20.0)              # the values keep to the upper half of an axis from zero
L1.at_least("many_series", {"series_distinct": 1}, MAX_COLOURS + 1)     # more colours than hues: steps of a gradient
L1.at_least("over24", {"distinct": 1}, 25)                  # up to 24 points on a line can each be marked
L1.at_least("many_dates", {"distinct": 1}, 60)              # two months of days: counted by the month
L1.at_least("rows_100", {"rows": 1}, 100)                   # bins: 10 for a few rows, 20 from 100, 40 from 400
L1.at_least("rows_400", {"rows": 1}, 400)
for place in PLACEMENTS:
    L1.ramp(f"{place}_close", {f"{place}_tie": 1}, CLOSE, 20.0)
    L1.unit(f"{place}_tie", {f"{place}_tie": 1})
L1.freeze()

# Layer 2 (ReLU): the decisions. Soft AND gates, relu(sum of n terms - (n-1)).
# A negated term (1 - r) costs nothing in the bias: it cancels one of the -1.
L2 = Layer(L1.lookup)
L2.unit("time", merge(r("enough_dates"), {"temporal": 1}), -1)      # line over time
L2.unit("curve", merge(r("enough_numbers"), {"numeric": 1, "cloud": -1}, r("some_measures")), -2)   # a smooth function of a number
# a histogram: many numbers and nothing measured along them, so they are put into bins and counted
L2.unit("hist", merge(r("enough_numbers"), {"numeric": 1}, r("some_measures", -1)), -1)
# A scatter comes in two forms. Over a number, where the measure does not follow a curve:
L2.unit("scatter_n", merge(r("cloud_points"), {"numeric": 1, "cloud": 1}, r("some_measures")), -3)
# a matrix: names against the same names, one value per pair, one measure
L2.unit("matrix", merge({"categorical": 1, "has_series": 1}, r("square"), r("key_repeats", -1),
                        r("several_measures", -1)), -2)
# and where the rows are things with names of their own, 12 or more, with 2 measures or more to set
# against each other. Four or more on one axis are one quantity in many columns, and stay bars.
# A start and an end are no two measures to set against each other.
L2.unit("scatter_c", merge(r("cloud_points"), {"categorical": 1, "span": -1}, r("several_measures"),
                           r("most_repeat", -1), r("over3_together", -1)), -2)
# a range: a bar from the first measure to the second, for each name
L2.unit("range", merge({"categorical": 1, "span": 1}, r("six"), r("key_repeats", -1)), -2)
# a further measure becomes the size: the second over a number, the third over names
L2.unit("size_n", merge(r("cloud_points"), {"numeric": 1, "cloud": 1}, r("several_measures"),
                        r("over2_measures", -1)), -3)
L2.unit("size_c", merge(r("cloud_points"), {"categorical": 1, "span": -1}, r("over2_measures"),
                        r("most_repeat", -1), r("over3_together", -1)), -2)
L2.unit("wide", merge(r("several_together"), r("many_together", -1)))     # 2 to 10 measure columns on one axis
# The measures need more than one panel: they lie on several axes, or the
# colour is taken by a series, so that two measures cannot share a panel.
L2.unit("apart_axes", merge(r("several_groups"), {"has_series": -1}))
L2.unit("apart_series", merge(r("several_measures"), {"has_series": 1}), -1)
# a lone value has no colour and no panels, so its rows all fall on the one mark
L2.unit("lone_repeats", merge(r("repeats"), r("several", -1)))
# side by side: bars on a categorical axis, at most 4 panels, and no second facet that wants the columns
L2.unit("facet1_column", merge({"facet1": 1, "categorical": 1, "facet1_nested": -1, "facet2": -1},
                               r("facet1_over_columns", -1)), -1)
L2.unit("by_value", merge({"categorical": 1}, r("ordered_labels", -1)))   # names without an order of their own
# Two ORs, each as a ramp of its own: something could be the colour; the measure is split into parts.
L2.ramp("coloured", merge({"has_series": 1}, r("several_together"), r("many_together", -1)), 0.5, 1.0)
L2.ramp("split", merge({"has_series": 1}, r("several_together")), 0.5, 1.0)
# A third OR: the numbers show that the values add up.
# Counted rows add up as well: "no measure" is a fourth term, (1 - some_measures).
L2.ramp("adds_up", merge(r("whole"), r("parts"), r("shares"), r("some_measures", -1)), -0.5, 1.0)
# a place by name with one value: its area on a map can carry the value as a colour
L2.unit("areas_ok", merge({"geo": 1, "has_series": -1}, r("some_measures"), r("several_measures", -1),
                          r("key_repeats", -1), r("three_values")), -2)
# the same place with several values: a map for each, one under the other, as an alternative
L2.unit("areas_many", merge({"geo": 1, "has_series": -1}, r("several_measures"),
                            r("key_repeats", -1), r("three_values")), -2)
# A fourth OR: the dimension has an order of its own. Dates, numbers, or labels such as Jan, Feb or 18-24.
L2.ramp("in_order", merge({"temporal": 1, "numeric": 1}, r("ordered_labels")), 0.5, 1.0)
# records: names that do not repeat and no number to draw. Counting them would say 1 for each.
L2.unit("records", merge({"categorical": 1}, r("some_measures", -1), r("repeats", -1), r("several")), -1)
L2.freeze()

# Layer 3 (ReLU): the alternatives, and which colours are ordered. It reads
# the ramps and the decisions, so "a line with colour" is one unit.
L3 = Layer(join(L1, L2))
LINE_HERE = {"time": 1, "curve": 1}
L3.unit("columns", merge(LINE_HERE, r("many_points", -1), r("over4_series", -1), r("over4_together", -1)))
L3.unit("stack_loss", merge(r("negative"), r("split")), -1)        # stacked parts below zero mislead
# a stacked area: a line split by colour, whose parts may add up: not averaged, not below zero
L3.unit("area", merge(LINE_HERE, r("coloured"), r("key_repeats", -1), r("negative", -1)), -1)
# an area under a single line: one measure and no colour, not averaged. It fills to the zero line
# from either side, so values below zero do not mislead as they do in a stack
L3.unit("area1", merge(LINE_HERE, r("some_measures"), r("several_measures", -1), {"has_series": -1},
                       r("key_repeats", -1)), -1)
# stacked bars, where the bars stand side by side for want of evidence: coloured bars, not averaged, not below zero
L3.unit("stackable", merge(r("coloured"), r("several"), r("adds_up", -1), r("key_repeats", -1), r("negative", -1),
                           {"time": -1, "curve": -1, "scatter_n": -1, "scatter_c": -1, "matrix": -1}), -1)
# a pie: 2 to 6 names, parts that are not split again, not averaged, not below zero
L3.unit("pie", merge({"categorical": 1, "has_series": -1}, r("several"), r("many_slices", -1),
                     r("several_together", -1), r("key_repeats", -1), r("negative", -1)), -1)
# a heatmap: colour on bars or lines; not in a hierarchy, where the colour is a parent and the grid would be empty
L3.unit("heatmap", merge(r("coloured"), r("several"), {"scatter_n": -1, "scatter_c": -1, "facet1_nested": -1}), -1)
# a heatmap of the dimension against a crossed facet: 24 hours of 30 days are too many colours and still one grid
L3.unit("heatmap_f", merge({"facet1": 1, "facet1_nested": -1, "facet2": -1, "has_series": -1}, r("several"), r("some_measures"),
                           r("several_measures", -1), {"scatter_n": -1, "scatter_c": -1}), -2)
# what is no chart of bars: a line, a curve, a scatter, a matrix, a histogram
NOT_BARS = {"time": -1, "curve": -1, "scatter_n": -1, "scatter_c": -1, "matrix": -1, "hist": -1}
# every row as a point beside its group, where a bar would be a mean of several rows; a panel for each measure
L3.unit("strip", merge(r("several"), r("key_repeats", 2), r("some_measures"), NOT_BARS), -3)
# the same rows as a box per group: median, quartiles and what lies outside
L3.unit("boxplot", merge(r("several"), r("key_repeats", 2), r("some_measures"),
                         r("five_each"), NOT_BARS), -4)
# a line for each name across all its measures, each on a scale of its own: 3 measures or more, one row per name
L3.unit("parallel", merge({"categorical": 1, "has_series": -1, "facet2": -1}, r("three_values"), r("over2_measures"),
                          r("key_repeats", -1)), -2)
L3.unit("dots", merge(r("several"), {"scatter_n": -1, "scatter_c": -1}))       # unless the chart is dots already
# two measures against each other, one point per value of the dimension; a third gives the size
L3.unit("scatter", merge(r("several_measures"), r("over2_measures", -1), r("enough_points"), {"scatter_c": -1}), -1)
L3.unit("bubble", merge(r("over2_measures"), r("over3_measures", -1), r("enough_points"), r("negative", -1),
                        {"size_c": -1}), -1)
# every pair of the measures, a panel each: from 3 measures on, with no limit. It is the chart itself where
# a scatter over names has 4 measures or more, since a size would show a third and leave the rest out;
# the points with their size are still decided underneath, and offered as the plain form.
L3.unit("pairs", merge(r("over2_measures"), r("enough_points"), {"facet2": -1, "position": -1}), -1)   # places are a map, not numbers to compare
L3.unit("pairs_form", merge({"scatter_c": 1}, r("over3_measures")), -1)
# Colours that have an order of their own get a ramp of one hue. The series column comes before the measures.
# Panels per measure, unless the chart is one number or sets the measures against each other.
L3.unit("panels", merge({"apart_axes": 1, "apart_series": 1}, r("several"), {"scatter_n": -1, "scatter_c": -1}), -1)
# colour and panels change places; points over names show a parent as colour already
L3.unit("recolour", merge(r("colour_close"), r("several"), {"scatter_c": -1}), -1)
L3.unit("recolour2", merge(r("colour2_close"), r("several"), {"scatter_c": -1}), -1)
# so many points that they hide each other: the plane in bins, coloured by how many fall into each
L3.unit("density", merge({"scatter_n": 1, "scatter_c": 1, "position": -1}, r("crowded")), -1)
# a treemap: one value above zero for each name, and nothing else splitting the table but a parent level
L3.unit("treemap", merge({"categorical": 1, "has_series": -1, "facet2": -1}, r("some_measures"), r("several_measures", -1),
                         r("key_repeats", -1), r("negative", -1), r("three_values")), -2)
# a map of areas: places by name with one value each, and so many that bars would be a long list
L3.unit("areas", merge({"areas_ok": 1}, r("many_places")), -1)
# a line where bars stand in an order: three annual totals, a rating from 1 to 5, the months by name
L3.unit("line_alt", merge(r("in_order"), r("three_values"), NOT_BARS), -1)
# the median in place of the mean: several rows fall on a mark, and the measure has a long tail
L3.unit("median", merge(r("skewed", 2), r("key_repeats"), {"lone_repeats": 1.5, "scatter_n": -2, "scatter_c": -2}), -2)
# the curve of the distribution in each group: one measure, 8 rows or more for a bar, and no panels, since each group is a panel
L3.unit("curve_groups", merge(r("several"), r("key_repeats", 2), r("some_measures"), r("several_measures", -1), r("eight_each"),
                              {"facet1": -1}, NOT_BARS), -4)
# two measures along an order, set against each other and joined in that order: the path they take
L3.unit("path", merge(LINE_HERE, r("several_measures"), r("over2_measures", -1), {"has_series": -1, "facet1": -1},
                      r("key_repeats", -1)), -1)
# bars split by a colour, each as shares of its own total: where the totals differ, the shares are hard to compare otherwise;
# not in a hierarchy, where the colour is a parent and every bar has one colour
L3.unit("share", merge({"has_series": 1, "facet1_nested": -1}, r("several"), r("some_measures"), r("key_repeats", -1), r("negative", -1),
                       r("shares", -1), NOT_BARS), -2)
# a date on the axis and its hours as the colour are one moment: one line over days and hours together
L3.unit("moment", merge({"time": 1, "hours": 1, "has_series": 1}, r("key_repeats", -1)), -2)
# and with one measure they are a grid of day against hour: 24 lines cross where a grid shows the rhythm of the day
L3.unit("day_hour", merge({"time": 1, "hours": 1, "has_series": 1}, r("key_repeats", -1), r("several_measures", -1)), -2)
# stacked bars side by side: the same bars, each part from zero. Counted rows stack whether or not they repeat.
L3.unit("groupable", merge(r("coloured"), r("adds_up"), r("several"), r("some_measures"), r("key_repeats", -1), NOT_BARS), -3)
L3.unit("groupable_counted", merge(r("coloured"), r("several"), r("some_measures", -1), NOT_BARS), -1)
# a line or a cloud whose values keep far from zero: an axis from zero would press them flat
L3.unit("free", merge(LINE_HERE, {"scatter_n": 1}, r("high_floor")), -1)
# dates with nothing measured, a row for each event: counted by the month, not by the day
L3.unit("by_month", merge({"time": 1}, r("some_measures", -1), r("many_dates")), -1)
L3.unit("markers", merge(LINE_HERE, r("over24", -1), r("many_series", -1)))      # a line of few points shows each of them, unless the lines are many
# an ordered colour column of more values than hues: two hues, a gradient each
L3.unit("two_hues", merge({"has_series": 1}, r("series_ordered"), r("many_series")), -2)
L3.unit("rows_taken", {"facet1": 1, "facet1_column": -1})          # the first facet runs down the page
L3.unit("ordered_series", merge({"has_series": 1}, r("series_ordered")), -1)
L3.unit("ordered_measures", merge({"wide": 1, "has_series": -1}, r("measures_ordered")), -1)
L3.freeze()

# Output (linear): the logits of the twenty-seven heads. It reads all three
# layers, so a ramp or a flag needs no unit to carry it forward.
G = 6.0   # a fully-on gate gives a logit margin of 6: about 99.8% for two tokens
HEADS = [
    ("mark", ["bar", "line", "text", "point", "rect"]),
    ("dimension.channel", ["y", "x", "detail"]),
    ("dimension.type", ["nominal", "ordinal", "temporal", "quantitative"]),
    ("measure.aggregate", ["none", "mean", "count", "median"]),
    ("color", ["none", "series", "measures"]),
    ("facet1", ["none", "row", "nested row", "column"]),
    ("facet2", ["none", "column"]),
    ("sort", ["none", "ascending", "-measure"]),
    ("size", ["none", "measure"]),
    ("color.scale", ["categorical", "ordinal", "two hues"]),   # for names as colours
    ("measure.scale", ["sequential", "diverging", "log", "ratio", "symlog"]),       # for the measure as colour, as in a heatmap
    ("measure.facet", ["none", "row", "column"]),         # panels per measure, each with an axis of its own
    ("stack", ["stacked", "grouped"]),                    # bars of several colours: on top of each other, or side by side
    # Alternatives. Each is a head of its own, since several can hold at once;
    # the probability of yes is the score of the alternative.
    ("bin", ["none", "binned"]),
    # A drawing of its own in place of the bars, lines or points that the other heads describe.
    ("form", ["plain", "range", "density", "map", "areas", "table", "heatmap", "pairs"]),
    # What the spec is told about the axes and the marks.
    ("measure.zero", ["zero", "free"]),                   # the measure axis starts at zero, or where the values are
    ("bin.max", ["10", "20", "40"]),                      # how many bins a histogram may have
    ("time.unit", ["none", "month"]),                     # dates as they stand, or counted by the month
    ("line.points", ["no", "yes"]),                       # a mark on every point of a line
    ("alt.table", ["no", "yes"]),
    ("alt.columns", ["no", "yes"]),
    ("alt.dots", ["no", "yes"]),
    ("alt.pie", ["no", "yes"]),
    ("alt.area", ["no", "yes"]),
    ("alt.heatmap", ["no", "yes"]),
    ("alt.scatter", ["no", "yes"]),
    ("alt.bubble", ["no", "yes"]),
    ("alt.grid", ["no", "yes"]),
    ("alt.bars", ["no", "yes"]),
    ("alt.stacked", ["no", "yes"]),
    ("alt.treemap", ["no", "yes"]),
    ("alt.plain", ["no", "yes"]),
    ("alt.areas", ["no", "yes"]),
    ("alt.strip", ["no", "yes"]),
    ("alt.boxplot", ["no", "yes"]),
    ("alt.parallel", ["no", "yes"]),
    ("alt.line", ["no", "yes"]),
    ("alt.grouped", ["no", "yes"]),
    ("alt.moment", ["no", "yes"]),
    ("alt.errorbars", ["no", "yes"]),
    ("alt.smooth", ["no", "yes"]),
    ("alt.path", ["no", "yes"]),
    ("alt.share", ["no", "yes"]),
    ("alt.dumbbell", ["no", "yes"]),
    ("alt.pairs", ["no", "yes"]),
    ("alt.against", ["no", "yes"]),
    # Other placements of the columns: the same table read with another
    # column on the axis, or with the colour and the panels changed over.
    *[(f"alt.{place}", ["no", "yes"]) for place in PLACEMENTS],
]
ALTERNATIVES = ["table", "columns", "dots", "pie", "area", "heatmap", "scatter", "bubble", "grid", "bars", "stacked",
                "treemap", "plain", "areas", "strip", "boxplot", "parallel", "line", "grouped", "moment",
                "errorbars", "smooth", "path", "share", "dumbbell", "pairs", "against", *PLACEMENTS]
# Among alternatives that work equally well, the one that changes least
# comes first. A bias per head keeps that order in the scores. It is small
# against a gate (12), and larger than the noise a soft header leaves in a count.
NEAREST = ["plain", "smooth", "dots", "dumbbell", "strip", "boxplot", "errorbars", "stacked", "grouped", "share", "columns", "line", "moment", "area", "pie", "treemap",
           "areas", "heatmap", "grid", "bars", "scatter", "path", "bubble", "pairs", "against", "parallel", "table"]
EDGE = {a: 2.1 * (len(NEAREST) - 1 - i) / (len(NEAREST) - 1) for i, a in enumerate(NEAREST)}

LINE = {"time": G, "curve": G}
POINT = {"scatter_n": G, "scatter_c": G}
NOT_LINE_OR_POINT = {"time": -G, "curve": -G, "scatter_n": -G, "scatter_c": -G}


RANK = 5.0     # a tie of 50% adds 2.5 to the logit, more than the largest edge (2.1)


def lone(weight):
    """`weight` times "the dimension has fewer than 2 values": the ramp `several`, negated."""
    return r("several", -weight), weight


def alt(name, weights, bias=0.0):
    return (weights, bias - G + EDGE[name])


ROWS_OUT = [
    (NOT_LINE_OR_POINT, G / 2),                         # mark = bar
    (LINE, -G / 2),                                     # mark = line
    (lone(2 * G)[0], lone(2 * G)[1] - G / 2),           # mark = text      nothing to split the value by
    (POINT, -G / 2),                                    # mark = point
    ({"matrix": 2 * G}, -G / 2),                        # mark = rect      a cross table is read as a grid of colours
    (merge(NOT_LINE_OR_POINT, {"hist": -G}), G / 2),    # dimension.channel = y    horizontal bars
    (merge(LINE, {"scatter_n": G, "hist": G}), -G / 2),  # dimension.channel = x    a line runs along x, and so do a cloud over a number and a histogram
    ({"scatter_c": G}, -G / 2),                         # dimension.channel = detail   names label the points; two measures take x and y
    ({"categorical": G}, 0),                            # dimension.type = nominal
    ({"temporal": G, "numeric": G, "time": -G, "curve": -G, "scatter_n": -G}, 0),   # dimension.type = ordinal: dates or numbers, but no line
    ({"time": G}, 0),                                   # dimension.type = temporal
    ({"curve": G, "scatter_n": G, "hist": 2 * G}, 0),   # dimension.type = quantitative
    (merge(r("key_repeats", -G), {"lone_repeats": -2 * G}, {"scatter_n": 2 * G, "scatter_c": 2 * G}), G / 2),      # measure.aggregate = none   no two rows fall on one mark; in a scatter every row is a point
    (merge(r("key_repeats", G), {"lone_repeats": 2 * G}), -G / 2),       # measure.aggregate = mean
    (r("some_measures", -4 * G), 4 * G - G / 2),                         # measure.aggregate = count  no measure: the rows are counted
    ({"median": 4 * G}, -2.5 * G),                                        # measure.aggregate = median  a long tail: the middle row says more than the mean
    ({}, G / 2),                                        # color = none
    (merge({"has_series": 2 * G}, lone(-2 * G)[0]), lone(-2 * G)[1] - G / 2),   # color = series    beats measures when both hold
    (merge({"wide": G, "scatter_c": -1.5 * G, "size_n": -1.5 * G}, lone(-2 * G)[0]), lone(-2 * G)[1]),   # color = measures  not where the measures are axes or size
    (lone(2 * G)[0], lone(2 * G)[1] + G / 2),           # facet1 = none     text has no panels
    ({"facet1": G}, 0),                                 # facet1 = row      down the page
    ({"facet1_nested": 2 * G}, 0),                      # facet1 = nested row
    ({"facet1_column": 2 * G}, 0),                      # facet1 = column
    (lone(2 * G)[0], lone(2 * G)[1] + G / 2),           # facet2 = none
    ({"facet2": G}, 0),                                 # facet2 = column
    ({}, G / 2),                                        # sort = none       the order of the file
    ({"numeric": G, "hist": -G}, 0),                    # sort = ascending  a scale; bins are in order already
    ({"by_value": G}, 0),                               # sort = -measure   largest first
    ({}, G / 2),                                        # size = none
    ({"size_n": 2 * G, "size_c": 2 * G}, -G / 2),       # size = measure
    ({}, 0),                                            # color.scale = categorical
    ({"ordered_series": 2 * G, "ordered_measures": 2 * G}, -G),   # color.scale = ordinal
    ({"two_hues": 4 * G}, -G),                          # color.scale = two hues   an order of more than ten values
    ({}, 0),                                            # measure.scale = sequential
    (r("negative", 2 * G), -G),                         # measure.scale = diverging   values on both sides of zero
    (merge(r("wide_range", 2 * G), r("reciprocal", -4 * G)), -G),   # measure.scale = log     values above zero over a wide range
    (merge(r("reciprocal", 2 * G), r("negative", -2 * G)), -G),     # measure.scale = ratio   there times back is 1: two hues that meet at 1
    (r("wide_reach", 4 * G), -G),                                   # measure.scale = symlog  a wide range with zero or values below it
    ({}, G / 2),                                        # measure.facet = none
    ({"panels": 2 * G, "rows_taken": -2 * G}, 0),       # measure.facet = row      down the page, if the rows are free
    (merge({"panels": 2 * G, "rows_taken": G, "facet2": -2 * G}, r("over4_measures", -2 * G)), -G),   # measure.facet = column   else side by side, up to 4
    # stack = stacked   the numbers show parts of a whole; counted rows repeat by nature
    (merge(r("adds_up", 2 * G), r("key_repeats", -2 * G), {"lone_repeats": -4 * G}, r("some_measures", -2 * G)), 2 * G - G / 2),
    ({}, G / 2),                                        # stack = grouped   side by side is never wrong
    ({}, G / 2),                                        # bin = none
    ({"hist": 2 * G}, -G / 2),                          # bin = binned      a histogram
    ({}, G / 2),                                        # form = plain
    ({"range": 2 * G}, -G / 2),                         # form = range      a bar from the start to the end
    ({"density": 2 * G}, -G / 2),                       # form = density    too many points to see
    ({"position": 3 * G}, -G / 2),                      # form = map        places, whatever else the table looks like
    ({"areas": 2 * G}, -G / 2),                         # form = areas      many places by name, a value each
    ({"records": 2 * G}, -G / 2),                       # form = table      nothing to draw: the rows themselves
    ({"day_hour": 2 * G}, -G / 2),                      # form = heatmap    the days against the hours of the day
    ({"pairs_form": 2.5 * G}, -G / 2),                  # form = pairs      every pair of the measures, also where the points are many
    ({}, G / 2),                                        # measure.zero = zero   bars are lengths: always from zero
    ({"free": 2 * G}, -G / 2),                          # measure.zero = free
    ({}, G / 2),                                        # bin.max = 10
    (r("rows_100", G), 0),                              # bin.max = 20
    (r("rows_400", 2 * G), 0),                          # bin.max = 40
    ({}, G / 2),                                        # time.unit = none
    ({"by_month": 2 * G}, -G / 2),                      # time.unit = month
    ({}, G / 2),                                        # line.points = no
    ({"markers": 2 * G}, -G / 2),                       # line.points = yes
    ({}, 0),                                            # alt.table = no
    alt("table", merge(r("several", 2 * G), r("many_marks", -G / 2), {"records": -4 * G})),    # alt.table = yes   always, less so for long tables
    ({}, 0),                                            # alt.columns = no
    alt("columns", {"columns": 2 * G, "stack_loss": -2 * G}),
    ({}, 0),                                            # alt.dots = no
    alt("dots", {"dots": 2 * G, "matrix": -4 * G}),
    ({}, 0),                                            # alt.pie = no
    alt("pie", {"pie": 2 * G, "panels": -2 * G}),
    ({}, 0),                                            # alt.area = no
    alt("area", {"area": 2 * G, "area1": 2 * G}),
    ({}, 0),                                            # alt.heatmap = no
    alt("heatmap", {"heatmap": 2 * G, "heatmap_f": 2 * G, "panels": -2 * G, "matrix": -4 * G, "day_hour": -4 * G}),
    ({}, 0),                                            # alt.scatter = no
    alt("scatter", {"scatter": 2 * G}),
    ({}, 0),                                            # alt.bubble = no
    alt("bubble", {"bubble": 2 * G}),
    ({}, 0),                                            # alt.grid = no
    # a grid of bubbles: where a heatmap works, with the value as size, so nothing below zero
    alt("grid", merge({"heatmap": 2 * G, "panels": -2 * G}, r("negative", -2 * G))),
    ({}, 0),                                            # alt.bars = no
    alt("bars", merge({"matrix": 4 * G}, r("several", 4 * G)), -5 * G),                     # the bars that a matrix would otherwise be
    ({}, 0),                                            # alt.stacked = no
    alt("stacked", {"stackable": 2 * G}),               # the bars on top of each other, if the reader knows they add up
    ({}, 0),                                            # alt.treemap = no
    alt("treemap", {"treemap": 2 * G}),                 # the values as areas, nested in their parent level
    ({}, 0),                                            # alt.plain = no
    alt("plain", {"range": 2 * G, "density": 2 * G, "position": 2 * G, "areas": 2 * G, "records": 2 * G, "day_hour": 2 * G, "pairs_form": 2 * G}),   # the bars or points that the form replaced
    ({}, 0),                                            # alt.areas = no
    alt("areas", {"areas_ok": 2 * G, "areas_many": 2 * G, "areas": -2 * G, "position": -2 * G}),   # a map of areas where bars are the first choice
    ({}, 0),                                            # alt.strip = no
    alt("strip", {"strip": 2 * G}),                     # the rows themselves, not their mean
    ({}, 0),                                            # alt.boxplot = no
    alt("boxplot", {"boxplot": 2 * G}),
    ({}, 0),                                            # alt.parallel = no
    alt("parallel", {"parallel": 2 * G}),               # every measure of every name
    ({}, 0),                                            # alt.line = no
    alt("line", {"line_alt": 2 * G}),                   # bars in an order, joined up
    ({}, 0),                                            # alt.grouped = no
    alt("grouped", {"groupable": 2 * G, "groupable_counted": 2 * G}),               # stacked bars side by side
    ({}, 0),                                            # alt.moment = no
    alt("moment", {"moment": 2 * G}),                   # a line for each hour as one line over the days and hours
    ({}, 0),                                            # alt.errorbars = no
    alt("errorbars", {"strip": 2 * G}),                 # the mean of each bar with the spread of its rows
    ({}, 0),                                            # alt.smooth = no
    alt("smooth", {"curve_groups": 2 * G, "hist": 2 * G}),   # the curve of a distribution: of each group, or in place of the bins
    ({}, 0),                                            # alt.path = no
    alt("path", {"path": 2 * G}),                       # two measures against each other, joined in the order of the axis
    ({}, 0),                                            # alt.share = no
    alt("share", {"share": 2 * G}),                     # every bar as shares of its own total
    ({}, 0),                                            # alt.dumbbell = no
    alt("dumbbell", {"range": 2 * G, "position": -2 * G}),   # a range as its two ends, joined
    ({}, 0),                                            # alt.pairs = no
    alt("pairs", {"pairs": 2 * G, "pairs_form": -2 * G}),    # every pair of the measures, unless that is the chart
    ({}, 0),                                            # alt.against = no
    alt("against", {"pairs": 2 * G}),                   # one measure against each of the others; the pipeline writes one for each measure
    # A placement is ranked by its probability: a tie of 50% comes before
    # every other alternative, one of 20% near the end.
    ({}, 0),                                            # alt.axis = no
    (merge(r("axis_close", 2 * G), {"axis_tie": RANK}), -G),
    ({}, 0),                                            # alt.axis2 = no
    (merge(r("axis2_close", 2 * G), {"axis2_tie": RANK}), -G),
    ({}, 0),                                            # alt.axis3 = no
    (merge(r("axis3_close", 2 * G), {"axis3_tie": RANK}), -G),
    ({}, 0),                                            # alt.colour = no
    ({"recolour": 2 * G, "colour_tie": RANK}, -G),
    ({}, 0),                                            # alt.colour2 = no
    ({"recolour2": 2 * G, "colour2_tie": RANK}, -G),
    ({}, 0),                                            # alt.spread = no
    (merge(r("spread_close", 2 * G), {"spread_tie": RANK}), -G),
]
W_OUT = read_out(join(L1, L2, L3), [w for w, _ in ROWS_OUT])
B_OUT = np.array([b for _, b in ROWS_OUT])


def forward(x):
    """Returns the 68 probabilities: a softmax within each head."""
    a1 = L1(x)
    a2 = L2(a1)
    a3 = L3(np.concatenate([a1, a2]))
    z = W_OUT @ np.concatenate([a1, a2, a3]) + B_OUT
    out, i = [], 0
    for _, tokens in HEADS:
        s = z[i:i + len(tokens)]
        e = np.exp(s - s.max())
        out.extend(e / e.sum())
        i += len(tokens)
    return np.array(out)


def decode(p):
    """Picks the most probable token of each head: (mark, channel, type, aggregate, color, facet1, facet2, sort)."""
    out, i = [], 0
    for _, tokens in HEADS:
        out.append(tokens[int(np.argmax(p[i:i + len(tokens)]))])
        i += len(tokens)
    return tuple(out)


def features(kind, distinct, rows, series=0, keys=None, measures=1,
             facet1=0, nested=False, facet2=0, ordered=False, negative=False, cloud=False,
             series_ordered=False, measures_ordered=False, together=None, groups=None, square=False, orders=0.0, whole=True, parts=False, shares=False, reciprocal=False,
             axis_tie=0.0, colour_tie=0.0, axis2_tie=0.0, axis3_tie=0.0, colour2_tie=0.0, spread_tie=0.0, span=False, position=False, geo=False, floor=0.0, hours=False, skew=0.0, reach=0.0):
    """Inputs for a table described by counts, for the judging harness.
    series, facet1, facet2: distinct values of that column, 0 if there is none.
    keys: distinct (dimension, colour, facets) keys; the dimension's own if not given.
    together: the measures that share an axis; all of them if not given.
    groups: the axes the measures need; each measure off the shared axis gets its own if not given."""
    keys = distinct if keys is None else keys
    together = measures if together is None else together
    groups = 1 + measures - together if groups is None else groups
    return np.array([
        kind == "temporal", kind == "numeric", kind == "categorical",
        distinct, rows - distinct, rows,
        series > 0, series, rows - keys, measures,
        facet1 > 0, facet1, nested, facet2 > 0, ordered, negative, series_ordered, measures_ordered, cloud,
        together, groups, square, orders, whole, parts, shares, reciprocal, axis_tie, axis2_tie, axis3_tie, colour_tie, colour2_tie, spread_tie, span, position, geo, floor, hours, skew, reach,
    ], dtype=float)


def reference(kind, distinct, rows, series=0, keys=None, measures=1,
              facet1=0, nested=False, facet2=0, ordered=False, negative=False, cloud=False,
              series_ordered=False, measures_ordered=False, together=None, groups=None, square=False, orders=0.0, whole=True, parts=False, shares=False, reciprocal=False,
             axis_tie=0.0, colour_tie=0.0, axis2_tie=0.0, axis3_tie=0.0, colour2_tie=0.0, spread_tie=0.0, span=False, position=False, geo=False, floor=0.0, hours=False, skew=0.0, reach=0.0):
    """The crisp rule the network was compiled from."""
    keys = distinct if keys is None else keys
    together = measures if together is None else together
    groups = 1 + measures - together if groups is None else groups
    counted = measures == 0             # no measure: the rows are counted
    hist = kind == "numeric" and distinct >= 12 and counted
    line = (kind == "temporal" and distinct >= 4) or (kind == "numeric" and distinct >= 12 and not cloud and not counted)
    own_names = (rows - distinct) - (1 - OWN_NAMES) * rows <= 0.5
    scatter_n = kind == "numeric" and distinct >= 12 and cloud and not counted
    scatter_c = kind == "categorical" and distinct >= 12 and own_names and measures >= 2 and together - 4 * (groups - 1) <= 3 and not span
    scatter = scatter_n or scatter_c
    size = (scatter_n and measures == 2) or (scatter_c and measures >= 3)
    pairs = scatter_c and measures >= 4
    if kind == "categorical":
        dtype = "nominal"
    elif scatter_n or hist:
        dtype = "quantitative"
    elif not line:
        dtype = "ordinal"
    else:
        dtype = "temporal" if kind == "temporal" else "quantitative"
    lone = distinct < 2
    one_per_mark = (rows - (distinct if lone else keys)) - TOLERANCE * rows <= 0.5
    if lone:
        color = "none"
    elif series:
        color = "series"
    else:
        color = "measures" if 2 <= together <= 10 and not scatter_c and not size else "none"
    if lone or not facet1:
        f1 = "none"
    elif nested:
        f1 = "nested row"
    else:
        f1 = "column" if kind == "categorical" and facet1 <= 4 and not facet2 else "row"
    f2 = "column" if facet2 and not lone else "none"
    panels = not lone and not scatter and (measures >= 2 if series else groups >= 2)
    rows_taken = f1 in ("row", "nested row")
    measure_facet = "none" if not panels else "row" if not rows_taken else \
        "column" if not facet2 and measures <= 4 else "none"
    sort = "ascending" if kind == "numeric" and not hist else "-measure" if kind == "categorical" and not ordered else "none"
    matrix = kind == "categorical" and series and square and one_per_mark and measures < 2
    adds_up = whole or parts or shares or counted
    stacked = adds_up and (one_per_mark or counted) and not (lone and not one_per_mark)
    mark = "text" if lone else "point" if scatter else "line" if line else "rect" if matrix else "bar"
    day_hour = kind == "temporal" and line and bool(series) and bool(hours) and one_per_mark and measures == 1
    areas_ok = geo and measures == 1 and one_per_mark and not series and distinct >= 3
    areas = areas_ok and distinct >= 26
    records = kind == "categorical" and counted and (rows - distinct) - TOLERANCE * rows <= 0.5 and not lone
    return (mark,
            "detail" if scatter_c else "x" if line or scatter_n or hist else "y", dtype,
            "count" if counted else "none" if one_per_mark or scatter else "median" if skew >= 1.5 else "mean", color, f1, f2, sort, "measure" if size else "none",
            "two hues" if series >= MAX_COLOURS + 1 and series_ordered else
            "ordinal" if (series_ordered if series else measures_ordered and 2 <= together <= 10)
            else "categorical",
            "symlog" if reach >= 2 else "diverging" if negative else "ratio" if reciprocal else "log" if orders >= 2 else "sequential",
            measure_facet,
            "stacked" if stacked else "grouped",
            "binned" if hist else "none",
            "map" if position else "heatmap" if day_hour else "table" if records else "areas" if areas else "range" if kind == "categorical" and span and distinct >= 6 and one_per_mark
            else "pairs" if pairs else "density" if scatter and rows >= 1000 else "plain",
            "free" if (line or scatter_n) and floor >= 0.5 else "zero",
            "40" if rows >= 400 else "20" if rows >= 100 else "10",
            "month" if kind == "temporal" and counted and distinct >= 60 else "none",
            "yes" if line and distinct <= 24 and series <= MAX_COLOURS else "no",
            *("yes" if ok else "no" for ok in (
                not lone and not records,                                          # table
                line and distinct <= 24 and series <= 4 and together <= 4
                and not (negative and (series or together >= 2)),                  # columns
                not lone and not scatter and not matrix,                           # dots
                kind == "categorical" and 2 <= distinct <= 6 and not series and together < 2
                and one_per_mark and not negative and not panels,                  # pie
                line and one_per_mark and ((color != "none" and not negative) or (measures == 1 and not series)),        # area
                (color != "none" and not scatter and not (facet1 and nested) and not panels and not matrix and not day_hour)
                or bool(facet1 and not nested and not facet2 and not series and measures == 1 and not lone and not scatter),   # heatmap
                measures == 2 and distinct >= 5 and not scatter_c,                 # scatter
                measures == 3 and distinct >= 5 and not negative and not (scatter_c and size),     # bubble
                color != "none" and not scatter and not (facet1 and nested) and not panels and not negative,   # grid
                matrix and not lone,                                               # bars
                mark == "bar" and color != "none" and not adds_up and one_per_mark and not negative,   # stacked
                kind == "categorical" and measures == 1 and one_per_mark and not negative and not series
                and not facet2 and distinct >= 3,                                  # treemap
                bool(position) or (kind == "categorical" and span and distinct >= 6 and one_per_mark)
                or (scatter and rows >= 1000) or pairs or areas or records or day_hour,     # plain: the chart without its form
                (areas_ok and not areas and not position) or bool(
                    geo and measures >= 2 and one_per_mark and not series and distinct >= 3
                    and not position),                                             # areas: a map where bars are the first choice
                mark == "bar" and not hist and measures >= 1 and not one_per_mark and not lone,     # strip
                mark == "bar" and not hist and measures >= 1 and not one_per_mark and not lone
                and 5 * (rows - keys) - 4 * rows >= -0.5,                          # boxplot
                kind == "categorical" and measures >= 3 and one_per_mark and not series and not facet2
                and distinct >= 3,                                                 # parallel
                mark == "bar" and not hist and (kind != "categorical" or bool(ordered)) and distinct >= 3,   # line
                mark == "bar" and not hist and color != "none" and stacked,        # grouped
                kind == "temporal" and line and bool(series) and bool(hours) and one_per_mark,     # moment
                mark == "bar" and not hist and measures >= 1 and not one_per_mark and not lone,     # errorbars
                hist or (mark == "bar" and measures == 1 and not one_per_mark and not lone and not facet1
                         and 8 * (rows - keys) - 7 * rows >= -0.5),                # smooth
                line and measures == 2 and not series and not facet1 and one_per_mark,             # path
                mark == "bar" and not hist and bool(series) and measures >= 1 and one_per_mark and not negative
                and not shares and not lone and not (facet1 and nested),           # share
                kind == "categorical" and bool(span) and distinct >= 6 and one_per_mark and not position,   # dumbbell
                measures >= 3 and distinct >= 5 and not facet2 and not position and not pairs,      # pairs
                measures >= 3 and distinct >= 5 and not facet2 and not position,   # against
                axis_tie >= CLOSE, axis2_tie >= CLOSE, axis3_tie >= CLOSE,         # another column on the axis
                colour_tie >= CLOSE and not lone and not scatter_c,                # colour and panels changed over
                colour2_tie >= CLOSE and not lone and not scatter_c,
                spread_tie >= CLOSE)))                                             # the spread in each group, or the mean


# Cases labelled by judgement, not by the rule:
# (description, kind, distinct, rows, mark, dimension.type, measure.aggregate[, color, extra inputs[, more]])
# The channel is not labelled separately: bars are horizontal, lines run along x.
# `more` labels the facet and sort heads where the case is about them.
B, L, T, P = "bar", "line", "text", "point"
JUDGED = [
    ("115 ratings and nothing else: a histogram", "numeric", 40, 115, B, "quantitative", "count", "none",
     dict(measures=0, whole=False), {"dimension.channel": "x", "bin": "binned", "sort": "none"}),
    ("ratings 1 to 5, 80 answers, no measure",    "numeric",  5,  80, B, "ordinal", "count", "none",
     dict(measures=0, whole=False), {"bin": "none", "sort": "ascending"}),
    ("tickets by team, one row per ticket",       "categorical", 6, 90, B, "nominal", "count", "none",
     dict(measures=0, whole=False), {"sort": "-measure"}),
    ("tickets by team and priority, no measure",  "categorical", 6, 90, B, "nominal", "count", "series",
     dict(measures=0, whole=False, series=3, keys=18), {"stack": "stacked"}),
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
    ("monthly revenue x 4 regions",       "temporal",  24,   96, L, "temporal", "none", "series", dict(series=4, keys=96)),
    ("monthly x 4 regions, raw invoices", "temporal",  24, 5000, L, "temporal", "mean", "series", dict(series=4, keys=96)),
    ("monthly x 2 brands",                "temporal",  24,   48, L, "temporal", "none", "series", dict(series=2, keys=48)),
    ("monthly x 10 countries",            "temporal",  12,  120, L, "temporal", "none", "series", dict(series=10, keys=120)),
    ("monthly, constant currency column", "temporal",  24,   96, L, "temporal", "mean", "none", dict(keys=24)),
    ("monthly, wide: 4 region columns",   "temporal",  24,   24, L, "temporal", "none", "measures", dict(measures=4)),
    ("monthly, wide: 2 columns",          "temporal",  24,   24, L, "temporal", "none", "measures", dict(measures=2)),
    ("monthly, wide: 30 sensor columns",  "temporal",  24,   24, L, "temporal", "none", "none", dict(measures=30)),
    ("long with 2 measure columns",       "temporal",  12,   48, L, "temporal", "none", "series", dict(series=4, keys=48, measures=2)),
    ("dose x 3 compounds",                "numeric",   20,   60, L, "quantitative", "none", "series", dict(series=3, keys=60)),
    ("revenue by region x 3 products",    "categorical", 5,  15, B, "nominal", "none", "series", dict(series=3, keys=15)),
    ("region, wide: 4 quarter columns",   "categorical", 5,   5, B, "nominal", "none", "measures", dict(measures=4)),
    # facets
    ("monthly x 12 countries",            "temporal",  12,  144, L, "temporal", "none", "none",
     dict(facet1=12, keys=144), dict(facet1="row")),
    ("monthly x 3 regions x 3 products",  "temporal",  12,  108, L, "temporal", "none", "series",
     dict(series=3, facet1=3, keys=108), dict(facet1="row")),
    ("the same, product left out of the key", "temporal", 12, 108, L, "temporal", "mean", "series",
     dict(series=3, keys=36)),
    ("monthly x 40 stores x 3 channels",  "temporal",  12, 1440, L, "temporal", "none", "series",
     dict(series=3, facet1=40, keys=1440), dict(facet1="row")),
    ("product by 3 regions",              "categorical", 20, 60, B, "nominal", "none", "none",
     dict(facet1=3, keys=60), dict(facet1="column", sort="-measure")),
    ("product by 9 regions",              "categorical", 20, 180, B, "nominal", "none", "none",
     dict(facet1=9, keys=180), dict(facet1="row")),
    ("city within country",               "categorical", 13, 13, B, "nominal", "none", "none",
     dict(facet1=7, nested=True), dict(facet1="nested row", sort="-measure")),
    ("city within 3 countries",           "categorical", 9,   9, B, "nominal", "none", "none",
     dict(facet1=3, nested=True), dict(facet1="nested row")),
    ("2 years x 3 regions x 3 products x 2 channels", "temporal", 2, 36, B, "ordinal", "none", "series",
     dict(series=2, facet1=3, facet2=3, keys=36), dict(facet1="row", facet2="column", sort="none")),
    ("product x region x 2 segments, bars", "categorical", 8, 48, B, "nominal", "none", "series",
     dict(series=2, facet1=3, keys=48), dict(facet1="column")),
    ("product x 6 regions x 3 channels, bars", "categorical", 8, 144, B, "nominal", "none", "none",
     dict(facet1=6, facet2=3, keys=144), dict(facet1="row", facet2="column")),
    ("one value, facet column present",   "categorical", 1,   4, T, "nominal", "mean", "none",
     dict(facet1=4, keys=4), dict(facet1="none")),
    # sort
    ("age bands",                         "categorical", 7,   7, B, "nominal", "none", "none", dict(ordered=True), dict(sort="none")),
    ("month names",                       "categorical", 12, 12, B, "nominal", "none", "none", dict(ordered=True), dict(sort="none")),
    ("regions",                           "categorical", 5,   5, B, "nominal", "none", "none", dict(), dict(sort="-measure")),
    ("ratings 1-5, raw and shuffled",     "numeric",   5,   80, B, "ordinal", "mean", "none", dict(), dict(sort="ascending")),
    ("three years as bars",               "temporal",  3,    3, B, "ordinal", "none", "none", dict(), dict(sort="none")),
    # alternatives
    ("revenue by 5 regions",              "categorical", 5,   5, B, "nominal", "none", "none", dict(),
     {"alt.table": "yes", "alt.dots": "yes", "alt.pie": "yes", "alt.columns": "no"}),
    ("headcount by 12 departments",       "categorical", 12, 12, B, "nominal", "none", "none", dict(), {"alt.pie": "no"}),
    ("profit by 5 regions, two at a loss", "categorical", 5,  5, B, "nominal", "none", "none", dict(negative=True),
     {"alt.pie": "no", "alt.dots": "yes"}),
    ("mean basket by 4 stores, raw rows", "categorical", 4, 900, B, "nominal", "mean", "none", dict(), {"alt.pie": "no"}),
    ("5 regions x 3 products",            "categorical", 5,  15, B, "nominal", "none", "series", dict(series=3, keys=15),
     {"alt.pie": "no", "alt.dots": "yes"}),
    ("share by 4 segments in 3 countries", "categorical", 4, 12, B, "nominal", "none", "none", dict(facet1=3, keys=12),
     {"alt.pie": "yes"}),
    ("quarterly revenue, 8 quarters",     "temporal",  8,    8, L, "temporal", "none", "none", dict(),
     {"alt.columns": "yes", "alt.dots": "yes", "alt.pie": "no"}),
    ("daily users, one year",             "temporal",  365, 365, L, "temporal", "none", "none", dict(), {"alt.columns": "no"}),
    ("12 months x 3 regions",             "temporal",  12,  36, L, "temporal", "none", "series", dict(series=3, keys=36),
     {"alt.columns": "yes"}),
    ("12 months x 8 regions",             "temporal",  12,  96, L, "temporal", "none", "series", dict(series=8, keys=96),
     {"alt.columns": "no", "alt.dots": "yes"}),
    ("dose-response at 15 doses",         "numeric",   15,  15, L, "quantitative", "none", "none", dict(), {"alt.columns": "yes"}),
    ("monthly revenue x 4 regions, stacked", "temporal", 24, 96, L, "temporal", "none", "series", dict(series=4, keys=96),
     {"alt.area": "yes", "alt.heatmap": "yes", "alt.scatter": "no"}),
    ("monthly, one line: an area under it is another choice", "temporal",  24,  24, L, "temporal", "none", "none", dict(),
     {"alt.area": "yes", "alt.heatmap": "no"}),
    ("monthly profit, one line, some losses: the area fills to zero from either side", "temporal",  24,  24, L, "temporal", "none", "none", dict(negative=True),
     {"alt.area": "yes"}),
    ("temperature by day in a panel for each of 24 hours: day against hour as a heatmap", "temporal", 30, 720, L, "temporal", "none", "none",
     dict(facet1=24, keys=720), {"facet1": "row", "alt.heatmap": "yes"}),
    ("revenue by city in panels of the country each lies in: no heatmap, the grid would be empty", "categorical", 30, 30, B, "nominal", "none", "none",
     dict(facet1=5, nested=True), {"alt.heatmap": "no"}),
    ("monthly profit x 3 units, some losses", "temporal", 24, 72, L, "temporal", "none", "series",
     dict(series=3, keys=72, negative=True), {"alt.area": "no", "alt.heatmap": "yes"}),
    ("monthly mean ticket x 3 regions, raw", "temporal", 24, 4000, L, "temporal", "mean", "series",
     dict(series=3, keys=72), {"alt.area": "no", "alt.heatmap": "yes"}),
    ("5 regions x 3 products, grid",      "categorical", 5,  15, B, "nominal", "none", "series", dict(series=3, keys=15),
     {"alt.heatmap": "yes", "alt.area": "no"}),
    ("8 countries: gdp and life expectancy", "categorical", 8, 8, B, "nominal", "none", "none",
     dict(measures=2, together=1), {"alt.scatter": "yes", "alt.bubble": "no", "alt.heatmap": "no", "alt.pie": "no",
                                    "measure.facet": "row"}),
    ("8 countries: gdp, life expectancy, population", "categorical", 8, 8, B, "nominal", "none", "none",
     dict(measures=3, together=1), {"alt.scatter": "no", "alt.bubble": "yes"}),
    ("8 regions: revenue and cost",       "categorical", 8, 8, B, "nominal", "none", "measures", dict(measures=2),
     {"alt.scatter": "yes", "alt.heatmap": "yes", "alt.pie": "no"}),
    ("monthly: 2 rates, 2 inverse rates, a day count", "temporal", 24, 24, L, "temporal", "none", "measures",
     dict(measures=5, together=2, groups=3), {"alt.area": "yes", "alt.scatter": "no",
                                              "alt.heatmap": "no", "measure.facet": "row"}),
    ("monthly x 3 regions: revenue and orders", "temporal", 24, 72, L, "temporal", "none", "series",
     dict(series=3, keys=72, measures=2), {"measure.facet": "row"}),
    ("12 countries in panels x months: revenue and orders", "temporal", 12, 144, L, "temporal", "none", "none",
     dict(facet1=12, keys=144, measures=2, together=1), {"facet1": "row", "measure.facet": "column"}),
    ("the same with 6 measures: no room for them", "temporal", 12, 144, L, "temporal", "none", "none",
     dict(facet1=12, keys=144, measures=6, together=1), {"facet1": "row", "measure.facet": "none"}),
    ("monthly, wide: 4 region columns on one axis", "temporal", 24, 24, L, "temporal", "none", "measures",
     dict(measures=4), {"measure.facet": "none"}),
    ("7 regions x 2 kinds of growth, in percent", "categorical", 7, 13, B, "nominal", "none", "series",
     dict(series=2, keys=13, whole=False), {"stack": "grouped", "alt.heatmap": "yes", "alt.grid": "yes", "alt.stacked": "yes"}),
    ("profit by 6 units x 4 quarters, some at a loss", "categorical", 6, 24, B, "nominal", "none", "series",
     dict(series=4, keys=24, negative=True), {"alt.heatmap": "yes", "alt.grid": "no"}),
    ("4 regions x 3 products, revenue", "categorical", 4, 12, B, "nominal", "none", "series",
     dict(series=3, keys=12), {"stack": "stacked"}),
    ("mean ticket by 4 stores x 3 channels, raw rows", "categorical", 4, 900, B, "nominal", "mean", "series",
     dict(series=3, keys=12), {"stack": "grouped"}),
    ("monthly churn rate x 3 segments", "temporal", 24, 72, L, "temporal", "none", "series",
     dict(series=3, keys=72, whole=False), {"alt.area": "yes", "alt.columns": "yes"}),
    ("market share of 5 brands, one row each", "categorical", 5, 5, B, "nominal", "none", "none",
     dict(whole=False), {"alt.pie": "yes"}),
    ("7 currencies x 7 currencies, cross rates from 0.005 to 200", "categorical", 7, 49, "rect", "nominal", "none", "series",
     dict(series=7, keys=49, square=True, orders=4.6, whole=False, reciprocal=True),
     {"measure.scale": "ratio", "alt.heatmap": "no", "alt.bars": "yes", "alt.grid": "yes", "alt.dots": "no"}),
    ("6 cities x 6 cities, distances from 3 to 9000 km", "categorical", 6, 36, "rect", "nominal", "none", "series",
     dict(series=6, keys=36, square=True, orders=3.5), {"measure.scale": "log"}),
    ("4 regions x 3 products, revenue with cents", "categorical", 4, 12, B, "nominal", "none", "series",
     dict(series=3, keys=12, whole=False), {"stack": "grouped", "alt.stacked": "yes"}),
    ("5 years x 3 brands, market shares that add up to 100", "categorical", 5, 15, B, "nominal", "none", "series",
     dict(series=3, keys=15, whole=False, shares=True), {"stack": "stacked", "alt.stacked": "no"}),
    ("6 sites: fixed cost, variable cost and their total, with cents", "categorical", 6, 6, B, "nominal", "none", "measures",
     dict(measures=3, whole=False, parts=True), {"stack": "stacked"}),
    ("4 regions x 3 products, profit with cents, some at a loss", "categorical", 4, 12, B, "nominal", "none", "series",
     dict(series=3, keys=12, whole=False, negative=True), {"stack": "grouped", "alt.stacked": "no"}),
    ("5 teams x 5 teams, goals scored against each other", "categorical", 5, 25, "rect", "nominal", "none", "series",
     dict(series=5, keys=25, square=True), {"measure.scale": "sequential", "alt.bars": "yes"}),
    ("4 regions x 4 products: not the same names", "categorical", 4, 16, B, "nominal", "none", "series",
     dict(series=4, keys=16), {"alt.heatmap": "yes", "alt.bars": "no"}),
    ("5 origins x 5 destinations, raw shipments", "categorical", 5, 800, B, "nominal", "mean", "series",
     dict(series=5, keys=25, square=True), {"alt.heatmap": "yes", "alt.bars": "no"}),
    ("30 countries: gdp and life expectancy, a scatter", "categorical", 30, 30, P, "nominal", "none", "none",
     dict(measures=2, together=1), {"measure.facet": "none"}),
    ("monthly: a rate and a day count",   "temporal",  24,  24, L, "temporal", "none", "none",
     dict(measures=2, together=1), {"alt.area": "no", "alt.scatter": "yes"}),
    # scatter
    ("30 countries: gdp and life expectancy", "categorical", 30, 30, P, "nominal", "none", "none",
     dict(measures=2, together=1),
     {"dimension.channel": "detail", "size": "none", "alt.scatter": "no", "alt.dots": "no", "alt.table": "yes"}),
    ("30 countries: gdp, life expectancy, population", "categorical", 30, 30, P, "nominal", "none", "none",
     dict(measures=3, together=1), {"dimension.channel": "detail", "size": "measure"}),
    ("30 stores, four quarters in columns", "categorical", 30, 30, B, "nominal", "none", "measures", dict(measures=4)),
    ("310 car models in 400 rows, 6 measures on 3 axes", "categorical", 310, 400, P, "nominal", "none", "none",
     dict(measures=6, together=3, groups=3), {"dimension.channel": "detail", "size": "measure", "form": "pairs", "measure.facet": "none", "alt.against": "yes", "alt.pairs": "no", "alt.plain": "yes"}),
    ("190 countries: income, health and population, grouped by region", "categorical", 190, 190, P, "nominal", "none", "none",
     dict(measures=3, together=1, facet1=6, nested=True), {"size": "measure", "facet1": "nested row"}),
    ("340 animals: 80 beak depths, 3 other measurements", "numeric", 80, 340, P, "quantitative", "none", "series",
     dict(cloud=True, measures=3, together=1, series=3, keys=200), {"dimension.channel": "x", "size": "none"}),
    ("30 countries, two indicators, 5000 raw rows", "categorical", 30, 5000, B, "nominal", "mean", "none",
     dict(measures=2, together=1), {"measure.facet": "row"}),
    ("30 countries, 6 indicator columns", "categorical", 30, 30, B, "nominal", "none", "measures", dict(measures=6)),
    ("200 SKUs, one measure",             "categorical", 200, 200, B, "nominal", "none", "none", dict(), {"size": "none"}),
    ("40 stores x 2 measures, raw daily rows", "categorical", 40, 4000, B, "nominal", "mean", "measures", dict(measures=2)),
    ("height against weight, 80 people",  "numeric",   80,  80, P, "quantitative", "none", "none", dict(cloud=True),
     {"dimension.channel": "x", "size": "none", "alt.columns": "no"}),
    ("price, rating and sales of 60 products", "numeric", 60, 60, P, "quantitative", "none", "none",
     dict(cloud=True, measures=2), {"dimension.channel": "x", "size": "measure"}),
    ("temperature against 4 product sales", "numeric", 50, 50, P, "quantitative", "none", "measures",
     dict(cloud=True, measures=4), {"size": "none"}),
    ("8 scattered pairs",                 "numeric",   8,    8, B, "ordinal", "none", "none", dict(cloud=True)),
    ("dose-response, smooth",             "numeric",   40,  40, L, "quantitative", "none", "none", dict(cloud=False)),
    ("3 products: price and units",       "categorical", 3,   3, B, "nominal", "none", "none", dict(measures=2, together=1),
     {"alt.scatter": "no"}),
    ("24 months: spend and signups",      "temporal",  24,  24, L, "temporal", "none", "measures", dict(measures=2),
     {"alt.scatter": "yes", "alt.area": "yes"}),
    # colour scales
    ("monthly spend x 5 age bands",       "temporal",  12,  60, L, "temporal", "none", "series",
     dict(series=5, keys=60, series_ordered=True), {"color.scale": "ordinal"}),
    ("monthly revenue x 4 regions, hues", "temporal",  12,  48, L, "temporal", "none", "series",
     dict(series=4, keys=48), {"color.scale": "categorical", "measure.scale": "sequential"}),
    ("5 regions, wide: 2022 to 2025",     "categorical", 5,   5, B, "nominal", "none", "measures",
     dict(measures=4, measures_ordered=True), {"color.scale": "ordinal"}),
    ("regions as colour, year columns unused as colour", "temporal", 12, 36, L, "temporal", "none", "series",
     dict(series=3, keys=36, measures=2, measures_ordered=True), {"color.scale": "categorical"}),
    ("monthly profit x 3 units, losses",  "temporal",  12,  36, L, "temporal", "none", "series",
     dict(series=3, keys=36, negative=True), {"measure.scale": "diverging"}),
    # placements
    ("5 regions x 4 products: either could be the axis", "categorical", 5, 20, B, "nominal", "none", "series",
     dict(series=4, keys=20, axis_tie=0.48), {"alt.axis": "yes", "alt.colour": "no"}),
    ("24 months x 4 regions: the date is the axis", "temporal", 24, 96, L, "temporal", "none", "series",
     dict(series=4, keys=96, axis_tie=0.12), {"alt.axis": "no"}),
    ("8 products x 3 regions x 4 channels: either could be the colour", "categorical", 8, 96, B, "nominal", "none", "series",
     dict(series=3, facet1=4, keys=96, colour_tie=0.44), {"alt.colour": "yes", "alt.axis": "no"}),
    ("8 products x 3 regions x 40 stores: stores are no colour", "categorical", 8, 960, B, "nominal", "none", "series",
     dict(series=3, facet1=40, keys=960, colour_tie=0.01), {"alt.colour": "no"}),
    ("9 cities within 3 countries: the country could be the colour", "categorical", 9, 9, B, "nominal", "none", "none",
     dict(facet1=3, nested=True, colour_tie=0.5), {"facet1": "nested row", "alt.colour": "yes"}),
    ("190 countries as points, grouped by region: the colour already", "categorical", 190, 190, P, "nominal", "none", "none",
     dict(measures=3, together=1, facet1=6, nested=True, colour_tie=0.5), {"alt.colour": "no"}),
    ("4 regions x 5 products x 4 channels: three columns of names", "categorical", 4, 80, B, "nominal", "none", "series",
     dict(series=4, facet1=5, keys=80, axis_tie=0.48, axis2_tie=0.46, colour_tie=0.45),
     {"alt.axis": "yes", "alt.axis2": "yes", "alt.axis3": "no", "alt.colour": "yes", "alt.colour2": "no"}),
    ("2 years x 3 regions x 3 products x 2 channels: either facet could be the colour", "temporal", 2, 36, B, "ordinal", "none", "series",
     dict(series=2, facet1=3, facet2=3, keys=36, colour_tie=0.47, colour2_tie=0.47), {"alt.colour": "yes", "alt.colour2": "yes"}),
    ("32 car models, 11 numbers, 7 of them small enough to share an axis, 4 axes in all: a point per car", "categorical", 32, 32, P, "nominal", "none", "none",
     dict(measures=11, together=7, groups=4), {"size": "measure", "form": "pairs"}),
    ("32 regions, revenue for 8 years on one axis: bars", "categorical", 32, 32, B, "nominal", "none", "measures",
     dict(measures=8, together=8, groups=1)),
    ("9 presidents, each with a first and a last year in office: a bar from one to the other", "categorical", 9, 9, B, "nominal", "none", "measures",
     dict(measures=2, span=True), {"form": "range", "alt.plain": "yes"}),
    ("53 monarchs with the start and the end of the reign: a range, not a point per monarch", "categorical", 53, 53, B, "nominal", "none", "measures",
     dict(measures=2, span=True), {"form": "range"}),
    ("4 regions, this year above last year in each: too few rows to call it a range", "categorical", 4, 4, B, "nominal", "none", "measures",
     dict(measures=2, span=True), {"form": "plain", "alt.plain": "no"}),
    ("1,460 houses, price against living area: the points hide each other", "numeric", 860, 1460, P, "quantitative", "none", "none",
     dict(cloud=True), {"form": "density", "alt.plain": "yes"}),
    ("600 customers, spend against age: points", "numeric", 53, 600, P, "quantitative", "none", "none",
     dict(cloud=True), {"form": "plain"}),
    ("3,376 airports with latitude and longitude: a map", "categorical", 3376, 3376, P, "nominal", "none", "none",
     dict(measures=2, together=1, position=True), {"form": "map", "alt.plain": "yes"}),
    ("9 cities within 3 countries, one value each: a treemap is offered", "categorical", 9, 9, B, "nominal", "none", "none",
     dict(facet1=3, nested=True), {"alt.treemap": "yes"}),
    ("profit by 8 units, some below zero: no treemap", "categorical", 8, 8, B, "nominal", "none", "none",
     dict(negative=True), {"alt.treemap": "no"}),
    ("2 groups of 1,000 values, read as means: the spread is the other reading", "categorical", 2, 2000, B, "nominal", "mean", "none",
     dict(spread_tie=0.3), {"alt.spread": "yes"}),
    ("1,000 values in bins, a panel per group: the mean is the other reading", "numeric", 900, 2000, B, "quantitative", "count", "none",
     dict(measures=0, whole=False, facet1=2, keys=1000, spread_tie=0.3), {"dimension.channel": "x", "bin": "binned", "facet1": "row", "alt.spread": "yes"}),
    ("30 countries, 5,000 orders: too many groups for the spread", "categorical", 30, 5000, B, "nominal", "mean", "none",
     dict(spread_tie=0.0), {"alt.spread": "no"}),
    ("cancer rate for 170 countries: the countries on a map, coloured by the rate", "categorical", 170, 170, B, "nominal", "none", "none",
     dict(geo=True), {"form": "areas", "alt.plain": "yes", "alt.areas": "no"}),
    ("population of 51 states: a map", "categorical", 51, 51, B, "nominal", "none", "none",
     dict(geo=True), {"form": "areas"}),
    ("revenue in 8 countries: bars, and the map as another choice", "categorical", 8, 8, B, "nominal", "none", "none",
     dict(geo=True), {"form": "plain", "alt.areas": "yes"}),
    ("orders in 40 countries, raw rows: a mean per country, no map", "categorical", 40, 5000, B, "nominal", "mean", "none",
     dict(geo=True), {"form": "plain", "alt.areas": "no"}),
    ("60 countries with two numbers: a scatter, and a map for each number one click away", "categorical", 60, 60, P, "nominal", "none", "none",
     dict(geo=True, measures=2, together=1), {"form": "plain", "alt.areas": "yes"}),
    ("170 products by name, one value each: no place, no map", "categorical", 170, 170, B, "nominal", "none", "none",
     dict(), {"form": "plain", "alt.areas": "no"}),
    ("3,000 artists, a name and text about each, no number: the table", "categorical", 3000, 3000, B, "nominal", "count", "none",
     dict(measures=0, whole=False), {"form": "table", "alt.table": "no", "alt.plain": "yes"}),
    ("90 tickets of 6 teams, no number: counted, not listed", "categorical", 6, 90, B, "nominal", "count", "none",
     dict(measures=0, whole=False), {"form": "plain"}),
    ("244 bills by 4 days: a mean per day, and every bill as a point or the days as boxes", "categorical", 4, 244, B, "nominal", "mean", "none",
     dict(whole=False), {"alt.strip": "yes", "alt.boxplot": "yes"}),
    ("244 bills by day and sex: the same with a colour", "categorical", 4, 244, B, "nominal", "mean", "series",
     dict(whole=False, series=2, keys=8), {"alt.strip": "yes", "alt.boxplot": "yes"}),
    ("244 bills and their tips by 4 days: two means per day, and the rows or boxes of each number", "categorical", 4, 244, B, "nominal", "mean", "measures",
     dict(whole=False, measures=2, together=2), {"alt.strip": "yes", "alt.boxplot": "yes"}),
    ("400 salaries by 6 departments, a few of them ten times the rest: the median of each, since the mean follows the few", "categorical", 6, 400, B, "nominal", "median", "none",
     dict(whole=False, skew=3.2), {"alt.boxplot": "yes"}),
    ("400 heights by 6 teams, a bell: the mean", "categorical", 6, 400, B, "nominal", "mean", "none",
     dict(whole=False, skew=0.2), {}),
    ("revenue of 30 companies, one row each, a few giants: nothing to average", "categorical", 30, 30, B, "nominal", "none", "none",
     dict(skew=3.5), {}),
    ("visits by 8 pages and 7 days, from 0 to 90,000: a heatmap is offered, and its colour needs equal steps for equal factors down to zero", "categorical", 8, 56, B, "nominal", "none", "series",
     dict(series=7, keys=56, reach=4.9), {"measure.scale": "symlog", "alt.heatmap": "yes"}),
    ("profit by 8 units and 6 months, from -40,000 to 900,000 and some of 50: the same with two hues", "categorical", 8, 48, B, "nominal", "none", "series",
     dict(series=6, keys=48, reach=4.2, negative=True), {"measure.scale": "symlog"}),
    ("profit by 8 units and 6 months between -40 and 90: two hues on an even scale", "categorical", 8, 48, B, "nominal", "none", "series",
     dict(series=6, keys=48, reach=0.9, negative=True), {"measure.scale": "diverging"}),
    ("12 teams, 2 or 3 results each: the mean with the spread of its rows, and no curve of 2 points", "categorical", 12, 30, B, "nominal", "mean", "none",
     dict(whole=False), {"alt.errorbars": "yes", "alt.smooth": "no"}),
    ("2 groups of 150 reaction times as means: the curve of each group is one click away", "categorical", 2, 300, B, "nominal", "mean", "none",
     dict(whole=False), {"alt.smooth": "yes", "alt.errorbars": "yes", "alt.boxplot": "yes"}),
    ("115 ratings in bins: the same as a smooth curve", "numeric", 40, 115, B, "quantitative", "count", "none",
     dict(measures=0, whole=False), {"dimension.channel": "x", "bin": "binned", "alt.smooth": "yes", "alt.errorbars": "no"}),
    ("price and demand by month, 24 months: the path the two take against each other", "temporal", 24, 24, L, "temporal", "none", "none",
     dict(measures=2, together=1), {"alt.path": "yes", "alt.scatter": "yes"}),
    ("three measures by month: a path has two axes only", "temporal", 24, 24, L, "temporal", "none", "none",
     dict(measures=3, together=1), {"alt.path": "no"}),
    ("price and demand by region: no order, no path", "categorical", 8, 8, B, "nominal", "none", "none",
     dict(measures=2, together=1), {"alt.path": "no"}),
    ("revenue by 6 regions and 3 products, totals that differ: each region as shares of its own total", "categorical", 6, 18, B, "nominal", "none", "series",
     dict(series=3, keys=18), {"alt.share": "yes"}),
    ("shares of 3 parties in 6 regions that sum to 100 already: nothing to gain", "categorical", 6, 18, B, "nominal", "none", "series",
     dict(series=3, keys=18, shares=True, whole=False), {"alt.share": "no"}),
    ("profit by region and product with losses: no shares of a total below zero", "categorical", 6, 18, B, "nominal", "none", "series",
     dict(series=3, keys=18, negative=True), {"alt.share": "no"}),
    ("12 projects with a start and an end: bars from one to the other, or the two ends joined", "categorical", 12, 12, B, "nominal", "none", "measures",
     dict(measures=2, together=2, span=True), {"form": "range", "alt.dumbbell": "yes"}),
    ("12 regions with revenue and cost, neither always the larger: no ends to join", "categorical", 12, 12, P, "nominal", "none", "none",
     dict(measures=2, together=2), {"alt.dumbbell": "no"}),
    ("12 teams, 2 or 3 results each: points, and too few for a box", "categorical", 12, 30, B, "nominal", "mean", "none",
     dict(whole=False), {"alt.strip": "yes", "alt.boxplot": "no"}),
    ("revenue by 5 regions, one row each: nothing to spread", "categorical", 5, 5, B, "nominal", "none", "none",
     dict(), {"alt.strip": "no", "alt.boxplot": "no", "alt.parallel": "no"}),
    ("32 cars with 11 numbers each: a line per car across all of them", "categorical", 32, 32, P, "nominal", "none", "none",
     dict(measures=11, together=7, groups=4, whole=False), {"alt.parallel": "yes"}),
    ("5 products with 4 quarters each: parallel lines are offered too", "categorical", 5, 5, B, "nominal", "none", "measures",
     dict(measures=4), {"alt.parallel": "yes"}),
    ("a share price between 180 and 220 over a year: the axis need not start at zero", "temporal", 250, 250, L, "temporal", "none", "none",
     dict(floor=0.82, whole=False), {"measure.zero": "free", "line.points": "no"}),
    ("revenue from 20 to 400 over 12 months: from zero, a mark on each month", "temporal", 12, 12, L, "temporal", "none", "none",
     dict(floor=0.05), {"measure.zero": "zero", "line.points": "yes"}),
    ("bars of values between 90 and 100: bars are lengths, always from zero", "categorical", 8, 8, B, "nominal", "none", "none",
     dict(floor=0.9), {"measure.zero": "zero"}),
    ("5,000 ages and nothing else: a histogram of up to 40 bins", "numeric", 70, 5000, B, "quantitative", "count", "none",
     dict(measures=0, whole=False), {"dimension.channel": "x", "bin": "binned", "bin.max": "40"}),
    ("60 ages: ten bins are enough", "numeric", 30, 60, B, "quantitative", "count", "none",
     dict(measures=0, whole=False), {"dimension.channel": "x", "bin": "binned", "bin.max": "10"}),
    ("a reading for each hour of 30 days: day against hour as a grid of colours; the 24 lines, or one line over the days and hours, one click away", "temporal", 30, 720, L, "temporal", "none", "series",
     dict(series=24, keys=720, series_ordered=True, hours=True, whole=False), {"form": "heatmap", "alt.plain": "yes", "alt.heatmap": "no", "color.scale": "two hues", "alt.moment": "yes"}),
    ("two readings for each hour of 30 days: a grid has one colour for a cell, so the lines stay", "temporal", 30, 720, L, "temporal", "none", "series",
     dict(series=24, keys=720, series_ordered=True, hours=True, whole=False, measures=2, together=1), {"form": "plain"}),
    ("a reading by day for each of 24 sensors: no hours, so lines", "temporal", 30, 720, L, "temporal", "none", "series",
     dict(series=24, keys=720, series_ordered=True, whole=False), {"form": "plain", "alt.heatmap": "yes"}),
    ("the same without an hour column: 24 stations", "temporal", 30, 720, L, "temporal", "none", "none",
     dict(facet1=24, keys=720, whole=False), {"alt.moment": "no"}),
    ("a log of 900 events on 300 days, no measure: counted by the month", "temporal", 300, 900, L, "temporal", "count", "none",
     dict(measures=0, whole=False), {"time.unit": "month"}),
    ("events on 20 days: counted by the day", "temporal", 20, 45, L, "temporal", "count", "none",
     dict(measures=0, whole=False), {"time.unit": "none"}),
    ("a temperature for 24 hours of 14 days: 24 colours in an order are two hues", "temporal", 14, 336, L, "temporal", "none", "series",
     dict(series=24, series_ordered=True, keys=336, whole=False), {"color.scale": "two hues"}),
    ("three annual totals: bars, and a line one click away", "temporal", 3, 3, B, "ordinal", "none", "none",
     dict(), {"alt.line": "yes"}),
    ("revenue by 12 months by name: bars in the order of the file, or a line", "categorical", 12, 12, B, "nominal", "none", "none",
     dict(ordered=True), {"alt.line": "yes", "sort": "none"}),
    ("revenue by 5 regions: names in no order have no line", "categorical", 5, 5, B, "nominal", "none", "none",
     dict(), {"alt.line": "no", "alt.grouped": "no"}),
    ("units by 6 products and 3 channels, whole numbers: stacked, or side by side", "categorical", 6, 18, B, "nominal", "none", "series",
     dict(series=3, keys=18), {"stack": "stacked", "alt.grouped": "yes", "alt.stacked": "no"}),
    ("40 countries with 3 numbers each: a small map for each number is offered", "categorical", 40, 40, P, "nominal", "none", "none",
     dict(geo=True, measures=3, together=1, whole=False), {"alt.areas": "yes"}),
    ("140 countries with 17 numbers each: still a map for each number, one click away", "categorical", 140, 140, P, "nominal", "none", "none",
     dict(geo=True, measures=17, together=1, whole=False), {"alt.areas": "yes"}),
    ("26 laptops with 4 numbers: a size would show three and leave one out, so every pair of the four, and the points with a size one click away", "categorical", 26, 26, P, "nominal", "none", "none",
     dict(measures=4, together=1), {"form": "pairs", "size": "measure", "alt.pairs": "no", "alt.against": "yes", "alt.plain": "yes", "alt.bubble": "no"}),
    ("26 laptops with 3 numbers: the third is the size, and every pair is one click away", "categorical", 26, 26, P, "nominal", "none", "none",
     dict(measures=3, together=1), {"form": "plain", "size": "measure", "alt.pairs": "yes", "alt.against": "yes"}),
    ("8 regions with revenue, cost, staff and stores: bars, and every pair of the four or one against the rest", "categorical", 8, 8, B, "nominal", "none", "none",
     dict(measures=4, together=1), {"alt.pairs": "yes", "alt.against": "yes"}),
    ("4 regions with 4 numbers: too few points for a scatter of any pair", "categorical", 4, 4, B, "nominal", "none", "none",
     dict(measures=4, together=1), {"alt.pairs": "no", "alt.against": "no"}),
    ("2,000 customers with 5 numbers: every pair, also where the points are many", "categorical", 2000, 2000, P, "nominal", "none", "none",
     dict(measures=5, together=1), {"form": "pairs"}),
    ("one number",                        "categorical", 1,   1, T, "nominal", "none", "none", dict(),
     {"alt.table": "no", "alt.dots": "no", "alt.pie": "no", "alt.columns": "no"}),
]


def judged():
    for desc, kind, d, n, mark, dtype, agg, *rest in JUDGED:
        color, extra, more = (rest + ["none", {}, {}][len(rest):])
        label = {"mark": mark, "dimension.type": dtype, "measure.aggregate": agg, "color": color, **more}
        if mark in (B, L):
            label.setdefault("dimension.channel", "x" if mark == L else "y")
        yield desc, (kind, d, n), extra, label


def main():
    print("== judged cases ==")
    names = [name for name, _ in HEADS]
    wrong = 0
    for desc, base, extra, label in judged():
        got = dict(zip(names, decode(forward(features(*base, **extra)))))
        bad = {k: v for k, v in label.items() if got[k] != v}
        wrong += bool(bad)
        shown = "/".join(got[k] for k in names[:5]) + f"  facets {got['facet1']}, {got['facet2']}  sort {got['sort']}" \
                + "  alt " + (", ".join(a for a in ALTERNATIVES if got["alt." + a] == "yes") or "none")
        print(f"{desc:46s} {shown}" + (f"  <-- MISMATCH, judged {bad}" if bad else ""))
    print(f"judged: {len(JUDGED) - wrong}/{len(JUDGED)} agree\n")

    print("== fidelity to reference rule (grid) ==")
    total = bad = 0
    splits = [dict(), dict(measures=0), dict(measures=0, whole=False), dict(measures=0, series=3, whole=False),
              dict(measures=0, cloud=True, whole=False), dict(measures=0, negative=False, facet1=3, whole=False)]
    for m in (2, 10, 11):
        splits.append(dict(measures=m))
    for sd in (1, 2, 4, 5, 10, 11):
        splits.append(dict(series=sd))
    for m in (3, 4, 5):
        splits.append(dict(measures=m))
    splits += [dict(series=3, series_ordered=True), dict(measures=4, measures_ordered=True),
               dict(series=3, measures=3, measures_ordered=True), dict(series=11, measures=3, measures_ordered=True),
               dict(series=3, measures=3, series_ordered=True, measures_ordered=True), dict(series_ordered=True),
               dict(cloud=True), dict(cloud=True, measures=2), dict(cloud=True, measures=3),
               dict(cloud=True, series=3), dict(negative=True), dict(negative=True, series=3), dict(negative=True, measures=2),
               dict(negative=True, measures=3),
               dict(measures=5, together=2), dict(measures=2, together=1), dict(measures=3, together=1),
               dict(measures=12, together=3), dict(measures=2, together=1, cloud=True),
               dict(measures=5, together=5, negative=True), dict(measures=3, together=2, series=3),
               dict(measures=6, together=2, groups=4), dict(measures=4, together=2, groups=2),
               dict(measures=6, together=3, groups=3), dict(measures=3, together=1, facet1=6, nested=True),
               dict(measures=2, series=3), dict(measures=5, series=3), dict(measures=4, together=1, cloud=True),
               dict(whole=False), dict(whole=False, series=3), dict(whole=False, measures=3), dict(whole=False, series=3, shares=True),
               dict(whole=False, measures=3, parts=True), dict(whole=False, series=3, negative=True),
               dict(series=3, square=True), dict(series=3, square=True, measures=2), dict(series=3, square=True, negative=True),
               dict(orders=3.0), dict(orders=3.0, series=3, square=True), dict(orders=1.0, series=3),
               dict(orders=3.0, reciprocal=True), dict(orders=1.0, reciprocal=True, series=3, square=True),
               dict(orders=3.0, reciprocal=True, series=3, square=True, whole=False),
               dict(reciprocal=True, negative=True, series=3, square=True),
               dict(axis_tie=0.5), dict(axis_tie=0.3, series=3), dict(axis_tie=0.1, series=3), dict(axis_tie=0.45, measures=3),
               dict(colour_tie=0.5, facet1=3, nested=True), dict(colour_tie=0.4, facet1=4, series=3),
               dict(colour_tie=0.05, facet1=40, series=3), dict(colour_tie=0.5, facet1=6, nested=True, measures=3, together=1),
               dict(axis_tie=0.5, colour_tie=0.5, facet1=4, series=3), dict(axis_tie=0.26, cloud=True, measures=2),
               dict(axis_tie=0.5, axis2_tie=0.4, axis3_tie=0.3, series=3), dict(axis_tie=0.5, axis2_tie=0.1),
               dict(colour_tie=0.4, colour2_tie=0.45, facet1=3, facet2=3, series=3),
               dict(colour2_tie=0.45, facet1=40, facet2=3, series=3, colour_tie=0.02),
               dict(span=True, measures=2), dict(span=True, measures=2, facet1=3, nested=True), dict(span=True, measures=3),
               dict(position=True, measures=2), dict(position=True, measures=3, series=3), dict(position=True, measures=2, cloud=True),
               dict(cloud=True, measures=1), dict(negative=True), dict(span=True, measures=2, series=3),
               dict(geo=True), dict(geo=True, series=3), dict(geo=True, measures=2), dict(geo=True, measures=0, whole=False),
               dict(geo=True, negative=True), dict(geo=True, facet1=3, nested=True), dict(geo=True, position=True, measures=3),
               dict(floor=0.8), dict(floor=0.8, cloud=True), dict(floor=0.8, series=3), dict(floor=0.3), dict(floor=0.8, measures=2),
               dict(series=11, series_ordered=True), dict(series=24, series_ordered=True), dict(series=24),
               dict(skew=2.5), dict(skew=2.5, series=3), dict(skew=0.8), dict(skew=2.5, measures=2), dict(skew=2.5, cloud=True),
               dict(reach=3.0, negative=True), dict(reach=3.0, series=3), dict(reach=1.0, negative=True, series=3), dict(reach=3.0, series=3, square=True),
               dict(series=24, series_ordered=True, hours=True), dict(series=8, hours=True), dict(series=8, hours=True, measures=2),
               dict(geo=True, measures=3), dict(geo=True, measures=5), dict(geo=True, measures=2, series=3),
               dict(whole=False, measures=0, series=3, ordered=True), dict(series=3, ordered=True), dict(measures=3, ordered=True),
               dict(spread_tie=0.3), dict(spread_tie=0.9), dict(spread_tie=0.1), dict(spread_tie=0.3, measures=0, facet1=3)]
    for f1, nested, f2, ordered in itertools.product((0, 3, 4, 5, 40), (False, True), (0, 3), (False, True)):
        splits.append(dict(facet1=f1, nested=nested and f1 > 0, facet2=f2 if f1 else 0, ordered=ordered,
                           series=3 if f2 else 0))
    for kind in ["temporal", "numeric", "categorical"]:
        for d, mult in itertools.product([1, 2, 3, 4, 5, 6, 8, 11, 12, 13, 24, 30, 100, 399],
                                         [1, 1.004, 1.02, 1.3, 1.5, 2, 3, 5, 8, 20, 100]):
            n = int(d * mult)
            for extra in splits:
                for keys in {d, n, (d + n) // 2}:
                    args = dict(extra, keys=keys)
                    got, ref = decode(forward(features(kind, d, n, **args))), reference(kind, d, n, **args)
                    total += 1
                    if got != ref:
                        bad += 1
                        if bad <= 15:
                            heads = [name for name, _ in HEADS]
                        print(f"  disagree: {kind} d={d} n={n} {args} " + ", ".join(
                            f"{h}: {g} (rule {f})" for h, g, f in zip(heads, got, ref) if g != f))
    print(f"grid: {total - bad}/{total} agree")


if __name__ == "__main__":
    main()
