"""CSV -> type network -> chart network -> Vega-Lite spec.

The two networks make every decision:

    type_net    which way the table lies, whether it has a header, what
                each column is, and which columns to chart
    chart_net   the mark, the channel and type of the dimension, the
                aggregate of the measure, and what colour splits by

The networks decide in one forward pass, without cutting or turning the
table: the header is a soft mask and the orientation a mixture. The code
here is plumbing: it reads the file and, once the networks have decided,
writes the tokens into a spec with the data of the columns that the
attention points at.

    python3 python/pipeline.py data.csv            # the network's fragment
    python3 python/pipeline.py data.csv --spec     # a complete spec with data
"""
import argparse
import csv
import datetime
import json
import math
import pathlib
import re
import sys

import chart_net
import limits
import input_net
import type_net

MONTHS = ["jan", "feb", "mar", "apr", "may", "jun", "jul", "aug", "sep", "oct", "nov", "dec"]


# ---- formatting values for Vega (after the networks have decided) --------
parse_number = type_net.number_value     # the network's own reader: one reading of every number


def to_iso(s, day_first=None):
    """Rewrites a date as ISO local time, which is what Vega reads. The
    network has already decided that the column holds dates; this only
    changes the spelling. Returns None for a spelling it does not know."""
    seconds = type_net.epoch_seconds(s)
    if seconds is not None:                      # a timestamp: the same moment, spelled in UTC
        return datetime.datetime.fromtimestamp(seconds, datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%S")
    time = "00:00:00"
    m = re.fullmatch(r"(.+?)[T ](\d{1,2}):(\d{2})(?::(\d{2})(?:\.\d+)?)?(?:Z|[+-]\d{2}:?\d{2})?", s)
    if m:
        s, time = m.group(1), f"{int(m.group(2)):02d}:{m.group(3)}:{m.group(4) or '00'}"
    parts = [p.lower() for p in re.split(r"[-/. ,]+", s) if p]
    year = lambda p: int(p) if re.fullmatch(r"\d{4}", p) else None
    num = lambda p, hi: int(p) if re.fullmatch(r"\d{1,2}", p) and 1 <= int(p) <= hi else None
    month = lambda p: MONTHS.index(p[:3]) + 1 if p[:3] in MONTHS and p.isalpha() else None
    quarter = lambda p: (int(p[1]) - 1) * 3 + 1 if re.fullmatch(r"q[1-4]", p) else None
    y = mo = d = None
    if len(parts) == 1:
        y, mo, d = year(parts[0]), 1, 1
    elif len(parts) == 2:
        a, b = parts
        d = 1
        if year(a):
            y, mo = year(a), num(b, 12) or quarter(b) or month(b)
        else:
            y, mo = year(b), quarter(a) or month(a)
    elif len(parts) == 3:
        a, b, c = parts
        if year(a):
            y, mo, d = year(a), num(b, 12), num(c, 31)
        else:
            y = year(c) or (2000 + int(c) if re.fullmatch(r"\d{2}", c) else None)
            if month(b):
                mo, d = month(b), num(a, 31)
            elif month(a):
                mo, d = month(a), num(b, 31)
            elif not day_first and num(a, 12):     # the network read the column as month first
                mo, d = num(a, 12), num(b, 31)
            else:                                  # day first; also where the first part is no month
                mo, d = num(b, 12), num(a, 31)
    return f"{y:04d}-{mo:02d}-{d:02d}T{time}" if y and mo and d else None


# ---- the pipeline ---------------------------------------------------------
def read_table(path):
    """Reads a file as text and lets the input network clean it. Returns a
    plain rectangle of text, in which no row or column is special, and
    what the input network decided."""
    text = sys.stdin.read() if path == "-" else open(path, newline="", encoding="utf-8-sig").read()
    grid, info = input_net.clean(text)
    if not grid or not grid[0]:
        raise SystemExit("the input has no cells")
    return grid, info


def read_grid(path):
    return read_table(path)[0]


def role_of(rd, c):
    """The role of a column as it is used: a number that is drawn as a
    measure is a measure, and a code that was set aside is a dimension,
    whatever the column looked like on its own."""
    role = type_net.ROLES[int(rd["p_roles"][c].argmax())]
    if role == "dimension" and rd["measured"][c] > 0.5:      # also where its spread is drawn and the rows are counted
        return "measure"
    if role == "measure" and rd["aside"][c] > 0.5:
        return "dimension"
    return role


def recommend(grid, info=None, placement=None):
    """Runs both networks on a clean rectangle of text. Returns a dict with
    every decision and what the spec writer needs. `info` is what the input
    network decided, if it cleaned the table: the units it took off the
    numbers go into the names of their columns. `placement` asks for
    another placement of the columns, one that the chart network offered
    as an alternative: the same weights then decide that chart."""
    source = grid
    # One forward pass. The type network reads the table both as it lies
    # and turned; the chart network runs on each reading, and the two
    # answers are mixed by the orientation probabilities.
    p_orientation, readings = type_net.forward(grid, placement)
    made = [k for k in (0, 1) if readings[k] is not None]
    probs = sum(p_orientation[k] * chart_net.forward(readings[k]["inputs"]) for k in made) \
        / sum(p_orientation[k] for k in made)
    mark, channel, dtype, aggregate, color, facet1, facet2, sort, size, color_scale, measure_scale, measure_facet, stack, bins, form, zero, bin_max, time_unit, points, *_ = \
        chart_net.decode(probs)
    # The score of each alternative is the probability of yes in its head.
    names3 = [f"{head}={token}" for head, tokens in chart_net.HEADS for token in tokens]
    alt_scores = {a: float(probs[names3.index(f"alt.{a}=yes")]) for a in chart_net.ALTERNATIVES}

    # From here on, plumbing: make the table the networks decided on, so
    # that the spec writer has concrete rows and columns to take data from.
    k = int(p_orientation.argmax())
    rd = readings[k]
    if k == 1:                                   # records in columns: turn the table
        grid = [list(row) for row in zip(*grid)]
    if rd["across"] > 0.5 and placement is None:
        # A cross table written wide. The type network has seen that the titles of the measures are the
        # names of the rows; the table is written out as a row for each pair and read again.
        return recommend(*lengthen(grid, rd, info, k))
    has_header = rd["p_header"][0] > 0.5
    names = [t or f"column {i + 1}" for i, t in enumerate(grid[0])] if has_header else \
            [f"column {i + 1}" for i in range(len(grid[0]))]
    if has_header:
        grid = grid[1:]
    grid = one_spelling(grid)
    # A unit that the input network took off the numbers goes into the title of its column.
    units = ((info or {}).get("row_units" if k == 1 else "column_units") or []) + [""] * len(names)
    titles = [f"{name} ({unit})" if unit and unit.lower() not in name.lower() else name
              for name, unit in zip(names, units)]
    n = len(names)
    # The measures by axis; the largest group is the one that a single chart colours.
    groups = [[c for c in range(n) if g[c] > 0.5] for g in rd["groups"]]
    measures = [c for c in range(n) if rd["measure_w"][c] > 0.5]
    pointed = lambda attention: int(attention.argmax()) if attention.argmax() < n else None
    if not measures:
        # No measure: the chart network has decided to count the rows. The
        # spec writer gets a column to count, one cell per row.
        grid = [row + ["1"] for row in grid]
        names, titles, units = names + [COUNTED], titles + [COUNTED], units[:n] + [""]
        measures, groups = [n], [[n]]
    return dict(source=source, width=n, grid=grid, names=names, titles=titles, units=units[:len(names)], columns=[[row[c] for row in grid] for c in range(len(names))],
                roles=[role_of(rd, c) for c in range(n)], p_roles=rd["p_roles"],
                orientation=type_net.ORIENTATION[k], p_orientation=p_orientation,
                header="header" if has_header else "no header", p_header=rd["p_header"],
                candidates=rd["candidates"],                 # the columns that other placements would move
                spread=rd["spread"],                         # the measure is on the axis, in bins, a panel per group
                di=pointed(rd["dim"]), si=pointed(rd["colour"]),
                f1=pointed(rd["facet1"]), f2=pointed(rd["facet2"]),
                measures=measures,
                groups=groups, together=max(groups, key=len, default=[]),
                totals=[c for c in range(n) if rd["total"][c] > 0.5],        # measures that are the sum of others
                scatter_measures=[pointed(a) for a in rd["measure_slots"] if pointed(a) is not None],
                day_first=[bool(p[1] > 0.5) for p in rd["date_order"]],
                inputs=rd["inputs"], probs=probs,
                mark=mark, channel=channel, type=dtype, aggregate=aggregate, color=color,
                facet1=facet1, facet2=facet2, sort=sort, size=size, alt_scores=alt_scores,
                color_scale=color_scale, measure_scale=measure_scale, measure_facet=measure_facet, stack=stack, bin=bins, form=form, place=rd["place"],
                zero=zero, bin_max=int(bin_max), time_unit=time_unit, points=points,
                rough=rd["rough"], input=info)


def lengthen(grid, rd, info, k):
    """A wide cross table as a long one: the name of the row, the title of the column, the value.
    Returns the new rectangle and what the input network would have said of it."""
    n = len(grid[0])
    di = int(rd["dim"].argmax())
    across = [c for c in range(n) if rd["measure_w"][c] > 0.5]
    name = grid[0][di]
    long = [[name or "row", name or "column", "value"]]
    long += [[row[di], grid[0][c], row[c]] for row in grid[1:] for c in across]
    units = ((info or {}).get("row_units" if k == 1 else "column_units") or []) + [""] * n
    shared = {units[c] for c in across}
    return long, {**(info or {}), "column_units": ["", "", shared.pop() if len(shared) == 1 else ""], "row_units": [],
                  "lengthened": [len(grid) - 1, len(across)]}


def one_spelling(grid):
    """The networks compare cells without regard to case or to runs of
    spaces: North, north and NORTH  are one value. Each is written here as
    the column first spelled it, so that the chart has one mark for it."""
    first = [{} for _ in grid[0]] if grid else []
    key = lambda s: "".join(ch.lower() if ch < "\x80" else ch for ch in s)
    out = []
    for row in grid:
        cells = [" ".join(cell.split()) for cell in row]
        out.append([first[c].setdefault(key(cell), cell) for c, cell in enumerate(cells)])
    return out


COUNTED = "number of rows"       # the name of the measure where the rows are counted


def said(r):
    """The aggregate as the first words of a title: "mean of ". A count says it in its name."""
    return f"{r['aggregate']} of " if r["aggregate"] in ("mean", "median") else ""


ROW_SORT = {"op": "mean", "order": "descending"}     # panels down the page: largest first


# Names as colours: a set of hues, or for names with an order, Vega's ramp of one hue.
COLOUR_TYPE = {"categorical": "nominal", "ordinal": "ordinal", "two hues": "ordinal"}


def colour_domain(r):
    """The values of the colour field in the order of the table. Written
    into every spec, so that a value keeps its colour from chart to chart."""
    if r["color"] == "measures":
        return None
    seen = dict.fromkeys(row[r["si"]] for row in r["grid"] if row[r["si"]])
    return list(seen)


def drawn(r):
    """The measure columns that the chart shows."""
    if r["measure_facet"] != "none":
        return r["measures"]
    return r["together"] if r["color"] == "measures" else r["measures"][:1]


def lone_points(values, fields):
    """True if a value stands between two gaps of its line, where a line has nothing to draw."""
    lines = {}
    for v in values:
        lines.setdefault(tuple(v.get(f) for f in fields), []).append(v["value"] is not None)
    return any(a[i] and not any(a[max(i - 1, 0):i]) and not any(a[i + 1:i + 2])
               for a in lines.values() if not all(a) for i in range(len(a)))


def without_totals(r, spec):
    """In a stack of measure columns, a column that is the total of the
    others would count everything twice: it is left out of the stack."""
    enc = spec["encoding"]
    if r["color"] != "measures" or "color" not in enc:
        return
    shown = r["measures"] if r["measure_facet"] != "none" else r["together"]
    domain = enc["color"]["scale"]["domain"]
    totals = [key for key, i in zip(domain, shown) if i in r["totals"]]
    if totals and len(totals) < len(domain):
        spec.setdefault("transform", []).append({"filter": {"not": {"field": "key", "oneOf": totals}}})
        enc["color"]["legend"] = {"values": [key for key in domain if key not in totals]}


def side_by_side(r, spec):
    """Bars of several colours stand next to each other, unless the numbers
    show that they add up: then they are stacked."""
    enc = spec["encoding"]
    if r["stack"] == "stacked":
        without_totals(r, spec)
    elif "color" in enc:
        along = "y" if "y" in enc and enc["y"].get("field") == "dim" else "x"
        enc[along + "Offset"] = {"field": enc["color"]["field"], "sort": enc["color"]["scale"]["domain"]}


def fragment(r):
    """The part of the spec that the chart network decides, and nothing else.

    It names no columns. With color = measures, the measure columns are
    folded into the pair (key, value); their names go into the empty fold
    list when the full spec is written.
    """
    m = {"aggregate": r["aggregate"]} if r["aggregate"] != "none" else {}
    if r["mark"] == "text":
        return {"mark": "text", "encoding": {"text": {"type": "quantitative", **m}}}
    if r["channel"] == "detail":                 # names label the points; two measures are the axes
        enc = {"x": {"type": "quantitative", **m}, "y": {"type": "quantitative", **m},
               "detail": {"type": "nominal"}}
        if r["size"] == "measure":
            enc["size"] = {"type": "quantitative", **m}
        if r["color"] == "series":
            enc["color"] = {"type": COLOUR_TYPE[r["color_scale"]]}
        return {"mark": "point", "encoding": enc}
    dim = {"type": r["type"]}
    if r["mark"] == "bar":
        dim["sort"] = {"none": None, "ascending": "ascending", "-measure": "-x"}[r["sort"]]
    enc = {r["channel"]: dim}
    spec = {"mark": r["mark"]}
    if r["color"] == "series":
        enc["color"] = {"type": COLOUR_TYPE[r["color_scale"]]}
    elif r["color"] == "measures":
        spec["transform"] = [{"fold": []}]
        m["field"] = "value"
        enc["color"] = {"field": "key", "type": COLOUR_TYPE[r["color_scale"]]}
    if m:
        enc["x" if r["channel"] == "y" else "y"] = m
    if r["size"] == "measure":
        enc["size"] = {"type": "quantitative", **{k: v for k, v in m.items() if k == "aggregate"}}
    if r["facet1"] in ("row", "nested row"):
        enc["row"] = {"type": "nominal", "sort": dict(ROW_SORT)}
    elif r["facet1"] == "column":
        enc["column"] = {"type": "nominal"}
    if r["facet2"] == "column":
        enc["column"] = {"type": "nominal"}
        # With panels both down and across, Vega-Lite orders the labels of sorted rows
        # differently from the rows themselves. The rows keep their plain order there.
        enc.get("row", {}).pop("sort", None)
    spec["encoding"] = enc
    if r["facet1"] == "nested row":           # each parent shows only its own children
        spec["resolve"] = {"scale": {r["channel"]: "independent"}}
    return spec


def full_spec(r):
    """The spec that renders, with a hover: every mark says its values."""
    spec = written_spec(r)
    # Labels on an axis of names or of dates as steps are left out where they
    # would run into each other: every mark is drawn, not every label.
    spec["config"] = {**spec.get("config", {}), "mark": {"tooltip": True}, "axisDiscrete": {"labelOverlap": "greedy"},
                      "axisQuantitative": {"labelExpr": COMPACT}}
    paint(spec, r["color_scale"] == "two hues")
    dress(spec)
    return spec


def written_spec(r):
    """The fragment, plus data, field names and sizes, as a spec that renders.

    Data fields get safe names (dim, value, series, facet1, facet2, or a
    cleaned header) with the column names as titles, so that a header such
    as "a.b" or "rate[%]" cannot be read as a path.
    """
    if not r["measures"]:
        raise SystemExit("the network found no measure column, so there is nothing to draw")
    names, di = r["titles"], r["di"]
    schema = {"$schema": "https://vega.github.io/schema/vega-lite/v5.json"}
    if r["form"] == "table":
        return {**schema, **table_spec(r)}
    if r["form"] == "map":
        return {**schema, **map_spec(r)}
    if r["form"] == "areas":
        return {**schema, **areas_spec(r)}
    if r["form"] == "range":
        return {**schema, **range_spec(r)}
    if r["form"] == "density":
        return {**schema, **density_spec(r)}
    if r["form"] == "heatmap":                   # days against the hours of the day: the grid of the lines
        return {**schema, **alternative_spec(r, "heatmap")}
    first = r["measures"][0]
    if r["mark"] == "rect":                      # a cross table: the heatmap of its bars, both axes in the order of the table
        spec = alternative_spec(r, "heatmap")
        enc = spec["encoding"]
        enc["y"]["sort"] = None
        if len(set(r["columns"][r["si"]])) > limits.MATRIX_LABELS:     # too many columns to write a value into each cell
            spec["width"], spec["height"] = {"step": 18}, {"step": 18}
            return {**schema, **spec}
        # Each cell says its value; the colours are kept light enough to read it.
        colour = enc.pop("color")
        if "range" not in colour.get("scale", {}):
            colour.setdefault("scale", {})["range"] = ["#f7fbff", "#6baed6"]
        del spec["mark"]
        spec["layer"] = [{"mark": "rect", "encoding": {"color": colour}},
                         {"transform": [{"calculate": CELL_TEXT, "as": "said"}], "mark": {"type": "text", "fontSize": 10},
                          "encoding": {"text": {"field": "said", "type": "nominal"}}}]
        spec["width"], spec["height"] = {"step": 48}, {"step": 26}
        return {**schema, **spec}
    if r["form"] == "pairs":
        return {**schema, **pairs_spec(r)}
    if r["mark"] == "point" and r["channel"] == "detail":
        return {**schema, **scatter_spec(r, *r["scatter_measures"][:3 if r["size"] == "measure" else 2], label=di)}
    if r["mark"] == "point" and r["size"] == "measure":
        return {**schema, **scatter_spec(r, di, *r["scatter_measures"][:2])}
    spec = fragment(r)

    if r["mark"] == "text":
        values = [{"value": v} for v in map(parse_number, r["columns"][first]) if v is not None]
        spec["encoding"]["text"].update(field="value", format=",.4~g")
        return {**schema, "data": {"values": values}, "title": names[first],
                "config": {"text": {"fontSize": 44}, "view": {"stroke": None}}, **spec}

    enc = spec["encoding"]
    panels = r["measure_facet"] != "none"            # every measure, or every group of them, in a panel of its own
    wide = r["color"] == "measures" and not panels
    label = {i: said(r) + (", ".join(names[j] for j in g) if r["color"] == "measures" else names[i])
             for g in r["groups"] for i in g}
    for i in r["measures"]:                         # a measure that no group took is a panel of its own name
        label.setdefault(i, said(r) + names[i])
    # Which column feeds which extra field of the data.
    extra = {}
    if r["color"] == "series":
        extra["series"] = ("color", r["si"])
    for token, index, field in ((r["facet1"], r["f1"], "facet1"), (r["facet2"], r["f2"], "facet2")):
        if token != "none":
            extra[field] = ("row" if "row" in token else "column", index)

    safe = {}
    for i in r["together"]:
        name = re.sub(r"[^\w ]", "_", r["names"][i])
        safe[i] = name if name not in safe.values() and name != "dim" else f"{name} ({i + 1})"
    values = []
    for row in r["grid"]:
        dv = row[di]
        if r["type"] == "temporal":
            dv = to_iso(dv, r["day_first"][di])
        elif r["roles"][di] == "measure" or parse_number(dv) is not None and r["type"] != "nominal":
            dv = parse_number(dv)
        if dv is None or dv == "":
            continue
        v = {"dim": dv}
        if wide:
            v.update({safe[i]: parse_number(row[i]) for i in r["together"]})
        v.update({field: row[index] for field, (_, index) in extra.items()})
        if not all(v[field] for field in extra):
            continue
        # A cell without a value stays in the data as null: a line breaks there.
        if panels:
            values += [{**v, "value": parse_number(row[i]), "key": names[i], "panel": label[i]} for i in r["measures"]]
        else:
            values.append(v if wide else {**v, "value": parse_number(row[first])})

    enc[r["channel"]].update(field="dim", title=names[di])
    if r["bin"] == "binned":                         # a histogram: the numbers in bins, as many as the rows allow
        enc[r["channel"]]["bin"] = {"maxbins": r["bin_max"]}
    if r["time_unit"] == "month":                    # a row for each event: counted by the month
        enc[r["channel"]]["timeUnit"] = "yearmonth"
    m = enc.setdefault("x" if r["channel"] == "y" else "y", {})
    shared = {r["units"][i] for i in r["together"]}        # measure columns in one unit: it goes on their axis
    name = names[first] if not wide else f"value ({shared.pop()})" if len(shared) == 1 and "" not in shared else "value"
    m.update(field="value", type="quantitative",
             title=said(r) + name)
    if r["zero"] == "free":                          # the values lie far from zero: the axis starts where they are
        m["scale"] = {"zero": False}
    if r["mark"] == "line":
        # a smooth function of a number is drawn as a curve through its points, a time series as it was measured
        shape = {**({"point": True} if r["points"] == "yes" else {}), **({"interpolate": "monotone"} if r["type"] == "quantitative" else {})}
        if shape:
            spec["mark"] = {"type": "line", **shape}
    if wide:
        spec["transform"][0]["fold"] = list(safe.values())
        enc["color"].update(title=None, sort=None, scale={"domain": list(safe.values())})
    elif r["color"] == "measures":
        del spec["transform"]
        enc["color"].update(title=None, sort=None, scale={"domain": [names[i] for i in r["measures"]]})
    for field, (channel, index) in extra.items():
        enc[channel].update(field=field, title=names[index])
        if channel == "color":
            enc[channel].update(sort=None, scale={"domain": colour_domain(r)})
        elif "sort" in enc[channel]:
            enc[channel]["sort"]["field"] = "value"
        if channel == "row" and r["mark"] == "bar":
            # One title for the nesting, not the dimension's name on every panel.
            enc[channel]["title"] = f"{names[index]} / {names[di]}"
            enc[r["channel"]]["title"] = None
    if r["mark"] == "bar":
        side_by_side(r, spec)
    # An axis title that every panel would repeat is shown once, as a title
    # of the whole chart: the measure of lines in rows at the top left, the
    # measure of bars in columns under the panels.
    measure_channel = "x" if r["channel"] == "y" else "y"
    once = {"fontSize": 11, "fontWeight": "bold", "offset": 6}
    if panels:
        # Each panel has its own measure axis, and says above it what it shows.
        enc[r["measure_facet"]] = {"field": "panel", "type": "nominal", "title": None,
                                   "sort": list(dict.fromkeys(label[i] for i in r["measures"])),
                                   "header": {"labelOrient": "top", "labelAnchor": "start", "labelAngle": 0,
                                              "labelFontWeight": "bold", "labelPadding": 3}}
        enc[measure_channel]["title"] = None
        spec.setdefault("resolve", {}).setdefault("scale", {})[measure_channel] = "independent"
    elif measure_channel == "y" and "row" in enc:
        spec["title"] = {"text": enc["y"].pop("title"), "anchor": "start", **once}
        enc["y"]["title"] = None
    elif measure_channel == "x" and "column" in enc:
        spec["title"] = {"text": enc["x"].pop("title"), "orient": "bottom", "anchor": "middle", **once}
        enc["x"]["title"] = None
    # Panel sizes: short panels, so that many fit on a screen.
    if "row" in enc or "column" in enc:
        spec["width"] = 180 if "column" in enc else 360
        spec["height"] = 90 if r["channel"] == "x" else {"step": 14}
    if r["mark"] == "line" and r["points"] != "yes" and not wide and lone_points(values, ["key", *extra]):
        spec["config"] = {"line": {"point": True}}       # a value between two gaps still shows
    return {**schema, "data": {"values": values}, **spec}


def scatter_spec(r, xi, yi, zi=None, label=None):
    """Points on two numeric columns, a third as size, a label column as detail.

    A parent level of the names groups the points as it groups bars: bars
    of one parent stand together, points of one parent share a colour."""
    names = r["titles"]
    cols = {"x": xi, "y": yi}
    if zi is not None:
        cols["size"] = zi
    extra = {}
    if label is not None:
        extra["label"] = ("detail", label)
    if r["color"] == "series":
        extra["series"] = ("color", r["si"])
    for token, index, field in ((r["facet1"], r["f1"], "facet1"), (r["facet2"], r["f2"], "facet2")):
        if token == "nested row" and "series" not in extra:
            extra["series"] = ("color", index)
        elif token != "none":
            extra[field] = ("row" if "row" in token else "column", index)
    values, kept = [], []
    for row in r["grid"]:
        v = {field: parse_number(row[i]) for field, i in cols.items()}
        v.update({field: row[i] for field, (_, i) in extra.items()})
        if all(x is not None and x != "" for x in v.values()):
            values.append(v)
            kept.append((v, row))
    agg = {"aggregate": r["aggregate"]} if r["aggregate"] != "none" else {}
    enc = {field: {"field": field, "type": "quantitative", "title": names[i], **agg} for field, i in cols.items()}
    for axis in ("x", "y"):
        enc[axis]["scale"] = {"zero": False}
    for field, (channel, i) in extra.items():
        enc[channel] = {"field": field, "type": "nominal", "title": names[i]}
        if channel == "color":
            enc[channel].update(type=COLOUR_TYPE[r["color_scale"]], sort=None,
                                scale={"domain": list(dict.fromkeys(row[i] for row in r["grid"] if row[i]))})
        if channel == "row" and "column" not in [c for c, _ in extra.values()]:     # see fragment(): no sorted rows beside columns
            enc[channel]["sort"] = {**ROW_SORT, "field": "y"}
    if label is not None:
        said = unshown(r, [*cols.values(), label, *(i for _, i in extra.values())]) if not agg else []
        at = {id(v): row for v, row in kept}
        for v in values:
            v.update({f"c{c}": at[id(v)][c] for c in said})
        enc["tooltip"] = [{"field": "label", "title": names[label]},
                          *({"field": f, "title": names[i], **agg} for f, i in cols.items()),
                          *({"field": f, "title": names[i]} for f, (channel, i) in extra.items() if channel != "detail"),
                          *({"field": f"c{c}", "title": names[c]} for c in said)]
    faceted = "row" in enc or "column" in enc
    return {"data": {"values": values}, "mark": {"type": "point", "filled": True, "opacity": 0.7},
            "encoding": enc, "width": 180 if faceted else 300, "height": 120 if faceted else 220}


def unshown(r, shown):
    """The columns of the table that a chart of points has no channel for: names, groups and
    texts beside those it draws. A point says them when it is asked; the measures it does not
    draw are left to the panels that do."""
    return [c for c in range(r["width"]) if c not in shown and c not in r["measures"]]


def pair_columns(r):
    """The columns set against each other: every measure, and before them the axis of a scatter over a number."""
    return ([r["di"]] if r["mark"] == "point" and r["type"] == "quantitative" else []) + list(r["measures"])


def pair_panels(r):
    """What the panels of pairs share: the rows, with a field for each column, and a function that
    writes one panel. The names label the points, and a parent level or the colour column colours them."""
    names, cols = r["titles"], pair_columns(r)
    label = r["di"] if r["di"] not in cols else None
    parent = parent_of(r)
    said = unshown(r, [*cols, label, parent])
    values = []
    for row in r["grid"]:
        v = {f"m{k}": parse_number(row[c]) for k, c in enumerate(cols)}
        if label is not None:
            v["label"] = row[label]
        if parent is not None:
            v["series"] = row[parent]
        v.update({f"c{c}": row[c] for c in said})
        values.append(v)
    agg = {"aggregate": r["aggregate"]} if r["aggregate"] != "none" else {}

    def shared(x, y):
        """The rows that have a number in both columns: the points of their panel."""
        return [v for v in values if v[f"m{x}"] is not None and v[f"m{y}"] is not None]

    def panel(x, y, side, x_named=True, y_named=True):
        enc, rows = {}, shared(x, y)
        for axis, k, named in (("x", x, x_named), ("y", y, y_named)):
            enc[axis] = {"field": f"m{k}", "type": "quantitative", "title": names[cols[k]], "scale": {"zero": False}, **agg}
            seen = {v[f"m{k}"] for v in rows}
            if len(seen) == 1:                      # one value has no range: the axis gets one around it
                only = seen.pop()
                half = abs(only) / 2 or 1
                enc[axis]["scale"]["domain"] = [only - half, only + half]
            # the same axis is named once, at the edge of the grid, in the room of its own panel
            enc[axis]["axis"] = {"titleLimit": side + 8, "tickCount": 3 if side < 120 else 5, "labelOverlap": True} if named else \
                {"title": None, "labels": False, "ticks": False, "tickCount": 3 if side < 120 else 5}
        if label is not None:
            enc["detail"] = {"field": "label", "type": "nominal", "title": names[label]}
        if parent is not None:
            enc["color"] = colour_of(r, parent)
        enc["tooltip"] = [*([{"field": "label", "title": names[label]}] if label is not None else []),
                          *({"field": f"m{k}", "title": names[cols[k]], **agg} for k in (x, y)),
                          *([{"field": "series", "title": names[parent]}] if parent is not None else []),
                          *({"field": f"c{c}", "title": names[c]} for c in said)]
        points = {"mark": {"type": "point", "filled": True, "opacity": 0.7, "size": 40 if side >= 120 else 16}, "encoding": enc}
        if rows:
            return {**points, "width": side, "height": side}
        # no row has both numbers: the panel says so in a few words, and keeps its axes and their names
        empty = {"mark": {"type": "text", "text": "no shared rows", "color": "#888", "fontSize": 10},
                 "encoding": {"x": {"value": side / 2}, "y": {"value": side / 2}}}
        return {"layer": [points, empty], "width": side, "height": side}
    panel.shared = shared
    return values, len(cols), panel


def pairs_spec(r):
    """Every pair of the measures, a panel each, with no limit to their number: each column of
    panels shares its measure along x, each row its measure along y, and each pair is drawn once.
    The panels shrink as the measures grow in number, down to 70 points a side."""
    values, n, panel = pair_panels(r)
    side = max(70, min(200, math.floor(600 / (n - 1))))
    # the panels stand in a grid by their own size, whatever room the names and numbers of an axis take
    rows = [{"hconcat": [panel(x, y, side, x_named=y == n - 1, y_named=x == 0) for x in range(y)], "spacing": 8, "bounds": "flush"}
            for y in range(1, n)]
    return {"data": {"values": values}, "vconcat": rows, "spacing": 8}


def against_spec(r, base):
    """One measure along x in every panel, each of the other measures along y in a panel of its own."""
    values, n, panel = pair_panels(r)
    others = [y for y in range(n) if y != base]
    # a measure that never stands in a row beside the base has no panel, unless none has
    others = [y for y in others if panel.shared(base, y)] or others
    # a level of the hierarchy that the colour does not show stays in the chart: a row of panels for each of its values
    parent = parent_of(r)
    group = r["f1"] if r["facet1"] != "none" and r["f1"] is not None and r["f1"] != parent else None
    if group is not None:
        return against_in_groups(r, base, others, group, parent)
    return {"data": {"values": values}, "columns": 3, "concat": [panel(base, y, 180) for y in others]}


def against_in_groups(r, base, others, group, parent):
    """Against one measure where the names have a level of the hierarchy that is not the colour: a row
    of panels for each value of that level, a column for each other measure on a scale of its own,
    the base measure along x in all. Each panel holds the rows with a number in both of its measures."""
    names, cols = r["titles"], pair_columns(r)
    label = r["di"] if r["di"] is not None and r["di"] not in cols else None
    said = unshown(r, [*cols, label, parent, group])
    values = []
    for row in r["grid"]:
        x = parse_number(row[cols[base]])
        if x is None:
            continue
        for k in others:
            y = parse_number(row[cols[k]])
            if y is None:
                continue
            v = {"x": x, "y": y, "key": names[cols[k]], "group": row[group]}
            if label is not None:
                v["label"] = row[label]
            if parent is not None:
                v["series"] = row[parent]
            v.update({f"c{c}": row[c] for c in said})
            values.append(v)
    agg = {"aggregate": r["aggregate"]} if r["aggregate"] != "none" else {}
    enc = {
        "x": {"field": "x", "type": "quantitative", "title": names[cols[base]], "scale": {"zero": False}, "axis": {"tickCount": 3}, **agg},
        "y": {"field": "y", "type": "quantitative", "title": None, "scale": {"zero": False}, "axis": {"tickCount": 3}, **agg},
        "column": {"field": "key", "type": "nominal", "title": None, "sort": [names[cols[k]] for k in others],
                   "header": {"labelFontWeight": "bold"}},
        "row": {"field": "group", "type": "nominal", "title": names[group], "sort": None},
    }
    if label is not None:
        enc["detail"] = {"field": "label", "type": "nominal", "title": names[label]}
    if parent is not None:
        enc["color"] = colour_of(r, parent)
    enc["tooltip"] = [*([{"field": "label", "title": names[label]}] if label is not None else []),
                      {"field": "group", "title": names[group]},
                      {"field": "x", "title": names[cols[base]], **agg},
                      {"field": "key", "title": "measure"},
                      {"field": "y", "title": "value", **agg},
                      *([{"field": "series", "title": names[parent]}] if parent is not None else []),
                      *({"field": f"c{c}", "title": names[c]} for c in said)]
    return {"data": {"values": values}, "mark": {"type": "point", "filled": True, "opacity": 0.7, "size": 30},
            "encoding": enc, "width": 160, "height": 120, "resolve": {"scale": {"y": "independent"}}}


def parent_of(r):
    """The column that groups the marks by colour where a form has no panels:
    the colour column, or else the first facet. (field name, column) or None."""
    if r["color"] == "series":
        return r["si"]
    return r["f1"] if r["facet1"] != "none" else None


def colour_of(r, i):
    """The colour encoding of a grouping column, with its values in the order of the table."""
    return {"field": "series", "type": COLOUR_TYPE[r["color_scale"]], "title": r["titles"][i], "sort": None,
            "scale": {"domain": list(dict.fromkeys(row[i] for row in r["grid"] if row[i]))}}


BLUES, ORANGES = ("#08306b", "#6baed6"), ("#fdae6b", "#7f2704")
RAMP = ["#deebf7", "#08306b"]


def blend(a, b, t):
    """The colour a share t of the way from a to b."""
    a, b = (tuple(int(c[i:i + 2], 16) for i in (1, 3, 5)) for c in (a, b))
    return "#" + "".join(f"{math.floor(x + (y - x) * t + 0.5):02x}" for x, y in zip(a, b))


def two_hues(n):
    """n colours for values in an order, more than can be told apart as
    hues: the first half as steps of blue from dark to light, the second as
    steps of orange from light to dark. Each half is a gradient, and the
    two halves cannot be mistaken for each other."""
    first = (n + 1) // 2
    steps = lambda ends, k: [blend(*ends, i / max(k - 1, 1)) for i in range(k)]
    return steps(BLUES, first) + steps(ORANGES, n - first)


def paint(spec, two=False):
    """The colours of every chart, in one place. Where the chart network
    chose two hues for an ordered colour (`two`), each half of the values
    gets a gradient of its own; an amount as a colour gets one hue from
    light to dark, unless the chart chose a scale with two ends of its own.
    Code: a palette, not a decision."""
    if isinstance(spec, list):
        for part in spec:
            paint(part, two)
    elif isinstance(spec, dict):
        colour = spec.get("encoding", {}).get("color") if isinstance(spec.get("encoding"), dict) else None
        if isinstance(colour, dict):
            scale = colour.get("scale") or {}
            if two and colour.get("type") == "ordinal" and scale.get("domain"):
                colour["scale"] = {**scale, "range": two_hues(len(scale["domain"]))}
            elif colour.get("type") == "quantitative" and "range" not in scale and "scheme" not in scale:
                colour["scale"] = {**scale, "range": RAMP}
        for key in ("layer", "vconcat", "hconcat", "concat", "spec"):
            if key in spec:
                paint(spec[key], two)


# The number in a cell of a matrix: three digits, and thousands written short (9.21k, not 9.21e+3).
CELL_TEXT = "datum.value === null ? '' : abs(datum.value) >= 1000 ? format(datum.value, '.3~s') : format(datum.value, '.3~g')"
# Large numbers on an axis are written short: 1.2M, not 1,200,000.
COMPACT = "abs(datum.value) >= 10000 ? format(datum.value, '~s') : datum.label"
DRAWN_AS_ONE = ("arc", "rect", "geoshape", "text", "area", "boxplot")    # marks that a legend does not dim


def dress(spec):
    """What Vega-Lite can do for any chart with a colour for names, added in
    one place. A click on an entry of the legend dims the other series, so
    that one line among many can be followed. Points of up to six colours
    also differ by shape, for a reader who cannot tell the hues apart. A
    long legend is set in two columns, with every entry. And the names of
    panels down the page are written level, not turned on their side.
    Code: presentation, with no decision about the data in it."""
    enc, mark = spec.get("encoding"), spec.get("mark")
    kind = mark.get("type") if isinstance(mark, dict) else mark
    if not isinstance(enc, dict) or kind is None:
        return
    row = enc.get("row")
    if isinstance(row, dict) and "header" not in row:
        row["header"] = {"labelAngle": 0, "labelAlign": "left"}
    colour = enc.get("color")
    if not isinstance(colour, dict) or colour.get("type") not in ("nominal", "ordinal") or "field" not in colour \
            or colour.get("legend", {}) is None:
        return
    domain = colour.get("scale", {}).get("domain") or []
    if len(domain) > limits.LONG_LEGEND:
        colour["legend"] = {**colour.get("legend", {}), "columns": 2, "symbolLimit": 0}
    if kind in ("point", "circle") and 2 <= len(domain) <= limits.MAX_SHAPES and colour["type"] == "nominal" and "shape" not in enc:
        enc["shape"] = {k: v for k, v in colour.items() if k in ("field", "type", "title", "sort", "scale", "legend")}
        enc["shape"]["scale"] = {"domain": domain}
    # (Vega-Lite cannot bind a selection where panels have scales of their own.)
    if kind not in DRAWN_AS_ONE and "opacity" not in enc and "params" not in spec and "resolve" not in spec:
        spec["params"] = [{"name": "picked", "select": {"type": "point", "fields": [colour["field"]]}, "bind": "legend"}]
        shown = mark.get("opacity", 1) if isinstance(mark, dict) else 1
        enc["opacity"] = {"condition": {"param": "picked", "value": shown}, "value": 0.12}


def undress(spec):
    """Takes off what dress() added, where a spec is made into another chart."""
    spec.pop("params", None)
    enc = spec.get("encoding", {})
    if "condition" in enc.get("opacity", {}):
        del enc["opacity"]
    enc.pop("shape", None)
    return spec


def range_spec(r):
    """A bar for each name from the first measure to the second, in the order of the starts."""
    names, di, (a, b) = r["titles"], r["di"], r["measures"][:2]
    group = parent_of(r)
    values = []
    for row in r["grid"]:
        v = {"dim": row[di], "start": parse_number(row[a]), "end": parse_number(row[b])}
        if group is not None:
            v["series"] = row[group]
        if all(x is not None and x != "" for x in v.values()):
            values.append(v)
    enc = {"y": {"field": "dim", "type": "nominal", "title": names[di], "sort": {"field": "start", "order": "ascending"}},
           "x": {"field": "start", "type": "quantitative", "title": f"{names[a]} to {names[b]}", "scale": {"zero": False}},
           "x2": {"field": "end"},
           "tooltip": [{"field": "dim", "title": names[di]}, {"field": "start", "title": names[a]}, {"field": "end", "title": names[b]}]}
    if group is not None:
        enc["color"] = colour_of(r, group)
    return {"data": {"values": values}, "mark": {"type": "bar", "cornerRadius": 2}, "encoding": enc,
            "width": 300, "height": {"step": 14}}




def density_spec(r):
    """The plane of two numbers in bins, each coloured by the number of rows in it."""
    names = r["titles"]
    xi, yi = r["scatter_measures"][:2] if r["channel"] == "detail" else (r["di"], r["measures"][0])
    values = [{"x": parse_number(row[xi]), "y": parse_number(row[yi])} for row in r["grid"]]
    values = [v for v in values if v["x"] is not None and v["y"] is not None]
    enc = {axis: {"field": axis, "type": "quantitative", "bin": {"maxbins": limits.DENSITY_BINS}, "title": names[i]}
           for axis, i in (("x", xi), ("y", yi))}
    enc["color"] = {"aggregate": "count", "type": "quantitative", "title": COUNTED}
    return {"data": {"values": values}, "mark": "rect", "encoding": enc, "width": 300, "height": 220,
            "config": {"view": {"stroke": None}}}


OUTLINES = None
AREA_RAMP = ["#c6dbef", "#08306b"]      # one hue, and its lightest step is still darker than the land without a value
MAP_WIDTH, MAP_MIN_HEIGHT, MAP_MAX_HEIGHT, MAX_LATITUDE = 420, 180, 340, 80.0
LAND = {"type": "geoshape", "fill": "#f6f6f6", "stroke": "#cfcfcf", "strokeWidth": 0.5, "tooltip": None}


def outlines(which):
    """The outlines of the countries ("world") or of the US states ("us"),
    with the box around each and the id that each name stands for."""
    global OUTLINES
    if OUTLINES is None:
        OUTLINES = json.loads((pathlib.Path(__file__).parent / "outlines.json").read_text())
    return OUTLINES[which]


def mercator(lat):
    return math.log(math.tan(math.pi / 4 + math.radians(max(min(lat, MAX_LATITUDE), -MAX_LATITUDE)) / 2))


def cut_to(west, east, south, north):
    """A Mercator projection cut to a box in degrees, with a tenth of its
    extent as a margin on each side. Returns the projection and the height."""
    south, north = mercator(south), mercator(north)
    d_lon = max(math.radians(east - west), math.radians(1.0)) * 1.2
    d_lat = max(north - south, math.radians(1.0)) * 1.2
    height = min(max(MAP_WIDTH * d_lat / d_lon, MAP_MIN_HEIGHT), MAP_MAX_HEIGHT)
    scale = min(MAP_WIDTH / d_lon, height / d_lat)
    middle = math.degrees(2 * math.atan(math.exp((south + north) / 2)) - math.pi / 2)
    return {"type": "mercator", "scale": round(scale, 1), "center": [round((west + east) / 2, 3), round(middle, 3)],
            "translate": [MAP_WIDTH / 2, round(height) / 2], "clipExtent": [[0, 0], [MAP_WIDTH, round(height)]]}, round(height)


def map_spec(r):
    """A point for each row at its longitude and latitude, over the outlines
    of the countries. The map is cut to the points, with a tenth of their
    extent as a margin. A measure that is no coordinate is the size, and a
    grouping column the colour."""
    world = outlines("world")
    names, (lat, lon) = r["titles"], r["place"]
    group = parent_of(r)
    if group is not None and len(set(row[group] for row in r["grid"])) > chart_net.MAX_COLOURS:
        group = None
    size = next((m for m in r["measures"] if m not in (lat, lon) and r["names"][m] != COUNTED), None)
    label = r["di"] if r["di"] is not None and r["di"] not in (lat, lon) and r["roles"][r["di"]] in ("dimension", "geo") else None
    cols = {"lat": lat, "lon": lon, **({"size": size} if size is not None else {})}
    extra = {**({"series": group} if group is not None else {}), **({"label": label} if label is not None else {})}
    values = []
    for row in r["grid"]:
        v = {field: parse_number(row[i]) for field, i in cols.items()}
        v.update({field: row[i] for field, i in extra.items()})
        if all(x is not None and x != "" for x in v.values()):
            values.append(v)
    lats, lons = [v["lat"] for v in values] or [0.0], [v["lon"] for v in values] or [0.0]
    projection, height = cut_to(min(lons), max(lons), min(lats), max(lats))
    enc = {"longitude": {"field": "lon", "type": "quantitative"}, "latitude": {"field": "lat", "type": "quantitative"}}
    tooltip = [{"field": "lat", "title": names[lat]}, {"field": "lon", "title": names[lon]}]
    if size is not None:
        enc["size"] = {"field": "size", "type": "quantitative", "title": names[size], "scale": {"range": [8, 400]}}
        tooltip.insert(0, {"field": "size", "title": names[size]})
    if group is not None:
        enc["color"] = colour_of(r, group)
        tooltip.insert(0, {"field": "series", "title": names[group]})
    if label is not None:
        tooltip.insert(0, {"field": "label", "title": names[label]})
    enc["tooltip"] = tooltip
    small = len(values) > 300 and size is None
    return {"width": MAP_WIDTH, "height": height, "projection": projection,
            "layer": [{"data": {"values": world["outlines"], "format": {"type": "topojson", "feature": world["feature"]}}, "mark": LAND},
                      {"data": {"values": values},
                       "mark": {"type": "circle", "opacity": 0.6, **({"size": 12} if small else {})}, "encoding": enc}],
            "config": {"view": {"stroke": None}}}


def fold(text):
    """A name as the outlines know it: its letters, in lower case."""
    return "".join(ch for ch in text.lower() if ch.isalpha())


def areas_spec(r):
    """The places by name as areas on a map, each coloured by its value.
    The names are looked up among the countries and among the US states, and
    the map is the one that knows more of them: the world cut to the
    countries of the table, or the United States. A place that the outlines
    do not hold (a small island state) is not drawn, and the map says how
    many are. With several measures there is a map for each, one under the
    other, each with a colour scale of its own."""
    names, di, shown = r["titles"], r["di"], r["measures"]
    rows = [(row[di], [parse_number(row[m]) for m in shown]) for row in r["grid"]]
    rows = [(name, v) for name, v in rows if name != "" and any(x is not None for x in v)]
    found = {which: sum(fold(name) in outlines(which)["names"] for name, _ in rows) for which in ("world", "us")}
    which = "us" if found["us"] > found["world"] else "world"
    atlas = outlines(which)
    # with several measures the legend of each map is titled by its field, so the fields carry the column names
    fields = ["value"] if len(shown) == 1 else [re.sub(r"[^\w ]", "_", r["names"][m]) + f" ({k + 1})" for k, m in enumerate(shown)]
    values = [{"id": atlas["names"][fold(name)], "dim": name, **dict(zip(fields, v))}
              for name, v in rows if fold(name) in atlas["names"]]
    if which == "us":
        projection, height = {"type": "albersUsa"}, 260
    else:
        box = [atlas["boxes"][str(v["id"])] for v in values] or [[-180, -60, 180, 80]]
        west, east = min(b[0] for b in box), max(b[2] for b in box)
        projection, height = cut_to(west, east, max(min(b[1] for b in box), -60.0), min(max(b[3] for b in box), MAX_LATITUDE))
    several = len(shown) > 1
    colour = {"field": {"repeat": "row"} if several else "value", "type": "quantitative",
              **({} if several else {"title": names[shown[0]]})}
    if several:
        colour["scale"] = {"range": AREA_RAMP}
    elif r["measure_scale"] == "symlog":                     # a wide range with zero in it: equal steps for equal factors, down to zero
        colour["scale"] = {"type": "symlog", **({"scheme": "redblue", "domainMid": 0} if any((v["value"] or 0) < 0 for v in values) else {"range": AREA_RAMP})}
    elif r["measure_scale"] == "diverging":                  # two hues that meet at zero
        colour["scale"] = {"scheme": "redblue", "domainMid": 0}
    elif r["measure_scale"] == "log" and all(v["value"] is not None and v["value"] > 0 for v in values):
        colour["scale"] = {"type": "log", "range": AREA_RAMP}
    else:
        colour["scale"] = {"range": AREA_RAMP}
    tooltip = [{"field": "dim", "title": names[di]}, *({"field": f, "title": names[m]} for f, m in zip(fields, shown))]
    unit = {"width": MAP_WIDTH, "height": height, "projection": projection,
            "data": {"values": atlas["outlines"], "format": {"type": "topojson", "feature": atlas["feature"]}},
            "layer": [{"mark": LAND},
                      {"transform": [{"lookup": "id", "from": {"data": {"values": values}, "key": "id", "fields": ["dim", *fields]}},
                                     {"filter": "isValid(datum.dim)"}],
                       "mark": {"type": "geoshape", "stroke": "white", "strokeWidth": 0.5},
                       "encoding": {"color": colour, "tooltip": tooltip}}]}
    if several:                                              # the same map once for each measure
        spec = {"repeat": {"row": fields}, "spec": unit, "resolve": {"scale": {"color": "independent"}},
                "config": {"view": {"stroke": None}}}
        note = ""
    else:
        spec, note = {**unit, "config": {"view": {"stroke": None}}}, ""
    if len(values) < len(rows):
        note = f"{len(values)} of {len(rows)} places are on this map" + (". " + note if note else "")
    if note:
        spec["title"] = {"text": note, "orient": "bottom", "fontSize": 10, "fontWeight": "normal", "color": "gray"}
    return spec


TREEMAP_WIDTH, TREEMAP_HEIGHT = 420, 260


def squarify(items, x, y, w, h):
    """The squarified treemap of Bruls, Huizing and van Wijk: items, as
    (key, size) from large to small, are laid in rows along the shorter
    side, and a row is closed when one more item would make its tiles less
    square. Returns {key: (x, y, w, h)}. Code: a layout, as a line break is."""
    out, items = {}, [(k, v) for k, v in items if v > 0]
    total = sum(v for _, v in items)

    def worst(row, side, scale):
        """The least square tile of a row: its longer side over its shorter."""
        area = sum(row) * scale
        return max(max(side * side * v * scale / (area * area), area * area / (side * side * v * scale)) for v in row)

    while items:
        scale = w * h / total                    # pixels of area per unit, for what is left
        side = min(w, h)
        n = 1
        while n < len(items) and worst([v for _, v in items[:n + 1]], side, scale) <= worst([v for _, v in items[:n]], side, scale):
            n += 1
        row = items[:n]
        thick = sum(v for _, v in row) * scale / side
        at = 0.0
        for k, v in row:
            length = v * scale / thick
            out[k] = (x, y + at, thick, length) if w >= h else (x + at, y, length, thick)
            at += length
        if w >= h:
            x, w = x + thick, w - thick
        else:
            y, h = y + thick, h - thick
        total -= sum(v for _, v in row)
        items = items[n:]
    return out


def treemap_spec(r):
    """The values as areas. With a parent level, the parents are laid out
    first and their children inside them, and a parent is a colour."""
    names, di, m = r["titles"], r["di"], r["measures"][0]
    group = parent_of(r)
    leaves = []
    for row in r["grid"]:
        v = parse_number(row[m])
        if v is not None and v > 0 and row[di] != "" and (group is None or row[group] != ""):
            leaves.append((row[di], row[group] if group is not None else "", v))
    parents = {}
    for _, p, v in leaves:
        parents[p] = parents.get(p, 0.0) + v
    order = sorted(parents.items(), key=lambda kv: -kv[1])
    boxes = squarify(order, 0.0, 0.0, float(TREEMAP_WIDTH), float(TREEMAP_HEIGHT))
    values = []
    for p, _ in order:
        inside = sorted(((i, v) for i, (_, q, v) in enumerate(leaves) if q == p), key=lambda kv: -kv[1])
        for i, (x, y, w, h) in squarify(inside, *boxes[p]).items():
            name, _, v = leaves[i]
            fits = h >= 14 and len(name) * 6.5 + 6 <= w
            values.append({"dim": name, "series": p, "value": v, "x": round(x, 2), "x2": round(x + w, 2),
                           "y": round(y, 2), "y2": round(y + h, 2), "label": name if fits else ""})
    plane = lambda field, size: {"field": field, "type": "quantitative", "axis": None, "scale": {"domain": [0, size], "nice": False}}
    colour = colour_of(r, group) if group is not None else \
        {"field": "dim", "type": "nominal", "legend": None, "sort": None}
    tooltip = [{"field": "dim", "title": names[di]}, {"field": "value", "title": names[m]}]
    if group is not None:
        tooltip.insert(0, {"field": "series", "title": names[group]})
    return {"data": {"values": values}, "width": TREEMAP_WIDTH, "height": TREEMAP_HEIGHT,
            "encoding": {"x": plane("x", TREEMAP_WIDTH), "x2": {"field": "x2"},
                         "y": {**plane("y", TREEMAP_HEIGHT), "scale": {"domain": [0, TREEMAP_HEIGHT], "nice": False, "reverse": True}},
                         "y2": {"field": "y2"}},
            "layer": [{"mark": {"type": "rect", "stroke": "white", "strokeWidth": 1},
                       "encoding": {"color": colour, "tooltip": tooltip}},
                      {"mark": {"type": "text", "align": "left", "baseline": "top", "dx": 3, "dy": 3, "fontSize": 10, "tooltip": None},
                       "encoding": {"text": {"field": "label"}}}],
            "title": {"text": names[m], "fontSize": 11, "anchor": "start"},
            "config": {"view": {"stroke": None}}}


def rows_spec(r, name):
    """Every row of a table whose bars are means: as a point beside its group
    ("strip"), or the rows of each group as a box ("boxplot"). The groups,
    the colour and the panels are those of the bars. Several measures get a
    panel each, on a scale of its own, across the panels of the bars."""
    names, di, ms = r["titles"], r["di"], r["measures"]
    group = r["si"] if r["color"] == "series" else None
    facet = r["f1"] if r["facet1"] != "none" else None
    several = len(ms) > 1
    values = []
    for row in r["grid"]:
        for m in ms:
            v = {"dim": row[di], "value": parse_number(row[m])}
            if several:
                v["key"] = names[m]
            if group is not None:
                v["series"] = row[group]
            if facet is not None:
                v["facet1"] = row[facet]
            if all(x is not None and x != "" for x in v.values()):
                values.append(v)
    by_mean = {"field": "value", "op": "mean", "order": "descending"} if r["sort"] == "-measure" and not several else None
    enc = {"y": {"field": "dim", "type": "nominal", "title": names[di], "sort": by_mean},
           "x": {"field": "value", "type": "quantitative", "title": None if several else names[ms[0]], "scale": {"zero": False}}}
    if group is not None:
        enc["color"] = colour_of(r, group)
        enc["yOffset"] = {"field": "series", "sort": None}
    if facet is not None:
        enc["column" if r["facet1"] == "column" else "row"] = {"field": "facet1", "type": "nominal", "title": names[facet], "sort": None}
    if several:
        enc["row" if r["facet1"] == "column" else "column"] = {"field": "key", "type": "nominal", "title": None, "sort": None}
    narrow = r["facet1"] == "column" or len(ms) > 2
    spec = {"data": {"values": values}, "encoding": enc, "width": 140 if narrow else 300 if not several else 220,
            "height": {"step": 12 * max(len(enc["color"]["scale"]["domain"]), 2) if group is not None else 20}}
    if name == "errorbars":                      # the mean of each group, and one standard deviation of its rows to either side
        facets = {k: enc.pop(k) for k in ("row", "column") if k in enc}
        inner = {"layer": [{"mark": {"type": "errorbar", "extent": "stdev", "ticks": True}},
                           {"mark": {"type": "point", "filled": True, "size": 40},
                            "encoding": {"x": {"field": "value", "aggregate": "mean", "type": "quantitative"}}}],
                 "encoding": enc, "width": spec["width"], "height": spec["height"]}
        spec = {"data": spec["data"], "title": {"text": "mean and standard deviation", "anchor": "start", "fontSize": 11},
                **({"facet": facets, "spec": inner} if facets else inner)}
    elif name == "boxplot":
        spec["mark"] = {"type": "boxplot", "extent": 1.5}
        if by_mean:                              # the boxes in the order of the bars and of the points: by their mean
            spec["transform"] = [{"joinaggregate": [{"op": "mean", "field": "value", "as": "mean"}], "groupby": ["dim"]}]
            enc["y"]["sort"] = {"field": "mean", "op": "max", "order": "descending"}
    else:
        spec["mark"] = {"type": "point", "filled": True, "size": 18, "opacity": 0.45}
        enc["tooltip"] = [{"field": "dim", "title": names[di]}, *([{"field": "key", "title": "measure"}] if several else []),
                          {"field": "value", "title": "value" if several else names[ms[0]]}]
    resolve = {}
    if r["facet1"] == "nested row":
        resolve["y"] = "independent"
    if several:
        resolve["x"] = "independent"
    if resolve:
        spec["resolve"] = {"scale": resolve}
    return spec


def parallel_spec(r):
    """A line for each name across all its measures. Each measure has a
    scale of its own, from its lowest value to its highest, so that a
    price and a weight can stand side by side. A parent level is the colour."""
    names, di, ms = r["titles"], r["di"], r["measures"]
    group = parent_of(r)
    if group is not None and len(set(row[group] for row in r["grid"])) > chart_net.MAX_COLOURS:
        group = None
    values = []
    for row in r["grid"]:
        for m in ms:
            v = {"dim": row[di], "key": names[m], "value": parse_number(row[m])}
            if group is not None:
                v["series"] = row[group]
            if all(x is not None and x != "" for x in v.values()):
                values.append(v)
    enc = {"x": {"field": "key", "type": "nominal", "sort": None, "title": None, "axis": {"labelAngle": -30, "labelOverlap": False}},
           "y": {"field": "at", "type": "quantitative", "title": "from the lowest to the highest value of each", "axis": {"labels": False, "ticks": False}},
           "detail": {"field": "dim"},
           "tooltip": [{"field": "dim", "title": names[di]}, {"field": "key", "title": "measure"}, {"field": "value", "title": "value"}]}
    if group is not None:
        enc["color"] = colour_of(r, group)
    return {"data": {"values": values},
            "transform": [{"joinaggregate": [{"op": "min", "field": "value", "as": "lo"}, {"op": "max", "field": "value", "as": "hi"}],
                           "groupby": ["key"]},
                          {"calculate": "datum.hi > datum.lo ? (datum.value - datum.lo) / (datum.hi - datum.lo) : 0.5", "as": "at"}],
            "mark": {"type": "line", "opacity": 0.5, "point": len(r["grid"]) <= 40},
            "encoding": enc, "width": {"step": 64}, "height": 220}




def table_spec(r):
    """The table itself, as text marks: the first rows of what the networks read."""
    names, shown = r["titles"][:r["width"]], r["grid"][:limits.TABLE_ROWS]       # without a column that was added to count
    values = [{"row": i, "column": c, "text": cell} for i, row in enumerate(shown) for c, cell in enumerate(row[:r["width"]])]
    values += [{"row": -1, "column": c, "text": name} for c, name in enumerate(names)]
    spec = {"data": {"values": values}, "width": {"step": 84}, "height": {"step": 16},
            "encoding": {"x": {"field": "column", "type": "ordinal", "axis": None},
                         "y": {"field": "row", "type": "ordinal", "axis": None},
                         "text": {"field": "text"}},
            "layer": [{"transform": [{"filter": "datum.row >= 0"}], "mark": {"type": "text", "limit": 80}},
                      {"transform": [{"filter": "datum.row < 0"}],
                       "mark": {"type": "text", "limit": 80, "fontWeight": "bold"}}],
            "view": {"stroke": None}}
    if len(r["grid"]) > limits.TABLE_ROWS:
        spec["title"] = {"text": f"first {limits.TABLE_ROWS} of {len(r['grid'])} rows", "orient": "bottom",
                         "fontSize": 10, "fontWeight": "normal", "color": "gray"}
    return spec


def placed(r, name):
    """The recommendation for another placement of the columns."""
    return recommend(r["source"], r["input"], placement=name)


def placement_label(r, name):
    """What a placement changes, in words: "product on the axis". The
    column is the candidate that the type network named for it."""
    title = r["titles"][r["candidates"][name]]
    if name == "spread":                         # the other of the two readings of one measure in groups
        return f"the mean of {title}" if r["spread"] else f"the spread of {title}"
    return f"{title} on the axis" if name.startswith("axis") else f"{title} as the colour"


CURVE_FORMAT = ",.3~r"     # a place along a smooth curve, to three digits


def curves_spec(r):
    """The curve of the distribution of one measure in each group: a row for
    each group on one axis, the colour of the bars as overlaid curves."""
    names, di, m = r["titles"], r["di"], r["measures"][0]
    group = r["si"] if r["color"] == "series" else None
    values = []
    for row in r["grid"]:
        v = {"dim": row[di], "value": parse_number(row[m])}
        if group is not None:
            v["series"] = row[group]
        if all(x is not None and x != "" for x in v.values()):
            values.append(v)
    enc = {"x": {"field": "value", "type": "quantitative", "title": names[m]},
           "y": {"field": "density", "type": "quantitative", "title": None, "axis": None, "stack": None},
           "row": {"field": "dim", "type": "nominal", "title": names[di], "sort": None}}
    if group is not None:
        enc["color"] = colour_of(r, group)
    # a point of the curve says whose it is and where along the axis; the height of a density has no reading
    enc["tooltip"] = [{"field": "dim", "title": names[di]},
                      *([{"field": "series", "title": names[group]}] if group is not None else []),
                      {"field": "value", "type": "quantitative", "title": names[m], "format": CURVE_FORMAT}]
    return {"data": {"values": values},
            "transform": [{"density": "value", "groupby": ["dim", *(["series"] if group is not None else [])], "steps": 100}],
            "mark": {"type": "area", "line": True, "opacity": 0.6}, "encoding": enc, "width": 300, "height": 50}


def path_spec(r):
    """Two measures against each other, joined in the order of the axis: the
    path they take. The first and the last point say where it starts and ends."""
    names, di, (a, b) = r["titles"], r["di"], r["measures"][:2]
    values = []
    for row in r["grid"]:
        dv = to_iso(row[di], r["day_first"][di]) if r["type"] == "temporal" else parse_number(row[di])
        v = {"dim": dv, "label": row[di], "a": parse_number(row[a]), "b": parse_number(row[b])}
        if all(x is not None and x != "" for x in v.values()):
            values.append(v)
    ends = [{**v, "end": v["label"]} for v in (values[:1] + values[-1:] if len(values) > 1 else values)]
    kind = "temporal" if r["type"] == "temporal" else "quantitative"
    enc = {"x": {"field": "a", "type": "quantitative", "title": names[a], "scale": {"zero": False}},
           "y": {"field": "b", "type": "quantitative", "title": names[b], "scale": {"zero": False}}}
    return {"data": {"values": values}, "encoding": enc, "width": 300, "height": 220,
            "layer": [{"mark": {"type": "line", "point": True, "opacity": 0.8},
                       "encoding": {"order": {"field": "dim", "type": kind},
                                    "tooltip": [{"field": "label", "title": names[di]}, {"field": "a", "title": names[a]},
                                                {"field": "b", "title": names[b]}]}},
                      {"data": {"values": ends}, "mark": {"type": "text", "dy": -9, "fontSize": 10},
                       "encoding": {"text": {"field": "end"}}}]}


def dumbbell_spec(r):
    """A range as its two ends: a point for the start, a point for the end, and a rule between them."""
    names, (a, b) = r["titles"], r["measures"][:2]
    spec = range_spec(r)
    enc = spec["encoding"]
    enc.pop("x2"), enc.pop("color", None)
    end = lambda field, name: {"mark": {"type": "point", "filled": True, "size": 50},
                               "encoding": {"x": {"field": field, "type": "quantitative"},
                                            "color": {"datum": name, "type": "nominal", "title": None,
                                                      "scale": {"domain": [names[a], names[b]]}}}}
    return {"data": spec["data"], "encoding": enc, "width": spec["width"], "height": spec["height"],
            "layer": [{"mark": {"type": "rule", "color": "#9aa5b1"}, "encoding": {"x2": {"field": "end"}}},
                      end("start", names[a]), end("end", names[b])]}


def smooth_spec(r):
    """A histogram as a smooth curve: the density of the numbers in place of their bins, in the same panels."""
    spec = undress({k: v for k, v in full_spec(r).items() if k != "$schema"})
    enc = spec["encoding"]
    d = r["channel"]
    m = "x" if d == "y" else "y"
    by = [f for f in ("series", "facet1", "facet2") if any(isinstance(e, dict) and e.get("field") == f for e in enc.values())]
    spec["transform"] = [{"density": "dim", "groupby": by, "steps": 100, "as": ["dim", "density"]}]
    enc[d].pop("bin", None)
    enc[m] = {"field": "density", "type": "quantitative", "title": None, "axis": None, "stack": None}
    for channel in ("row", "column"):
        if channel in enc:
            enc[channel]["sort"] = None
    titled = {e["field"]: e.get("title") for e in enc.values() if isinstance(e, dict) and e.get("field") in by}
    enc["tooltip"] = [*({"field": f, "title": titled[f]} for f in by),
                      {"field": "dim", "type": "quantitative", "title": enc[d].get("title") or r["titles"][r["di"]], "format": CURVE_FORMAT}]
    spec["mark"] = {"type": "area", "line": True, "opacity": 0.6}
    spec.pop("title", None)
    return spec


def alternative_spec(r, name):
    """The spec of one alternative. Each is the recommended spec with one
    thing changed, so that it shows the same columns in the same slots."""
    if name == "table":
        return table_spec(r)
    if name in chart_net.PLACEMENTS:             # the same table with the columns placed otherwise, decided anew
        return {k: v for k, v in full_spec(placed(r, name)).items() if k != "$schema"}
    if name == "treemap":
        return treemap_spec(r)
    if name == "areas":
        return areas_spec(r)
    if name in ("strip", "boxplot", "errorbars"):
        return rows_spec(r, name)
    if name == "smooth":
        return smooth_spec(r) if r["bin"] == "binned" else curves_spec(r)
    if name == "path":
        return path_spec(r)
    if name == "dumbbell":
        return dumbbell_spec(r)
    if name == "parallel":
        return parallel_spec(r)
    if name == "moment":
        return moment_spec(r)
    if name == "pairs":
        return pairs_spec(r)
    if name.startswith("against:"):
        return against_spec(r, int(name[8:]))
    if r["form"] != "plain":                     # every other alternative is drawn from the bars or points under the form
        r = {**r, "form": "plain"}
    if name == "plain":
        return {k: v for k, v in full_spec(r).items() if k != "$schema"}
    if name in ("scatter", "bubble"):            # the measures against each other; the dimension labels the points
        return scatter_spec(r, *r["scatter_measures"][:3 if name == "bubble" else 2], label=r["di"])
    if r["mark"] == "rect":                      # a matrix is drawn from its bars, and so are its alternatives
        r = {**r, "mark": "bar"}
    if name in ("stacked", "grouped", "share"):  # the bars on top of each other, or side by side
        r = {**r, "stack": "grouped" if name == "grouped" else "stacked"}
    if name != "dots":                           # bars, areas and colours are read from zero
        r = {**r, "zero": "zero"}
    spec = undress({k: v for k, v in full_spec(r).items() if k != "$schema"})    # dressed again as what it becomes
    if name == "share":                          # each bar as shares of its own total
        m = "x" if r["channel"] == "y" else "y"
        spec["encoding"][m].update(stack="normalize", axis={"format": "%"}, title="share of " + (spec["encoding"][m].get("title") or "the total"))
        return spec
    if name in ("bars", "stacked", "grouped"):
        return spec
    enc = spec["encoding"]
    faceted = "row" in enc or "column" in enc
    if name == "dots":
        spec["mark"] = {"type": "point", "filled": True, "size": 40}
    elif name == "columns":                      # the line's points as upright bars, in order
        spec["mark"] = "bar"
        enc["x"].update(type="ordinal", sort="ascending")
        if r["type"] == "temporal":
            enc["x"]["timeUnit"] = "yearmonthdate"
        spec["width"] = {"step": 8 if faceted else 14}
        side_by_side(r, spec)
    elif name == "line":                         # the bars in their order, joined up
        d, m = r["channel"], "x" if r["channel"] == "y" else "y"
        if d == "y":                             # the order runs from left to right
            enc["x"], enc["y"] = enc["y"], enc["x"]
            scales = spec.get("resolve", {}).get("scale", {})
            for a, b in (("x", "y"),):
                scales[a], scales[b] = scales.get(b), scales.get(a)
            for key in [k for k, v in scales.items() if v is None]:
                del scales[key]
            if isinstance(spec.get("title"), dict):          # the measure's name stood under the panels
                spec["title"] = {**{k: v for k, v in spec["title"].items() if k != "orient"}, "anchor": "start"}
        if enc["x"].get("sort") == "-x":
            enc["x"]["sort"] = None
        enc.pop("xOffset", None), enc.pop("yOffset", None)
        spec["mark"] = {"type": "line", "point": True}
        if faceted:
            spec["height"] = 90
        else:
            spec["width"], spec["height"] = 300, 200
    elif name == "area":                         # the lines as stacked bands
        spec["mark"] = "area"
        without_totals(r, spec)
    elif name in ("heatmap", "grid"):            # colour moves to the other axis, the measure becomes the colour
        d = r["channel"]
        m = "x" if d == "y" else "y"
        # without a colour, the panels are the other axis: 24 hours of 30 days are one grid
        measure, colour = enc.pop(m), enc.pop("color", None) or enc.pop("row", None) or enc.pop("column")
        spec.pop("resolve", None)
        enc[m] = {"field": colour["field"], "type": "nominal", "title": colour.get("title"), "sort": None}
        enc["color"] = {**measure, "type": "quantitative"}
        if r["measure_scale"] == "symlog":                       # a wide range with zero in it: equal steps for equal factors, down to zero
            below = any((v.get("value") or 0) < 0 for v in spec["data"]["values"])
            enc["color"]["scale"] = {"type": "symlog", **({"scheme": "redblue", "domainMid": 0} if below else {})}
        elif r["measure_scale"] == "diverging":                  # two hues that meet at zero
            enc["color"]["scale"] = {"scheme": "redblue", "domainMid": 0}
        elif r["measure_scale"] == "log":                        # values over a wide range: equal steps for equal factors
            enc["color"]["scale"] = {"type": "log"}
        elif r["measure_scale"] == "ratio":                      # a log scale with two hues that meet at 1
            enc["color"]["scale"] = {"type": "log", "domainMid": 1, "range": ["#f1a340", "#f7f7f7", "#998ec3"]}
        if isinstance(spec.get("title"), dict):                  # the measure's name had moved to the title
            enc["color"]["title"] = spec.pop("title")["text"]
        if d == "x":
            enc["x"].update(type="ordinal", sort="ascending")
            if r["type"] == "temporal":
                enc["x"]["timeUnit"] = "yearmonthdate"
        elif enc["y"].get("sort") == "-x":
            enc["y"]["sort"] = {"field": "value", "op": "sum", "order": "descending"}
        enc.pop("xOffset", None), enc.pop("yOffset", None)
        spec["mark"] = "rect"
        spec["width"], spec["height"] = {"step": 16}, {"step": 18}
        if name == "grid":                       # the measure as the size of a bubble; the rows keep their colours
            enc["size"] = {**enc.pop("color"), "scale": {"range": [0, 600]}}
            enc["color"] = {"field": enc["y"]["field"], "type": "nominal", "sort": enc["y"].get("sort"), "legend": None}
            spec["mark"] = "circle"
            spec["width"], spec["height"] = {"step": 44}, {"step": 30}
    elif name == "pie":                          # the bars as slices, the names as colours
        dim = enc.pop("y")
        measure = enc.pop("x")
        enc["theta"] = {**measure, "stack": True}
        # slices with an order of their own (the file order is kept) get a ramp
        ordered = r["type"] == "nominal" and r["sort"] == "none"
        enc["color"] = {"field": dim["field"], "type": "ordinal" if ordered else "nominal", "sort": None,
                        "title": dim.get("title") or r["titles"][r["di"]]}
        if r["sort"] == "-measure":
            enc["order"] = {"field": "value", "type": "quantitative", "sort": "descending"}
        spec["mark"] = {"type": "arc", "stroke": "white"}
        spec.pop("resolve", None)
        spec["width"] = spec["height"] = 80 if faceted else 150
        spec.setdefault("title", {"text": measure.get("title") or r["titles"][r["measures"][0]],
                                  "fontSize": 11, "anchor": "middle"})
    return spec


def moment_spec(r):
    """A date on the axis and the hour of the day as the colour, drawn as what they are together: one
    line over the days and hours. The hour is added to its date, and the colour has nothing left to say."""
    di, si = r["di"], r["si"]
    grid = []
    for row in r["grid"]:
        day, hour = to_iso(row[di], r["day_first"][di]), parse_number(row[si])
        if day is None or hour is None:
            continue
        at = datetime.datetime.fromisoformat(day) + datetime.timedelta(hours=hour)
        grid.append([at.strftime("%Y-%m-%dT%H:%M:%S") if c == di else cell for c, cell in enumerate(row)])
    titles = [f"{t} and {r['titles'][si]}" if c == di else t for c, t in enumerate(r["titles"])]
    one = {**r, "grid": grid, "titles": titles, "columns": [list(column) for column in zip(*grid)], "color": "none", "si": None,
           "color_scale": "categorical", "points": "no", "form": "plain"}
    return undress({k: v for k, v in full_spec(one).items() if k != "$schema"})


def ranked_alternatives(r):
    """By score. Equal conditions give nearly equal scores; the network's
    own small bias per alternative then decides the order."""
    return sorted(r["alt_scores"].items(), key=lambda kv: -kv[1])


def alternatives(r, threshold=0.5):
    """The workable alternatives, best first: (name, score, spec)."""
    out = []
    for name, p in ranked_alternatives(r):
        if p <= threshold:
            continue
        # one measure against the others is written once for each measure: `against:0`, `against:1`, ...
        for a in ([f"against:{k}" for k in range(len(pair_columns(r)))] if name == "against" else [name]):
            spec = alternative_spec(r, a)
            paint(spec, r["color_scale"] == "two hues")      # the same palette as the chart it stands beside
            dress(spec)
            out.append((a, p, spec))
    return out


def alternatives_sheet(r):
    """One strip: the recommended chart, then each workable alternative with its score."""
    def panel(spec, label, colour):
        spec = {k: v for k, v in spec.items() if k not in ("$schema", "config", "params")}   # one sheet, no clicks
        spec = {**spec, "encoding": {k: v for k, v in spec["encoding"].items() if k != "opacity" or "condition" not in v}} \
            if "encoding" in spec else spec
        if spec.get("mark") == "text":
            spec["mark"] = {"type": "text", "fontSize": 30}
        return {"vconcat": [spec], "title": {"text": label, "anchor": "start", "color": colour, "fontSize": 13}}
    panels = [panel(full_spec(r), f"recommended: {r['mark']}", "black")]
    panels += [panel(spec, f"{placement_label(r, name) if name in chart_net.PLACEMENTS else name}  {p:.0%}", "#555")
               for name, p, spec in alternatives(r)]
    return {"$schema": "https://vega.github.io/schema/vega-lite/v5.json", "hconcat": panels, "spacing": 40,
            "resolve": {"scale": {"color": "independent", "size": "independent"}}}


def report(r):
    """What the networks decided, for a person to read."""
    pick = lambda i: r["titles"][i] if i is not None else "none"
    lines = []
    if r["input"]:
        i = r["input"]
        units = [u for u in i["column_units"] + i["row_units"] if u]
        lines.append(f"input      {i['format']} ({max(i['p_format']):.0%}), decimal {i['decimal']} ({max(i['p_decimal']):.0%}), "
                     f"{i['nulls']} without a value, {i['numbers']} numbers respelled, {i['quoted']} quotes removed"
                     + (f", units: {', '.join(dict.fromkeys(units))}" if units else ""))
    lines += [f"table      {r['orientation']} ({r['p_orientation'].max():.0%}), "
             f"{r['header']} ({r['p_header'].max():.0%}), {len(r['grid'])} rows"]
    for name, role, p in zip(r["titles"], r["roles"], r["p_roles"]):
        lines.append(f"column     {name}: {role} ({p.max():.0%})")
    lines.append(f"slots      dimension = {pick(r['di'])}; colour = {pick(r['si'])}; "
                 f"facets = {pick(r['f1'])}, {pick(r['f2'])}; "
                 f"measures = {', '.join(r['names'][i] for i in r['measures']) or 'none'}")
    used = {r["di"], r["si"], r["f1"], r["f2"], *drawn(r)}
    left = [name for i, name in enumerate(r["titles"]) if i not in used]
    if left:
        lines.append(f"           not shown: {', '.join(left)}")
    conf, i = [], 0
    for name, tokens in chart_net.HEADS:
        p = r["probs"][i:i + len(tokens)]
        if name.startswith("alt."):
            pass
        elif r["mark"] != "text" or name in ("mark", "measure.aggregate"):
            conf.append(f"{name} = {tokens[int(p.argmax())]} ({p.max():.0%})")
        i += len(tokens)
    lines.append("chart      " + "; ".join(conf))
    ranked = ranked_alternatives(r)
    lines.append("also works " + ("; ".join(f"{a} ({p:.0%})" for a, p in ranked if p > 0.5) or "nothing else")
                 + "   not: " + ("; ".join(f"{a} ({p:.0%})" for a, p in ranked if p <= 0.5) or "-"))
    return "\n".join(lines)


def main():
    ap = argparse.ArgumentParser(description="Recommend a chart with the hand-wired networks.")
    ap.add_argument("csv", help="CSV file, or - for standard input")
    ap.add_argument("--spec", action="store_true", help="print a complete Vega-Lite spec with the data")
    ap.add_argument("--alts", action="store_true",
                    help="print a spec that shows the chart next to its workable alternatives")
    args = ap.parse_args()
    r = recommend(*read_table(args.csv))
    print(report(r), file=sys.stderr)
    print(json.dumps(alternatives_sheet(r), indent=2) if args.alts else
          json.dumps(full_spec(r), indent=2) if args.spec else json.dumps(fragment(r)))


if __name__ == "__main__":
    main()
