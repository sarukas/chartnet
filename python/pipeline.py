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
import json
import re
import sys

import chart_net
import type_net

MONTHS = ["jan", "feb", "mar", "apr", "may", "jun", "jul", "aug", "sep", "oct", "nov", "dec"]


# ---- formatting values for Vega (after the networks have decided) --------
def parse_number(s):
    try:
        v = float(s.replace(",", "").replace("_", "").strip("%$€£ "))
    except ValueError:
        return None
    return v if v == v and abs(v) != float("inf") else None


def to_iso(s):
    """Rewrites a date as ISO local time, which is what Vega reads. The
    network has already decided that the column holds dates; this only
    changes the spelling. Returns None for a spelling it does not know."""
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
            elif "/" in s and num(a, 12):      # 3/5/2024 is month first
                mo, d = num(a, 12), num(b, 31)
            else:                              # 05.03.2024, 25/3/2024
                mo, d = num(b, 12), num(a, 31)
    return f"{y:04d}-{mo:02d}-{d:02d}T{time}" if y and mo and d else None


# ---- the pipeline ---------------------------------------------------------
def read_grid(path):
    """Reads a CSV as a plain rectangle of text: no row or column is special."""
    f = sys.stdin if path == "-" else open(path, newline="", encoding="utf-8-sig")
    rows = [[c.strip() for c in r] for r in csv.reader(f)]
    width = max((len(r) for r in rows), default=0)
    rows = [r + [""] * (width - len(r)) for r in rows if any(r)]
    keep = [c for c in range(width) if any(r[c] for r in rows)]
    grid = [[r[c] for c in keep] for r in rows]
    if not grid or not grid[0]:
        raise SystemExit("the input has no cells")
    return grid


def recommend(grid):
    """Runs both networks on a rectangle of text. Returns a dict with every
    decision and what the spec writer needs."""
    # One forward pass. The type network reads the table both as it lies
    # and turned; the chart network runs on each reading, and the two
    # answers are mixed by the orientation probabilities.
    p_orientation, readings = type_net.forward(grid)
    per_reading = [chart_net.forward(rd["inputs"]) for rd in readings]
    probs = p_orientation[0] * per_reading[0] + p_orientation[1] * per_reading[1]
    mark, channel, dtype, aggregate, color, facet1, facet2, sort = chart_net.decode(probs)

    # From here on, plumbing: make the table the networks decided on, so
    # that the spec writer has concrete rows and columns to take data from.
    k = int(p_orientation.argmax())
    rd = readings[k]
    if k == 1:                                   # records in columns: turn the table
        grid = [list(row) for row in zip(*grid)]
    has_header = rd["p_header"][0] > 0.5
    names = [t or f"column {i + 1}" for i, t in enumerate(grid[0])] if has_header else \
            [f"column {i + 1}" for i in range(len(grid[0]))]
    if has_header:
        grid = grid[1:]
    n = len(names)
    pointed = lambda attention: int(attention.argmax()) if attention.argmax() < n else None
    return dict(grid=grid, names=names, columns=[[row[c] for row in grid] for c in range(n)],
                roles=[type_net.ROLES[int(p.argmax())] for p in rd["p_roles"]], p_roles=rd["p_roles"],
                orientation=type_net.ORIENTATION[k], p_orientation=p_orientation,
                header="header" if has_header else "no header", p_header=rd["p_header"],
                di=pointed(rd["dim"]), si=pointed(rd["colour"]),
                f1=pointed(rd["facet1"]), f2=pointed(rd["facet2"]),
                measures=[c for c in range(n) if rd["measure_w"][c] > 0.5],
                inputs=rd["inputs"], probs=probs,
                mark=mark, channel=channel, type=dtype, aggregate=aggregate, color=color,
                facet1=facet1, facet2=facet2, sort=sort)


ROW_SORT = {"op": "mean", "order": "descending"}     # panels down the page: largest first


def fragment(r):
    """The part of the spec that the chart network decides, and nothing else.

    It names no columns. With color = measures, the measure columns are
    folded into the pair (key, value); their names go into the empty fold
    list when the full spec is written.
    """
    m = {"aggregate": r["aggregate"]} if r["aggregate"] != "none" else {}
    if r["mark"] == "text":
        return {"mark": "text", "encoding": {"text": {"type": "quantitative", **m}}}
    dim = {"type": r["type"]}
    if r["mark"] == "bar":
        dim["sort"] = {"none": None, "ascending": "ascending", "-measure": "-x"}[r["sort"]]
    enc = {r["channel"]: dim}
    spec = {"mark": r["mark"]}
    if r["color"] == "series":
        enc["color"] = {"type": "nominal"}
    elif r["color"] == "measures":
        spec["transform"] = [{"fold": []}]
        m["field"] = "value"
        enc["color"] = {"field": "key", "type": "nominal"}
    if m:
        enc["x" if r["channel"] == "y" else "y"] = m
    if r["facet1"] in ("row", "nested row"):
        enc["row"] = {"type": "nominal", "sort": dict(ROW_SORT)}
    elif r["facet1"] == "column":
        enc["column"] = {"type": "nominal"}
    if r["facet2"] == "column":
        enc["column"] = {"type": "nominal"}
    spec["encoding"] = enc
    if r["facet1"] == "nested row":           # each parent shows only its own children
        spec["resolve"] = {"scale": {r["channel"]: "independent"}}
    return spec


def full_spec(r):
    """The fragment, plus data, field names and sizes, as a spec that renders.

    Data fields get safe names (dim, value, series, facet1, facet2, or a
    cleaned header) with the column names as titles, so that a header such
    as "a.b" or "rate[%]" cannot be read as a path.
    """
    if not r["measures"]:
        raise SystemExit("the network found no measure column, so there is nothing to draw")
    names, di = r["names"], r["di"]
    schema = {"$schema": "https://vega.github.io/schema/vega-lite/v5.json"}
    first = r["measures"][0]
    spec = fragment(r)

    if r["mark"] == "text":
        values = [{"value": v} for v in map(parse_number, r["columns"][first]) if v is not None]
        spec["encoding"]["text"].update(field="value", format=",.4~g")
        return {**schema, "data": {"values": values}, "title": names[first],
                "config": {"text": {"fontSize": 44}, "view": {"stroke": None}}, **spec}

    enc = spec["encoding"]
    wide = r["color"] == "measures"
    # Which column feeds which extra field of the data.
    extra = {}
    if r["color"] == "series":
        extra["series"] = ("color", r["si"])
    for token, index, field in ((r["facet1"], r["f1"], "facet1"), (r["facet2"], r["f2"], "facet2")):
        if token != "none":
            extra[field] = ("row" if "row" in token else "column", index)

    safe = {}
    for i in r["measures"]:
        name = re.sub(r"[^\w ]", "_", names[i])
        safe[i] = name if name not in safe.values() and name != "dim" else f"{name} ({i + 1})"
    values = []
    for row in r["grid"]:
        dv = row[di]
        if r["type"] == "temporal":
            dv = to_iso(dv)
        elif r["roles"][di] == "measure" or parse_number(dv) is not None and r["type"] != "nominal":
            dv = parse_number(dv)
        if dv is None or dv == "":
            continue
        v = {"dim": dv}
        if wide:
            v.update({safe[i]: parse_number(row[i]) for i in r["measures"]})
        else:
            v["value"] = parse_number(row[first])
            if v["value"] is None:
                continue
        v.update({field: row[index] for field, (_, index) in extra.items()})
        if all(v[field] for field in extra):
            values.append(v)

    enc[r["channel"]].update(field="dim", title=names[di])
    m = enc.setdefault("x" if r["channel"] == "y" else "y", {})
    name = "value" if wide else names[first]
    m.update(field="value", type="quantitative",
             title=f"{m['aggregate']} of {name}" if "aggregate" in m else name)
    if wide:
        spec["transform"][0]["fold"] = list(safe.values())
        enc["color"].update(title=None, sort=None)
    for field, (channel, index) in extra.items():
        enc[channel].update(field=field, title=names[index])
        if channel == "color":
            enc[channel]["sort"] = None
        elif "sort" in enc[channel]:
            enc[channel]["sort"]["field"] = "value"
        if channel == "row" and r["mark"] == "bar":
            # One title for the nesting, not the dimension's name on every panel.
            enc[channel]["title"] = f"{names[index]} / {names[di]}"
            enc[r["channel"]]["title"] = None
    # An axis title that every panel would repeat is shown once, as a title
    # of the whole chart: the measure of lines in rows at the top left, the
    # measure of bars in columns under the panels.
    measure_channel = "x" if r["channel"] == "y" else "y"
    once = {"fontSize": 11, "fontWeight": "bold", "offset": 6}
    if measure_channel == "y" and "row" in enc:
        spec["title"] = {"text": enc["y"].pop("title"), "anchor": "start", **once}
        enc["y"]["title"] = None
    elif measure_channel == "x" and "column" in enc:
        spec["title"] = {"text": enc["x"].pop("title"), "orient": "bottom", "anchor": "middle", **once}
        enc["x"]["title"] = None
    # Panel sizes: short panels, so that many fit on a screen.
    if "row" in enc or "column" in enc:
        spec["width"] = 180 if "column" in enc else 360
        spec["height"] = 90 if r["mark"] == "line" else {"step": 14}
    return {**schema, "data": {"values": values}, **spec}


def report(r):
    """What the networks decided, for a person to read."""
    pick = lambda i: r["names"][i] if i is not None else "none"
    lines = [f"table      {r['orientation']} ({r['p_orientation'].max():.0%}), "
             f"{r['header']} ({r['p_header'].max():.0%}), {len(r['grid'])} rows"]
    for name, role, p in zip(r["names"], r["roles"], r["p_roles"]):
        lines.append(f"column     {name}: {role} ({p.max():.0%})")
    lines.append(f"slots      dimension = {pick(r['di'])}; colour = {pick(r['si'])}; "
                 f"facets = {pick(r['f1'])}, {pick(r['f2'])}; "
                 f"measures = {', '.join(r['names'][i] for i in r['measures']) or 'none'}")
    used = {r["di"], r["si"], r["f1"], r["f2"], *r["measures"]}
    left = [name for i, name in enumerate(r["names"]) if i not in used]
    if left:
        lines.append(f"           not shown, averaged over: {', '.join(left)}")
    conf, i = [], 0
    for name, tokens in chart_net.HEADS:
        p = r["probs"][i:i + len(tokens)]
        if r["mark"] != "text" or name in ("mark", "measure.aggregate"):
            conf.append(f"{name} = {tokens[int(p.argmax())]} ({p.max():.0%})")
        i += len(tokens)
    lines.append("chart      " + "; ".join(conf))
    return "\n".join(lines)


def main():
    ap = argparse.ArgumentParser(description="Recommend a chart with the hand-wired networks.")
    ap.add_argument("csv", help="CSV file, or - for standard input")
    ap.add_argument("--spec", action="store_true", help="print a complete Vega-Lite spec with the data")
    args = ap.parse_args()
    r = recommend(read_grid(args.csv))
    print(report(r), file=sys.stderr)
    print(json.dumps(full_spec(r), indent=2) if args.spec else json.dumps(fragment(r)))


if __name__ == "__main__":
    main()
