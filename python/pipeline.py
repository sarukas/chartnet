"""CSV -> type network -> chart network -> Vega-Lite spec.

The two networks make every decision:

    type_net    which way the table lies, whether it has a header, what
                each column is, and which columns to chart
    chart_net   the mark, the channel and type of the dimension, the
                aggregate of the measure, and what colour splits by

The code here is plumbing: it reads the file, applies the decisions (it
transposes the table, takes off the header, picks the columns the
attention points at), and writes the tokens into a spec.

    python3 python/pipeline.py data.csv            # the network's fragment
    python3 python/pipeline.py data.csv --spec     # a complete spec with data
"""
import argparse
import csv
import json
import re
import sys

import numpy as np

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
    cells = np.array([[type_net.encode_cell(t) for t in row] for row in grid])

    p_orientation = type_net.orientation(cells)
    orientation = type_net.ORIENTATION[int(p_orientation.argmax())]
    if orientation == "wide":                                  # records in columns: turn the table
        grid, cells = [list(r) for r in zip(*grid)], cells.transpose(1, 0, 2)

    p_header = type_net.header(cells)
    has_header = type_net.HEADER[int(p_header.argmax())] == "header"
    names = [t or f"column {i + 1}" for i, t in enumerate(grid[0])] if has_header else \
            [f"column {i + 1}" for i in range(len(grid[0]))]
    if has_header:
        grid, cells = grid[1:], cells[1:]

    n = len(names)
    columns = [[row[c] for row in grid] for c in range(n)]
    roles, acts, stats, p_roles = [], [], [], []
    for c in range(n):
        p, a, distinct, rows, st = type_net.column_role(cells[:, c], columns[c])
        p_roles.append(p)
        roles.append(type_net.ROLES[int(p.argmax())])
        acts.append(a)
        stats.append(st)

    dim, series, measure_w = type_net.slots(acts)
    di = int(dim.argmax()) if dim.argmax() < n else None
    si = int(series.argmax()) if series.argmax() < n else None
    measures = [c for c in range(n) if measure_w[c] > 0.5]

    # The inputs of the chart network: what the attention reads off the columns.
    get = lambda key: np.array([a[key] for a in acts])
    spread, unique = np.array([s[1] for s in stats]), np.array([s[0] for s in stats])
    pairs = 0.0
    if di is not None and si is not None:
        present = [(a, b) for a, b in zip(columns[di], columns[si]) if a and b]
        pairs = len(set(present)) / max(len(present), 1)
    x = np.array([
        dim[:n] @ get("date"), dim[:n] @ get("number"), dim[:n] @ (get("text") + get("geo")),
        dim[:n] @ spread, dim[:n] @ unique + dim[n] / max(len(grid), 1),
        1 - series[n], series[:n] @ spread, pairs, measure_w.sum() / 10,
    ])
    probs = chart_net.forward(x)
    mark, channel, dtype, aggregate, color = chart_net.decode(probs)
    return dict(grid=grid, names=names, columns=columns, roles=roles, p_roles=p_roles,
                orientation=orientation, p_orientation=p_orientation,
                header="header" if has_header else "no header", p_header=p_header,
                di=di, si=si, measures=measures, inputs=x, probs=probs,
                mark=mark, channel=channel, type=dtype, aggregate=aggregate, color=color)


def fragment(r):
    """The part of the spec that the chart network decides, and nothing else.

    It names no columns. With color = measures, the measure columns are
    folded into the pair (key, value); their names go into the empty fold
    list when the full spec is written.
    """
    m = {"aggregate": r["aggregate"]} if r["aggregate"] != "none" else {}
    if r["mark"] == "text":
        return {"mark": "text", "encoding": {"text": {"type": "quantitative", **m}}}
    enc = {r["channel"]: {"type": r["type"]}}
    spec = {"mark": r["mark"]}
    if r["color"] == "series":
        enc["color"] = {"type": "nominal"}
    elif r["color"] == "measures":
        spec["transform"] = [{"fold": []}]
        m["field"] = "value"
        enc["color"] = {"field": "key", "type": "nominal"}
    if m:
        enc["x" if r["channel"] == "y" else "y"] = m
    return {**spec, "encoding": enc}


def full_spec(r):
    """The fragment, plus data and field names, as a spec that renders.

    Data fields get safe names (dim, value, series, or a cleaned header)
    with the column names as titles, so that a header such as "a.b" or
    "rate[%]" cannot be read as a path.
    """
    if not r["measures"]:
        raise SystemExit("the network found no measure column, so there is nothing to draw")
    names, di, si = r["names"], r["di"], r["si"]
    schema = {"$schema": "https://vega.github.io/schema/vega-lite/v5.json"}
    first = r["measures"][0]
    spec = fragment(r)

    if r["mark"] == "text":
        values = [{"value": v} for v in map(parse_number, r["columns"][first]) if v is not None]
        spec["encoding"]["text"].update(field="value", format=",.4~g")
        return {**schema, "data": {"values": values}, "title": names[first],
                "config": {"text": {"fontSize": 44}, "view": {"stroke": None}}, **spec}

    wide = r["color"] == "measures"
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
        if r["color"] == "series":
            v["series"] = row[si]
            if not v["series"]:
                continue
        values.append(v)

    enc = spec["encoding"]
    dim = enc[r["channel"]]
    dim.update(field="dim", title=names[di])
    if r["type"] in ("nominal", "ordinal") and not isinstance(values[0]["dim"] if values else "", float):
        dim["sort"] = None      # keep the order of the file
    m = enc.setdefault("x" if r["channel"] == "y" else "y", {})
    name = "value" if wide else names[first]
    m.update(field="value", type="quantitative",
             title=f"{m['aggregate']} of {name}" if "aggregate" in m else name)
    if wide:
        spec["transform"][0]["fold"] = list(safe.values())
        enc["color"].update(title=None, sort=None)
    elif r["color"] == "series":
        enc["color"].update(field="series", title=names[si], sort=None)
    return {**schema, "data": {"values": values}, **spec}


def report(r):
    """What the networks decided, for a person to read."""
    pick = lambda i: r["names"][i] if i is not None else "none"
    lines = [f"table      {r['orientation']} ({r['p_orientation'].max():.0%}), "
             f"{r['header']} ({r['p_header'].max():.0%}), {len(r['grid'])} rows"]
    for name, role, p in zip(r["names"], r["roles"], r["p_roles"]):
        lines.append(f"column     {name}: {role} ({p.max():.0%})")
    lines.append(f"slots      dimension = {pick(r['di'])}; series = {pick(r['si'])}; "
                 f"measures = {', '.join(r['names'][i] for i in r['measures']) or 'none'}")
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
