"""CSV -> network -> Vega-Lite spec.

The network (prototype.py) decides the mark, the channel and type of the
dimension, the aggregate of the measure, and what colour splits the chart
by. Everything here is plumbing around it: reading the CSV, describing
its columns, and writing the network's tokens into a spec.

    python3 python/pipeline.py data.csv            # the network's fragment
    python3 python/pipeline.py data.csv --spec     # a complete spec with data
"""
import argparse
import csv
import json
import re
import sys

from prototype import HEADS, decode, features, forward

MONTHS = ["jan", "feb", "mar", "apr", "may", "jun", "jul", "aug", "sep", "oct", "nov", "dec"]
FULL_MONTHS = ["january", "february", "march", "april", "may", "june", "july", "august",
               "september", "october", "november", "december"]


def parse_number(s):
    try:
        v = float(s.replace(",", "").replace("_", "").rstrip("%"))
    except ValueError:
        return None
    return v if v == v and abs(v) != float("inf") else None


def _year(s):
    return int(s) if re.fullmatch(r"\d{4}", s) and 1900 <= int(s) <= 2100 else None


def _int(s, lo, hi):
    return int(s) if re.fullmatch(r"\d{1,2}", s) and lo <= int(s) <= hi else None


def _month(s):
    s = s.lower()
    if s in FULL_MONTHS:
        return FULL_MONTHS.index(s) + 1
    if s in MONTHS or s == "sept":
        return MONTHS.index(s[:3]) + 1
    return None


def _quarter(s):
    return (int(s[1]) - 1) * 3 + 1 if re.fullmatch(r"[Qq][1-4]", s) else None


def to_iso(s):
    """Normalises a common date spelling to ISO local time, or returns None.

    A lone number or a lone month name is not a date here; a column of
    plain years is handled by column_shape.
    """
    time = "00:00:00"
    m = re.fullmatch(r"(.+?)[T ](\d{1,2}):(\d{2})(?::(\d{2})(?:\.\d+)?)?(?:Z|[+-]\d{2}:?\d{2})?", s)
    if m:
        s = m.group(1)
        time = f"{int(m.group(2)):02d}:{m.group(3)}:{m.group(4) or '00'}"
    parts = [p for p in re.split(r"[-/. ,]+", s) if p]
    y = mo = d = None
    if len(parts) == 2:
        a, b = parts
        d = 1
        if _year(a):                     # 2024-03, 2024-Q1, 2024 Mar
            y, mo = _year(a), _int(b, 1, 12) or _quarter(b) or _month(b)
        elif _year(b):                   # Q1 2024, Mar 2024
            y, mo = _year(b), _quarter(a) or _month(a)
    elif len(parts) == 3:
        a, b, c = parts
        if _year(a):                     # 2024-03-05
            y, mo, d = _year(a), _int(b, 1, 12), _int(c, 1, 31)
        elif _year(c):
            y = _year(c)
            if _month(b):                # 5 Mar 2024
                mo, d = _month(b), _int(a, 1, 31)
            elif _month(a):              # Mar 5, 2024
                mo, d = _month(a), _int(b, 1, 31)
            elif "/" in s and _int(a, 1, 12):   # 3/5/2024 is month first
                mo, d = _int(a, 1, 12), _int(b, 1, 31)
            else:                        # 05.03.2024, 05-03-2024, 25/3/2024
                mo, d = _int(b, 1, 12), _int(a, 1, 31)
    if not (y and mo and d):
        return None
    return f"{y:04d}-{mo:02d}-{d:02d}T{time}"


def column_shape(cells):
    """Returns (kind, distinct, rows) of a column, ignoring empty cells."""
    cells = [c.strip() for c in cells if c.strip()]
    numbers = [parse_number(c) for c in cells]
    if not cells:
        kind = "categorical"
    elif all(_year(c) for c in cells) or all(to_iso(c) for c in cells):
        kind = "temporal"
    elif all(n is not None for n in numbers):
        kind = "numeric"
    else:
        kind = "categorical"
    distinct = len(set(numbers if kind == "numeric" else cells))
    return kind, distinct, len(cells)


def read_csv(path):
    f = sys.stdin if path == "-" else open(path, newline="", encoding="utf-8-sig")
    rows = [r for r in csv.reader(f) if any(c.strip() for c in r)]
    if not rows:
        raise SystemExit("the input has no rows")
    return [h.strip() for h in rows[0]], rows[1:]


def column_index(header, name, default):
    if name is None or name == "":
        return default
    if name in header:
        return header.index(name)
    if name.isdigit() and 1 <= int(name) <= len(header):
        return int(name) - 1
    raise SystemExit(f"no column '{name}'; columns are: {', '.join(header)}")


def recommend(header, body, dimension=None, measure=None, series=None):
    """Runs the network on a table. Returns everything a caller may need."""
    col = lambda i: [r[i].strip() if i < len(r) else "" for r in body]
    di = column_index(header, dimension, 0)
    kinds = [column_shape(col(i))[0] for i in range(len(header))]
    others = [i for i in range(len(header)) if i != di]
    # Measures: the other columns that hold numbers, or the one that was named.
    measures = [i for i in others if kinds[i] == "numeric"]
    if measure is not None:
        measures = [column_index(header, measure, None)]
    # Series candidate: the first other column that holds categories.
    categorical = [i for i in others if kinds[i] == "categorical" and i not in measures]
    si = column_index(header, series, categorical[0] if categorical else None)

    kind, distinct, rows = column_shape(col(di))
    series_distinct = pairs = 0
    if si is not None:
        present = [(d, c) for d, c in zip(col(di), col(si)) if d and c]
        series_distinct, pairs = len({c for _, c in present}), len(set(present))
    probs = forward(features(kind, distinct, rows, series_distinct, pairs, max(len(measures), 1)))
    mark, channel, dtype, aggregate, color = decode(probs)
    return dict(di=di, si=si, measures=measures or [others[0] if others else di],
                kind=kind, distinct=distinct, rows=rows,
                series_distinct=series_distinct, pairs=pairs, probs=probs,
                mark=mark, channel=channel, type=dtype, aggregate=aggregate, color=color)


def fragment(r):
    """The part of the spec that the network decides, and nothing else.

    It names no columns. With color = measures, the measure columns are
    folded into the pair (key, value); their names go into the empty fold
    list when the full spec is written.
    """
    enc = {r["channel"]: {"type": r["type"]}}
    m = {}
    if r["aggregate"] != "none":
        m["aggregate"] = r["aggregate"]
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


def full_spec(r, header, body):
    """The fragment, plus data and field names, as a spec that renders.

    Data fields get safe names (dim, value, series, or a cleaned header)
    with the CSV headers as titles, so that a header such as "a.b" or
    "rate[%]" cannot be read as a path.
    """
    wide = r["color"] == "measures"
    safe = {}
    for i in r["measures"]:
        name = re.sub(r"[^\w ]", "_", header[i]) or f"column {i + 1}"
        safe[i] = name if name not in safe.values() and name != "dim" else f"{name} ({i + 1})"
    cell = lambda row, i: row[i].strip() if i < len(row) else ""
    values = []
    for row in body:
        dv = cell(row, r["di"])
        if not dv:
            continue
        if r["type"] == "temporal":
            dv = to_iso(dv) or f"{dv}-01-01T00:00:00"
        elif r["kind"] == "numeric":
            dv = parse_number(dv)
        v = {"dim": dv}
        if wide:
            v.update({safe[i]: parse_number(cell(row, i)) for i in r["measures"]})
        else:
            v["value"] = parse_number(cell(row, r["measures"][0]))
            if v["value"] is None:
                continue
        if r["color"] == "series":
            v["series"] = cell(row, r["si"])
            if not v["series"]:
                continue
        values.append(v)

    spec = fragment(r)
    enc = spec["encoding"]
    dim = enc[r["channel"]]
    dim.update(field="dim", title=header[r["di"]])
    if r["type"] in ("nominal", "ordinal") and r["kind"] != "numeric":
        dim["sort"] = None      # keep the order of the file
    m = enc.setdefault("x" if r["channel"] == "y" else "y", {})
    name = "value" if wide else header[r["measures"][0]]
    m.update(field="value", type="quantitative",
             title=f"{m['aggregate']} of {name}" if "aggregate" in m else name)
    if wide:
        spec["transform"][0]["fold"] = list(safe.values())
        enc["color"].update(title=None, sort=None)
    elif r["color"] == "series":
        enc["color"].update(field="series", title=header[r["si"]], sort=None)
    return {"$schema": "https://vega.github.io/schema/vega-lite/v5.json",
            "data": {"values": values}, **spec}


def main():
    ap = argparse.ArgumentParser(description="Recommend a chart with the hand-wired network.")
    ap.add_argument("csv", help="CSV file with a header row, or - for standard input")
    ap.add_argument("--dimension", help="dimension column, by header name or 1-based position (default: first)")
    ap.add_argument("--measure", help="measure column (default: every other numeric column)")
    ap.add_argument("--series", help="series candidate column (default: the first other categorical column)")
    ap.add_argument("--spec", action="store_true", help="print a complete Vega-Lite spec with the data")
    args = ap.parse_args()
    header, body = read_csv(args.csv)
    r = recommend(header, body, args.dimension, args.measure, args.series)
    print(json.dumps(full_spec(r, header, body) if args.spec else fragment(r), indent=2 if args.spec else None))
    conf, i = [], 0
    for name, tokens in HEADS:
        conf.append(f"{name} {max(r['probs'][i:i + len(tokens)]):.0%}")
        i += len(tokens)
    cand = f"{header[r['si']]} ({r['series_distinct']} values)" if r["si"] is not None else "none"
    print(f"dimension = {header[r['di']]}: {r['kind']}, {r['distinct']} distinct values in {r['rows']} rows; "
          f"series candidate = {cand}; {len(r['measures'])} measure column(s)\n" + ", ".join(conf), file=sys.stderr)


if __name__ == "__main__":
    main()
