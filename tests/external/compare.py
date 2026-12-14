"""Compares what the networks decide with what a gallery draws from the same file.

    python3 tests/external/compare.py <usage.json> <ours.json>

usage.json: for each data file, the kinds of chart a gallery draws from it.
ours.json: for each data file, the output of run_one.py.
Prints a table in Markdown and the totals."""
import json
import re
import sys

# Kinds of chart the networks can draw at all, and those they cannot.
OUT_OF_REACH = {"circularpacking", "sunburst", "dendrogram", "sankey", "chord", "network", "arc",
                "venn", "wordcloud", "waffle", "spider",
                "streamgraph", "circularbarplot", "3d", "slope", "waterfall", "funnel", "candlestick",
                "donut", "connection", "hexbinmap", "pca"}


def kinds(r):
    """Our chart in the words of the galleries: the recommended kinds, and those of the alternatives."""
    mark, colour = r["mark"], r["color"] != "none"
    form = r.get("form", "plain")
    if form == "map":
        first = {"map", "bubblemap"}
    elif form == "areas":
        first = {"map"}
    elif form == "table":
        first = {"table"}
    elif form == "heatmap":
        first = {"heatmap"}
    elif form == "pairs":
        first = {"correlogram", "scatter"}
    elif form == "density":
        first = {"density2d"}
    elif form == "range":
        first = {"range", "lollipop"}
    elif r["bin"] == "binned":
        first = {"histogram"}
    elif mark == "bar":
        first = {"barplot"} | ({"stackedbar" if r["stack"] == "stacked" else "groupedbar"} if colour else set())
    elif mark == "line":
        first = {"line"}
    elif mark == "point":
        first = {"bubble", "scatter"} if r["size"] == "measure" else {"scatter"}
    elif mark == "rect":
        first = {"heatmap"}
    else:
        first = {"number"}
    names = {"dots": {"lollipop"}, "columns": {"barplot"}, "pie": {"pie"}, "area": {"stackedarea" if colour else "area", "area"},
             "heatmap": {"heatmap"}, "scatter": {"scatter"}, "bubble": {"bubble"}, "grid": {"heatmap"}, "bars": {"barplot"},
             "stacked": {"stackedbar"}, "table": {"table"}, "treemap": {"treemap"}, "areas": {"map"},
             "strip": {"beeswarm"}, "boxplot": {"boxplot"}, "parallel": {"parallel"},
             "line": {"line"}, "grouped": {"groupedbar"}, "smooth": {"density", "violin", "ridgeline"},
             "path": {"connectedscatter"}, "share": {"stackedbar"}, "errorbars": {"errorbar"}, "dumbbell": {"lollipop"},
             "pairs": {"correlogram"}, "against": {"scatter"}}
    other = set().union(*(names.get(a, set()) for a in r["alternatives"]))
    if "plain" in r["alternatives"]:             # the bars or points under a form
        other |= ({"scatter", "bubble"} if r["size"] == "measure" else {"scatter"}) if mark == "point" else {"barplot"}
    if mark == "line" and "area" in other:
        other.add("connectedscatter")           # dots on a line
    if mark == "line" and "dots" in r["alternatives"]:
        other.add("connectedscatter")
    return first, other


def said(r):
    place = lambda key, name: f", {name} {r[key]}" if r[key] else ""
    form = {"map": "map", "density": "density", "range": "ranges", "areas": "map of areas", "table": "table", "heatmap": "heatmap", "pairs": "every pair of the measures"}.get(r.get("form"))
    what = form or ("histogram" if r["bin"] == "binned" else {"bar": "bars", "line": "line", "point": "points", "rect": "heatmap", "text": "number"}[r["mark"]])
    by = f" by {r['dim']}" if r["dim"] else ""
    agg = {"mean": "mean ", "median": "median ", "count": "count ", "none": ""}[r["aggregate"]]
    of = ", ".join(r["measures"][:3]) + ("…" if len(r["measures"]) > 3 else "")
    return f"{what} of {agg}{of}{by}{place('colour', 'colour')}{place('f1', 'panels')}{place('f2', 'and')}"


def unread(r):
    """The whole file came out as one column whose title still holds the separators: the reader did not cut it."""
    return r["columns"] == 1 and bool(re.search(r'[ ,;"]', r["titles"][0].strip()))


def verdict(r, theirs):
    if "error" in r:
        return "failed"
    if unread(r):
        return "unread"
    first, other = kinds(r)
    if not theirs:
        return "unused"
    if first & theirs:
        return "same"
    if other & theirs:
        return "alternative"
    return "reach" if theirs <= OUT_OF_REACH else "differ"


WORDS = dict(same="same", alternative="theirs is our alternative", differ="differs", reach="no such chart here", unused="not drawn there",
             unread="file not read", failed="failed")

if __name__ == "__main__":
    usage, ours = (json.load(open(p)) for p in sys.argv[1:3])
    tally = dict.fromkeys(WORDS, 0)
    print("| File | Drawn in the galleries | Ours | Verdict |\n| --- | --- | --- | --- |")
    for name in sorted(usage):
        theirs = {k for k in usage[name]["charts"] if k != "other"}
        r = ours.get(name, {"error": "not run"})
        v = verdict(r, theirs)
        tally[v] += 1
        mine = "failed: " + r["error"] if v == "failed" else "one column" if v == "unread" else said(r)
        print(f"| `{name}` | {', '.join(sorted(theirs)) or '-'} | {mine} | {WORDS[v]} |")
    print()
    print(json.dumps(tally))
