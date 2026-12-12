"""Runs the networks on one outside file and prints what they decide, as JSON.

    python3 tests/external/run_one.py <file> [max rows]

The file is data from somewhere else: it is only read as text."""
import json
import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[2] / "python"))
import chart_net  # noqa: E402
import pipeline  # noqa: E402

path, limit = sys.argv[1], int(sys.argv[2]) if len(sys.argv) > 2 else 3000
text = pathlib.Path(path).read_text(errors="replace")
lines = text.split("\n")
cut = len(lines) > limit + 1
if cut:
    tmp = pathlib.Path(sys.argv[3] if len(sys.argv) > 3 else "/tmp") / ("cut_" + pathlib.Path(path).name)
    tmp.write_text("\n".join(lines[:limit + 1]))
    path = str(tmp)
grid, info = pipeline.read_table(path)
r = pipeline.recommend(grid, info)
x = dict(zip(chart_net.INPUTS, r["inputs"]))
title = lambda i: r["titles"][i] if i is not None else None
alts = [(a, round(p, 3)) for a, p in pipeline.ranked_alternatives(r) if p > 0.5]
print(json.dumps(dict(
    rows=len(r["grid"]), columns=r["width"], cut=cut, roles=r["roles"], titles=r["titles"][:r["width"]],
    mark=r["mark"], channel=r["channel"], type=r["type"], aggregate=r["aggregate"], color=r["color"],
    facet1=r["facet1"], facet2=r["facet2"], size=r["size"], stack=r["stack"], bin=r["bin"], form=r["form"], measure_facet=r["measure_facet"],
    dim=title(r["di"]), colour=title(r["si"]), f1=title(r["f1"]), f2=title(r["f2"]),
    measures=[r["titles"][m] for m in r["measures"]], distinct=float(x["distinct"]),
    alternatives=[a for a, _ in alts],
    placements={a: pipeline.placement_label(r, a) for a, _ in alts if a in chart_net.PLACEMENTS})))
