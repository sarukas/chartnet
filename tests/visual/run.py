"""Visual test suite: CSV -> network -> Vega-Lite -> PNG.

For each case in cases.tsv this runs the pipeline on cases/<case>.csv,
compares what the networks decided (orientation, header, column roles, the
chart tokens and the workable alternatives) with what is expected, and
renders the spec to out/<case>.png. out/contact.png shows all cases on one
sheet. out/alts/<case>.png shows the chart next to its alternatives.

A case with status xfail is a target: cases.tsv says what the right answer
is, and the networks do not give it yet. It is rendered and reported, and
does not fail the run. It fails the run if it starts to pass, so that the
status gets updated. A target may name a token the networks do not have
yet, and may leave its alternatives open with a *.

    pip install numpy vl-convert-python pillow
    python3 tests/visual/run.py
"""
import csv
import io
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent.parent / "python"))

import vl_convert as vlc  # noqa: E402
from PIL import Image  # noqa: E402
from pipeline import alternatives_sheet, full_spec, ranked_alternatives, read_table, recommend  # noqa: E402


Image.MAX_IMAGE_PIXELS = None       # the images are our own renders
MAX_SIDE = 3000     # pixels: a chart of a whole dataset in many panels is scaled down to this


def save(path, png):
    """Writes a rendered chart. One that is very large is scaled down, so
    that the committed images stay small enough to diff and to open."""
    image = Image.open(io.BytesIO(png))
    if max(image.size) > MAX_SIDE:
        image.thumbnail((MAX_SIDE, MAX_SIDE))
        image.save(path, optimize=True)
    else:
        path.write_bytes(png)


def main():
    out = HERE / "out"
    out.mkdir(exist_ok=True)
    cases = list(csv.DictReader(open(HERE / "cases.tsv", encoding="utf-8"), delimiter="\t", quoting=csv.QUOTE_NONE))
    failures, panels = 0, []
    for c in cases:
        r = recommend(*read_table(HERE / "cases" / f"{c['case']}.csv"))
        if not r["measures"]:       # nothing to draw: possible only for a target
            assert c["status"] == "xfail", c["case"]
            print(f"xfail  {c['case']:30s} no measure column, so no chart\n       {c['why']}")
            continue
        spec = full_spec(r)
        # Channel, type, colour and facets mean nothing under a text mark; sort only matters for bars.
        chart = (r["mark"], r["aggregate"]) if r["mark"] == "text" else \
                (r["mark"], r["channel"], r["type"], r["aggregate"],
                 r["color"] + (" " + r["color_scale"] if r["color"] != "none" and r["color_scale"] != "categorical" else ""),
                 r["facet1"], r["facet2"],
                 r["sort"] if r["mark"] == "bar" else "size" if r["size"] == "measure" else "-") \
                + (("grouped",) if r["mark"] == "bar" and r["color"] != "none" and r["stack"] == "grouped" else ()) \
                + (("binned",) if r["bin"] == "binned" else ()) \
                + ((f"measures in {r['measure_facet']}s",) if r["measure_facet"] != "none" else ()) \
                + ((r["form"],) if r["form"] != "plain" else ())
        alts = ",".join(a for a, p in ranked_alternatives(r) if p > 0.5) or "none"
        got = (r["orientation"], r["header"], ",".join(r["roles"]), "/".join(chart), alts)
        want = (c["orientation"], c["header"], c["roles"], c["chart"], alts if c["alternatives"] == "*" else c["alternatives"])
        png = vlc.vegalite_to_png(spec, scale=2)
        save(out / f"{c['case']}.png", png)
        (out / f"{c['case']}.vl.json").write_text(json.dumps(spec, indent=1) + "\n")
        (out / "alts").mkdir(exist_ok=True)
        save(out / "alts" / f"{c['case']}.png", vlc.vegalite_to_png(alternatives_sheet(r), scale=2))

        ok = got == want and len((spec.get("data") or spec["layer"][-1]["data"])["values"]) > 0 and png[:4] == b"\x89PNG"
        if c["status"] == "xfail":
            verdict = "XPASS (update cases.tsv)" if ok else "xfail"
            failures += ok
        else:
            verdict = "ok" if ok else "FAIL"
            failures += not ok
        print(f"{verdict:6s} {c['case']:30s} {' | '.join(got)}"
              + ("" if got == want else f"\n       expected {' ' * 24}{' | '.join(want)}"))
        if verdict != "ok":
            print(f"       {c['why']}")

        panel = {k: v for k, v in spec.items() if k not in ("$schema", "config")}
        if panel.get("mark") == "text":
            panel["mark"] = {"type": "text", "fontSize": 30}
        tag = "" if verdict == "ok" else f"  [{verdict.split()[0]}]"
        enc = panel.get("encoding", {})
        if "projection" in panel:                  # a map is cut to its points: it keeps its size
            size = {}
        elif "row" in enc or "column" in enc:      # small panels, so the sheet stays a sheet
            size = dict(width=60 if "column" in enc else 220,
                        height=28 if panel.get("mark") == "line" else {"step": 10})
        else:
            size = dict(width=220, height=140)
        # The sheet puts its own title on the panel; keep a measure title as a last line.
        measure = [panel["title"]["text"]] if isinstance(panel.get("title"), dict) else []
        panel.update(**size,
                     title={"text": c["case"] + tag, "subtitle": [f"{got[0]}, {got[1]}: {got[2]}", got[3], f"also: {got[4]}"] + measure,
                            "color": "black" if verdict == "ok" else "firebrick"})
        panels.append(panel)

    sheet = {"$schema": "https://vega.github.io/schema/vega-lite/v5.json", "columns": 4, "concat": panels,
             "resolve": {"scale": {"color": "independent", "size": "independent"}}}
    save(out / "contact.png", vlc.vegalite_to_png(sheet, scale=2))
    print(f"\n{len(cases)} cases, {failures} unexpected; charts in {out.relative_to(Path.cwd()) if out.is_relative_to(Path.cwd()) else out}")
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
