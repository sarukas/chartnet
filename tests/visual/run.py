"""Visual test suite: CSV -> network -> Vega-Lite -> PNG.

For each case in cases.tsv this runs the pipeline on cases/<case>.csv,
compares the network's four tokens with the expected ones, and renders the
spec to out/<case>.png. out/contact.png shows all cases on one sheet.

A case with status xfail is a known wrong answer: it is rendered, and
reported, and does not fail the run. It fails the run if it starts to pass,
so that the status gets updated.

    pip install numpy vl-convert-python
    python3 tests/visual/run.py
"""
import csv
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent.parent / "python"))

import vl_convert as vlc  # noqa: E402
from pipeline import full_spec, read_csv, recommend  # noqa: E402


def main():
    out = HERE / "out"
    out.mkdir(exist_ok=True)
    cases = list(csv.DictReader(open(HERE / "cases.tsv", encoding="utf-8"), delimiter="\t", quoting=csv.QUOTE_NONE))
    failures, panels = 0, []
    for c in cases:
        header, body = read_csv(HERE / "cases" / f"{c['case']}.csv")
        r = recommend(header, body)
        spec = full_spec(r, body)
        # The network has no output for a second dimension yet: series is always none.
        got = (r["mark"], r["channel"], r["type"], r["aggregate"], "none")
        want = (c["mark"], c["channel"], c["type"], c["aggregate"], c["series"])
        png = vlc.vegalite_to_png(spec, scale=2)
        (out / f"{c['case']}.png").write_bytes(png)
        (out / f"{c['case']}.vl.json").write_text(json.dumps(spec, indent=1) + "\n")

        ok = got == want and len(spec["data"]["values"]) > 0 and png[:4] == b"\x89PNG"
        if c["status"] == "xfail":
            verdict = "XPASS (update cases.tsv)" if ok else "xfail"
            failures += ok
        else:
            verdict = "ok" if ok else "FAIL"
            failures += not ok
        print(f"{verdict:6s} {c['case']:30s} {'/'.join(got):34s}"
              + ("" if got == want else f" expected {'/'.join(want)}"))
        if verdict != "ok":
            print(f"       {c['why']}")

        panel = {k: v for k, v in spec.items() if k != "$schema"}
        tag = "" if verdict == "ok" else f"  [{verdict.split()[0]}]"
        panel.update(width=220, height=140,
                     title={"text": c["case"] + tag, "subtitle": "/".join(got),
                            "color": "black" if verdict == "ok" else "firebrick"})
        panels.append(panel)

    sheet = {"$schema": "https://vega.github.io/schema/vega-lite/v5.json", "columns": 4, "concat": panels}
    (out / "contact.png").write_bytes(vlc.vegalite_to_png(sheet, scale=2))
    print(f"\n{len(cases)} cases, {failures} unexpected; charts in {out.relative_to(Path.cwd()) if out.is_relative_to(Path.cwd()) else out}")
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
