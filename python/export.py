"""Exports the two networks for the TypeScript port in web/.

    python3 python/export.py

writes web/src/net/weights.json: every layer, table and constant, so that
no weight is typed a second time; and web/test/parity.json: for every
visual case, the table and everything Python decides and draws for it. The
port must reproduce that file.
"""
import csv
import json
from pathlib import Path

import numpy as np

import chart_net
import input_net
import limits
import pipeline
import re
import type_net

ROOT = Path(__file__).resolve().parent.parent


def clean(v):
    if isinstance(v, np.ndarray):
        return v.tolist()
    if isinstance(v, (np.floating, np.integer, np.bool_)):
        return v.item()
    if isinstance(v, dict):
        return {str(k): clean(x) for k, x in v.items()}
    if isinstance(v, (list, tuple)):
        return [clean(x) for x in v]
    return v


UNIT = re.compile(r'^\s*(\w+)\.(?:unit|ramp|at_least)\(\s*f?"([^"]+)"')
LAYER = re.compile(r'^(\w+) = Layer\(')


def purposes(module):
    """What each unit and each layer is for, in the words of the source:
    the comment at the end of the line that builds it, or else the comment
    lines right above. The network view of the page shows them."""
    units, layers, above = {}, {}, []
    for line in Path(module.__file__).read_text().split("\n"):
        code, _, comment = line.partition("  # ")
        if line.lstrip().startswith("#"):
            if not line.lstrip().startswith("# ----"):       # a section heading is not a purpose
                above.append(line.lstrip("# ").strip())
            continue
        if not line.strip():
            above = []
            continue
        found, made = UNIT.match(code), LAYER.match(code)
        note = comment.strip() or " ".join(above)
        if found:
            units.setdefault(found[1], {})[found[2]] = note
        elif made:
            layers[made[1]] = note
        if not found:
            above = []
    return units, layers


def layers(module, names):
    units, made = purposes(module)

    def layer(name):
        l = getattr(module, name)
        inputs = [""] * l.width
        for k, i in l.inputs.items():
            inputs[i] = inputs[i] or k
        return {"W": l.W, "b": l.b, "names": l.names, "lookup": l.lookup, "inputs": inputs,
                "purpose": made.get(name, ""), "notes": {k: v for k, v in units.get(name, {}).items() if v}}
    return {name: layer(name) for name in names}


def sparse(filters):
    return [[[int(pos), int(ch), float(w[pos, ch])] for pos, ch in zip(*np.nonzero(w))] for w in filters]


def input_weights():
    n = input_net
    names = ["SAME1", "SAME2", "FITS", "FORMAT1", "I1", "I2", "I3", "SIGN1", "LINE1", "LINE2", "TAKE1", "TAKE2", "SCALE1", "SCALE2", "APPLY"]
    return {
        "layers": layers(n, names),
        "charEmb": n.CHAR_EMB, "sameAs": {k: ord(v) for k, v in n.SAME_AS.items()},
        "filters": sparse(n.FILTERS), "filterBias": n.FILTER_BIAS, "convPool": n.CONV_POOL,
        "nullMemory": n.NULL_MEMORY, "currencyMemory": n.CURRENCY_MEMORY,
        "multiplierMemory": n.MULTIPLIER_MEMORY, "multiplierPower": n.MULTIPLIER_POWER, "multiplierSure": n.MULTIPLIER_SURE,
        "keep": n.KEEP, "asPoint": n.AS_POINT, "formatW": n.FORMAT_W, "formatB": n.FORMAT_B,
        "delimiters": n.DELIMITERS, "delimiterNames": n.DELIMITER_NAMES, "delimiterBias": n.DELIMITER_BIAS,
        "channels": n.CHANNELS, "cellOut": n.CELL_OUT, "decimal": n.DECIMAL,
        "const": {"G": n.G, "TAPS": n.TAPS, "MAX_LINES": n.MAX_LINES, "W_EVIDENCE": n.W_EVIDENCE,
                  "W_SEMICOLON": n.W_SEMICOLON},
    }


def weights():
    t, c = type_net, chart_net
    type_layers = ["C1", "C2", "C3", "PURITY", "PURE", "HEAD1", "HEAD2", "ROWS2", "R1", "R2", "ORDER1", "MULTI",
                   "SLOT1", "ANY", "LONE", "SPREAD1", "SPREAD2", "SPAN1", "SPAN2", "PLACE", "PLACED1", "PLACED2", "HOUR1", "HOUR2", "ACROSS1", "ACROSS2", "REL1", "REL2", "REL3", "KEY", "CLOUD1", "TOGETHER1", "TOGETHER2", "COPY", "OWN", "SQUARE", "FLAT", "ALL", "INVERSE", "ONE", "NAMES", "NAMED", "IDENT", "UNIQUE", "KEYED", "KEY_NUMBER", "ROW_NUMBER", "ROW_NUMBER2", "YEARS1", "YEARS2", "CODE1", "CODE2", "ASIDE1", "ASIDE2", "STAMP1", "STAMP2", "CROWDED", "HANDED_OUT", "LED1", "LED2"]
    filters = sparse(t.FILTERS)
    return {
        "type": {
            "layers": layers(t, type_layers),
            "charEmb": t.CHAR_EMB, "filters": filters, "filterBias": t.FILTER_BIAS, "convPool": t.CONV_POOL,
            "fpChar": t.FP_CHAR, "fpPos": t.FP_POS, "fold": t.FOLD, "placeMemory": t.PLACE_MEMORY, "codeMemory": t.CODE_MEMORY,
            "C4": t.C4, "roleW": t.ROLE_W, "orderW": t.ORDER_W, "orderB": t.ORDER_B,
            "channels": t.CHANNELS, "cellOut": t.CELL_OUT, "roles": t.ROLES, "orientation": t.ORIENTATION,
            "dateOrder": t.DATE_ORDER, "land": t.LAND_FILE["rows"],
            "const": {"SHARP": t.SHARP, "POSITION": t.POSITION, "NONE_DIMENSION": t.NONE_DIMENSION,
                      "NONE_OTHER": t.NONE_OTHER, "NEXT_SHARP": t.NEXT_SHARP, "EVEN_K": t.EVEN_K,
                      "MAX_ROWS": t.MAX_ROWS, "G": t.G, "W_BODY": t.W_BODY, "W_WHOLE": t.W_WHOLE,
                      "W_DATES": t.W_DATES, "B_TALL": t.B_TALL, "FP_DIM": t.FP_DIM,
                      "FP_POSITIONS": t.FP_POSITIONS, "TAPS": t.TAPS, "MAX_SUMS": t.MAX_SUMS, "NAMES_GAIN": t.NAMES_GAIN, "BESIDE": t.BESIDE, "TIE": t.TIE, "EXPLAINS": t.EXPLAINS, "FAR": t.FAR, "RUNNERS": t.RUNNERS, "SECOND": t.SECOND, "LAND_STEP": t.LAND_STEP, "LAT_FIRST": t.LAT_FIRST},
        },
        "chart": {
            "layers": layers(c, ["L1", "L2", "L3"]),
            "wOut": c.W_OUT, "bOut": c.B_OUT, "heads": c.HEADS, "alternatives": c.ALTERNATIVES, "placements": c.PLACEMENTS, "inputs": c.INPUTS,
        },
        "input": input_weights(),
        "limits": {k: getattr(limits, k) for k in dir(limits) if k.isupper()},
    }


def parity():
    cases = csv.DictReader(open(ROOT / "tests/visual/cases.tsv", encoding="utf-8"), delimiter="\t",
                           quoting=csv.QUOTE_NONE)
    out = []
    for c in cases:
        path = ROOT / "tests/visual/cases" / f"{c['case']}.csv"
        grid, info = pipeline.read_table(path)
        r = pipeline.recommend(grid, info)
        out.append({
            "case": c["case"], "csv": path.read_text(encoding="utf-8-sig"), "clean": grid, "input": info,
            "orientation": r["orientation"], "header": r["header"], "roles": r["roles"], "names": r["names"],
            "slots": [r["di"], r["si"], r["f1"], r["f2"]], "measures": r["measures"], "together": r["together"], "groups": r["groups"], "totals": r["totals"],
            "inputs": r["inputs"], "probs": r["probs"], "tokens": chart_net.decode(r["probs"]),
            # a table without a measure column has no chart yet: both languages must say so
            "spec": pipeline.full_spec(r) if r["measures"] else None,
            "alternatives": [[name, p, spec] for name, p, spec in pipeline.alternatives(r)] if r["measures"] else [],
        })
    return out


def dirty():
    """The judged tables of the input network: text, the clean rectangle, and what was decided."""
    return [dict(zip(("case", "text", "clean", "input"), (desc, text, *input_net.clean(text))))
            for desc, text, *_ in input_net.JUDGED_TABLES]


if __name__ == "__main__":
    (ROOT / "web/test/input.json").write_text(json.dumps(clean(dirty()), separators=(",", ":")))
    (ROOT / "web/src/net/weights.json").write_text(json.dumps(clean(weights()), separators=(",", ":")))
    (ROOT / "web/test/parity.json").write_text(json.dumps(clean(parity()), separators=(",", ":")))
    # Every visual case is a sample of the page: the list grows with the suite.
    cases = csv.DictReader(open(ROOT / "tests/visual/cases.tsv", encoding="utf-8"), delimiter="\t",
                           quoting=csv.QUOTE_NONE)
    samples = [{"name": c["case"].replace("_", " "),
                "why": ("Not right yet. The target: " if c["status"] == "xfail" else "") + c["why"],
                "text": (ROOT / "tests/visual/cases" / f"{c['case']}.csv").read_text(encoding="utf-8-sig")}
               for c in cases]
    (ROOT / "web/src/samples.json").write_text(json.dumps(samples, ensure_ascii=False, separators=(",", ":")))
    (ROOT / "web/src/net/outlines.json").write_text((ROOT / "python/outlines.json").read_text())
    print("wrote web/src/net/weights.json, web/src/samples.json, web/test/parity.json and web/test/input.json")
