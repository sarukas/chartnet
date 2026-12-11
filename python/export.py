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
import limits
import pipeline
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


def layer(l):
    return {"W": l.W, "b": l.b, "names": l.names, "lookup": l.lookup}


def weights():
    t, c = type_net, chart_net
    type_layers = ["C1", "C2", "C3", "PURITY", "PURE", "HEAD1", "HEAD2", "ROWS2", "R1", "R2", "ORDER1", "MULTI",
                   "SLOT1", "REL1", "REL2", "REL3", "KEY", "CLOUD1", "CLOUD2"]
    filters = [[[int(pos), int(ch), float(w[pos, ch])] for pos, ch in zip(*np.nonzero(w))] for w in t.FILTERS]
    return {
        "type": {
            "layers": {name: layer(getattr(t, name)) for name in type_layers},
            "charEmb": t.CHAR_EMB, "filters": filters, "filterBias": t.FILTER_BIAS, "convPool": t.CONV_POOL,
            "fpChar": t.FP_CHAR, "fpPos": t.FP_POS, "fold": t.FOLD, "placeMemory": t.PLACE_MEMORY,
            "C4": t.C4, "roleW": t.ROLE_W, "orderW": t.ORDER_W, "orderB": t.ORDER_B,
            "channels": t.CHANNELS, "cellOut": t.CELL_OUT, "roles": t.ROLES, "orientation": t.ORIENTATION,
            "dateOrder": t.DATE_ORDER,
            "const": {"SHARP": t.SHARP, "POSITION": t.POSITION, "NONE_DIMENSION": t.NONE_DIMENSION,
                      "NONE_OTHER": t.NONE_OTHER, "NEXT_SHARP": t.NEXT_SHARP, "EVEN_K": t.EVEN_K,
                      "MAX_ROWS": t.MAX_ROWS, "G": t.G, "W_BODY": t.W_BODY, "W_WHOLE": t.W_WHOLE,
                      "W_DATES": t.W_DATES, "B_TALL": t.B_TALL, "FP_DIM": t.FP_DIM,
                      "FP_POSITIONS": t.FP_POSITIONS, "TAPS": t.TAPS},
        },
        "chart": {
            "layers": {name: layer(getattr(c, name)) for name in ["L1", "L2", "L3"]},
            "wOut": c.W_OUT, "bOut": c.B_OUT, "heads": c.HEADS, "alternatives": c.ALTERNATIVES, "inputs": c.INPUTS,
        },
        "limits": {k: getattr(limits, k) for k in dir(limits) if k.isupper()},
    }


def parity():
    cases = csv.DictReader(open(ROOT / "tests/visual/cases.tsv", encoding="utf-8"), delimiter="\t",
                           quoting=csv.QUOTE_NONE)
    out = []
    for c in cases:
        path = ROOT / "tests/visual/cases" / f"{c['case']}.csv"
        r = pipeline.recommend(pipeline.read_grid(path))
        out.append({
            "case": c["case"], "csv": path.read_text(encoding="utf-8-sig"),
            "orientation": r["orientation"], "header": r["header"], "roles": r["roles"], "names": r["names"],
            "slots": [r["di"], r["si"], r["f1"], r["f2"]], "measures": r["measures"],
            "inputs": r["inputs"], "probs": r["probs"], "tokens": chart_net.decode(r["probs"]),
            "spec": pipeline.full_spec(r),
            "alternatives": [[name, p, spec] for name, p, spec in pipeline.alternatives(r)],
        })
    return out


if __name__ == "__main__":
    (ROOT / "web/src/net/weights.json").write_text(json.dumps(clean(weights()), separators=(",", ":")))
    (ROOT / "web/test/parity.json").write_text(json.dumps(clean(parity()), separators=(",", ":")))
    print("wrote web/src/net/weights.json and web/test/parity.json")
