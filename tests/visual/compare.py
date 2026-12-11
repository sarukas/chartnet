"""Draws a gallery case next to the chart the Vega-Lite gallery makes of
the same dataset: ours on the left, from our sample; the original on the
right, from the full dataset. Writes out/compare/<case>.png.

    git clone --depth 1 https://github.com/vega/vega-lite
    git clone --depth 1 https://github.com/vega/vega-datasets
    python3 tests/visual/compare.py vega-lite/examples/specs vega-datasets/data [case ...]
"""
import csv
import io
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent.parent / "python"))

import vl_convert as vlc  # noqa: E402
from PIL import Image, ImageDraw  # noqa: E402
from pipeline import full_spec, read_table, recommend  # noqa: E402

# The gallery example that each case is judged against.
ORIGINAL = {
    "gallery_stocks": "line_color",
    "gallery_seattle_weather": "repeat_line_weather",
    "gallery_weather_types": "stacked_bar_weather",
    "gallery_cars": "point_bubble",
    "gallery_penguins": "point_color_with_shape",
    "gallery_population": "stacked_bar_population",
    "gallery_barley": "trellis_barley",
    "gallery_airports": "geo_layer",
    "gallery_movie_ratings": "histogram",
    "gallery_unemployment": "stacked_area",
    "gallery_gapminder_health_income": "circle_bubble_health_income",
    "gallery_wheat": "wheat_wages",
}


def inline(spec, data):
    """Replaces every data url by the rows of the file, so that the spec renders offline."""
    if isinstance(spec, dict):
        d = spec.get("data")
        if isinstance(d, dict) and "url" in d:
            path = data / Path(d.pop("url")).name
            text = path.read_text(encoding="utf-8")
            if path.suffix == ".json":
                d["values"] = json.loads(text)
            else:
                d["values"] = text
                d["format"] = {"type": path.suffix[1:], **d.get("format", {})}
        for v in spec.values():
            inline(v, data)
    elif isinstance(spec, list):
        for v in spec:
            inline(v, data)
    return spec


def main(specs, data, wanted):
    out = HERE / "out" / "compare"
    out.mkdir(parents=True, exist_ok=True)
    for case in wanted or ORIGINAL:
        r = recommend(*read_table(HERE / "cases" / f"{case}.csv"))
        ours = Image.open(io.BytesIO(vlc.vegalite_to_png(full_spec(r), scale=2)))
        original = json.loads((Path(specs) / f"{ORIGINAL[case]}.vl.json").read_text(encoding="utf-8"))
        theirs = Image.open(io.BytesIO(vlc.vegalite_to_png(inline(original, Path(data)), scale=2)))
        gap, head = 60, 70
        sheet = Image.new("RGB", (ours.width + theirs.width + 3 * gap, max(ours.height, theirs.height) + head + gap), "white")
        draw = ImageDraw.Draw(sheet)
        draw.text((gap, 20), f"chartnet: {case}", fill="black", font_size=28)
        draw.text((ours.width + 2 * gap, 20), f"Vega-Lite gallery: {ORIGINAL[case]}", fill="black", font_size=28)
        sheet.paste(ours, (gap, head))
        sheet.paste(theirs, (ours.width + 2 * gap, head))
        sheet.thumbnail((3000, 3000))
        sheet.save(out / f"{case}.png", optimize=True)
        print(out / f"{case}.png")


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2], sys.argv[3:])
