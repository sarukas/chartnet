"""Builds python/outlines.json: the outlines the maps are drawn from.

    python3 -I tools/outlines.py <world-atlas/countries-110m.json> <us-atlas/states-10m.json> python/outlines.json

The two inputs are the files of the npm packages world-atlas and us-atlas
(see python/outlines.LICENSE.txt). The output holds, for the world and for
the United States: the outlines, with nothing but an id on each; the box
around each outline; and the id that each name of the lexicon stands for.
The names are the lexicon's own (python/vocab.py is repeated here so that
this script reads nothing but its arguments), folded to their letters."""
import json
import sys

# lexicon name -> name in world-atlas, where they differ
ALIAS = {"bosnia and herzegovina": "bosnia and herz.", "central african republic": "central african rep.",
         "czech republic": "czechia", "dominican republic": "dominican rep.", "equatorial guinea": "eq. guinea",
         "ivory coast": "côte d'ivoire", "north macedonia": "macedonia", "south sudan": "s. sudan",
         "uae": "united arab emirates", "uk": "united kingdom", "great britain": "united kingdom",
         "united states": "united states of america", "usa": "united states of america"}
ISO2 = {"ae": "united arab emirates", "af": "afghanistan", "al": "albania", "am": "armenia", "ao": "angola", "ar": "argentina",
        "at": "austria", "au": "australia", "az": "azerbaijan", "ba": "bosnia and herz.", "bd": "bangladesh", "be": "belgium",
        "bf": "burkina faso", "bg": "bulgaria", "bi": "burundi", "bj": "benin", "bn": "brunei", "bo": "bolivia", "br": "brazil",
        "bs": "bahamas", "bt": "bhutan", "bw": "botswana", "by": "belarus", "bz": "belize", "ca": "canada",
        "cd": "dem. rep. congo", "cf": "central african rep.", "cg": "congo", "ch": "switzerland", "ci": "côte d'ivoire",
        "cl": "chile", "cm": "cameroon", "cn": "china", "co": "colombia", "cr": "costa rica", "cu": "cuba", "cy": "cyprus",
        "cz": "czechia", "de": "germany", "dj": "djibouti", "dk": "denmark", "do": "dominican rep.", "dz": "algeria",
        "ec": "ecuador", "ee": "estonia", "eg": "egypt", "er": "eritrea", "es": "spain", "et": "ethiopia", "fi": "finland",
        "fj": "fiji", "fr": "france", "ga": "gabon", "gb": "united kingdom", "ge": "georgia", "gh": "ghana", "gm": "gambia",
        "gn": "guinea", "gq": "eq. guinea", "gr": "greece", "gt": "guatemala", "gw": "guinea-bissau", "gy": "guyana",
        "hn": "honduras", "hr": "croatia", "ht": "haiti", "hu": "hungary", "id": "indonesia", "ie": "ireland", "il": "israel",
        "in": "india", "iq": "iraq", "ir": "iran", "is": "iceland", "it": "italy", "jm": "jamaica", "jo": "jordan",
        "jp": "japan", "ke": "kenya", "kg": "kyrgyzstan", "kh": "cambodia", "kp": "north korea", "kr": "south korea",
        "kw": "kuwait", "kz": "kazakhstan", "la": "laos", "lb": "lebanon", "lk": "sri lanka", "lr": "liberia",
        "ls": "lesotho", "lt": "lithuania", "lu": "luxembourg", "lv": "latvia", "ly": "libya", "ma": "morocco",
        "md": "moldova", "me": "montenegro", "mg": "madagascar", "mk": "macedonia", "ml": "mali", "mm": "myanmar",
        "mn": "mongolia", "mr": "mauritania", "mw": "malawi", "mx": "mexico", "my": "malaysia", "mz": "mozambique",
        "na": "namibia", "ne": "niger", "ng": "nigeria", "ni": "nicaragua", "nl": "netherlands", "no": "norway",
        "np": "nepal", "nz": "new zealand", "om": "oman", "pa": "panama", "pe": "peru", "pg": "papua new guinea",
        "ph": "philippines", "pk": "pakistan", "pl": "poland", "pr": "puerto rico", "ps": "palestine", "pt": "portugal",
        "py": "paraguay", "qa": "qatar", "ro": "romania", "rs": "serbia", "ru": "russia", "rw": "rwanda",
        "sa": "saudi arabia", "sd": "sudan", "se": "sweden", "si": "slovenia", "sk": "slovakia", "sl": "sierra leone",
        "sn": "senegal", "so": "somalia", "sr": "suriname", "ss": "s. sudan", "sv": "el salvador", "sy": "syria",
        "sz": "eswatini", "td": "chad", "tg": "togo", "th": "thailand", "tj": "tajikistan", "tm": "turkmenistan",
        "tn": "tunisia", "tr": "turkey", "tt": "trinidad and tobago", "tw": "taiwan", "tz": "tanzania", "ua": "ukraine",
        "ug": "uganda", "us": "united states of america", "uy": "uruguay", "uz": "uzbekistan", "ve": "venezuela",
        "vn": "vietnam", "vu": "vanuatu", "ye": "yemen", "za": "south africa", "zm": "zambia", "zw": "zimbabwe"}
NOT_STATES = {"district of columbia", "american samoa", "guam", "commonwealth of the northern mariana islands",
              "puerto rico", "united states virgin islands"}


def fold(text):
    return "".join(ch for ch in text.lower() if ch.isalpha())


def boxes(topology, name):
    """The box around each outline, [west, south, east, north] in degrees, by id."""
    (sx, sy), (tx, ty) = topology["transform"]["scale"], topology["transform"]["translate"]
    arcs = []
    for arc in topology["arcs"]:
        x = y = 0
        xs, ys = [], []
        for dx, dy in arc:
            x, y = x + dx, y + dy
            xs.append(x * sx + tx), ys.append(y * sy + ty)
        arcs.append((min(xs), min(ys), max(xs), max(ys)))
    flat = lambda a: [i for part in a for i in flat(part)] if isinstance(a, list) else [a]
    box = lambda part: [f(arcs[i if i >= 0 else ~i][k] for i in flat(part)) for k, f in ((0, min), (1, min), (2, max), (3, max))]
    out = {}
    for g in topology["objects"][name]["geometries"]:
        # A country is boxed by its largest part: France without Guiana, Norway without Svalbard.
        parts = g.get("arcs", []) if g["type"] == "MultiPolygon" else [g.get("arcs", [])]
        largest = max((box(part) for part in parts), key=lambda b: (b[2] - b[0]) * (b[3] - b[1]))
        out[g["id"]] = [round(v, 2) for v in largest]
    return out


def main(world_path, us_path, target):
    world, us = json.load(open(world_path)), json.load(open(us_path))
    names = {"world": {}, "us": {}}
    countries = world["objects"]["countries"]["geometries"]
    for i, g in enumerate(countries):
        g["id"] = g.get("id") or f"x{i}"                     # three outlines have no number
    by_name = {g["properties"]["name"].lower(): g["id"] for g in countries}
    for name, i in by_name.items():
        names["world"][fold(name)] = i
    for name, to in ALIAS.items():
        names["world"][fold(name)] = by_name[to]
    for code, to in ISO2.items():
        if to in by_name:
            names["world"][code] = by_name[to]
    states = [g for g in us["objects"]["states"]["geometries"] if g["properties"]["name"].lower() not in NOT_STATES]
    for g in states:
        names["us"][fold(g["properties"]["name"])] = g["id"]
    us["objects"] = {"states": {"type": "GeometryCollection", "geometries": states}}
    world["objects"] = {"countries": world["objects"]["countries"]}
    for topology, name in ((world, "countries"), (us, "states")):
        for g in topology["objects"][name]["geometries"]:
            g.pop("properties", None)
    out = {"world": {"outlines": world, "feature": "countries", "boxes": boxes(world, "countries"), "names": names["world"]},
           "us": {"outlines": us, "feature": "states", "boxes": boxes(us, "states"), "names": names["us"]}}
    json.dump(out, open(target, "w"), separators=(",", ":"), ensure_ascii=False)
    print({k: (len(v["names"]), len(v["boxes"])) for k, v in out.items()})


if __name__ == "__main__":
    main(*sys.argv[1:4])
