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
         "united states": "united states of america", "usa": "united states of america",
         # other spellings of the lexicon (COUNTRY_SPELLINGS and TERRITORIES of python/vocab.py)
         "lao pdr": "laos", "lao people's democratic republic": "laos", "kyrgyz republic": "kyrgyzstan",
         "syrian arab republic": "syria", "viet nam": "vietnam", "brunei darussalam": "brunei",
         "iran (islamic republic of)": "iran", "islamic republic of iran": "iran", "iran, islamic rep.": "iran",
         "republic of moldova": "moldova", "united republic of tanzania": "tanzania",
         "democratic republic of the congo": "dem. rep. congo", "dr congo": "dem. rep. congo",
         "congo (kinshasa)": "dem. rep. congo", "congo, dem. rep.": "dem. rep. congo",
         "congo (brazzaville)": "congo", "republic of the congo": "congo", "congo, rep.": "congo",
         "cote d'ivoire": "côte d'ivoire", "turkiye": "turkey", "türkiye": "turkey", "burma": "myanmar",
         "russian federation": "russia", "slovak republic": "slovakia",
         "the former yugoslav republic of macedonia": "macedonia", "libyan arab jamahiriya": "libya",
         "taiwan province of china": "taiwan", "state of palestine": "palestine",
         "republic of korea": "south korea", "korea, rep.": "south korea",
         "democratic people's republic of korea": "north korea", "dem. people's rep. korea": "north korea",
         "korea, dem. people's rep.": "north korea", "egypt, arab rep.": "egypt", "venezuela, rb": "venezuela",
         "venezuela (bolivarian republic of)": "venezuela", "bolivia (plurinational state of)": "bolivia",
         "yemen, rep.": "yemen", "gambia, the": "gambia", "bahamas, the": "bahamas",
         "swaziland": "eswatini", "solomon islands": "solomon is.", "falkland islands": "falkland is.",
         "western sahara": "w. sahara"}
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
# two-letter code -> three-letter code of the same country
ISO3 = dict(pair.split(":") for pair in """
ae:are af:afg al:alb am:arm ao:ago ar:arg at:aut au:aus az:aze ba:bih bd:bgd be:bel bf:bfa bg:bgr bi:bdi bj:ben bn:brn
bo:bol br:bra bs:bhs bt:btn bw:bwa by:blr bz:blz ca:can cd:cod cf:caf cg:cog ch:che ci:civ cl:chl cm:cmr cn:chn co:col
cr:cri cu:cub cy:cyp cz:cze de:deu dj:dji dk:dnk do:dom dz:dza ec:ecu ee:est eg:egy er:eri es:esp et:eth fi:fin fj:fji
fr:fra ga:gab gb:gbr ge:geo gh:gha gm:gmb gn:gin gq:gnq gr:grc gt:gtm gw:gnb gy:guy hn:hnd hr:hrv ht:hti hu:hun id:idn
ie:irl il:isr in:ind iq:irq ir:irn is:isl it:ita jm:jam jo:jor jp:jpn ke:ken kg:kgz kh:khm kp:prk kr:kor kw:kwt kz:kaz
la:lao lb:lbn lk:lka lr:lbr ls:lso lt:ltu lu:lux lv:lva ly:lby ma:mar md:mda me:mne mg:mdg mk:mkd ml:mli mm:mmr mn:mng
mr:mrt mw:mwi mx:mex my:mys mz:moz na:nam ne:ner ng:nga ni:nic nl:nld no:nor np:npl nz:nzl om:omn pa:pan pe:per pg:png
ph:phl pk:pak pl:pol pr:pri ps:pse pt:prt py:pry qa:qat ro:rou rs:srb ru:rus rw:rwa sa:sau sd:sdn se:swe si:svn sk:svk
sl:sle sn:sen so:som sr:sur ss:ssd sv:slv sy:syr sz:swz td:tcd tg:tgo th:tha tj:tjk tm:tkm tn:tun tr:tur tt:tto tw:twn
tz:tza ua:ukr ug:uga us:usa uy:ury uz:uzb ve:ven vn:vnm vu:vut ye:yem za:zaf zm:zmb zw:zwe""".split())
# the postal abbreviation of each state
STATE_CODES = dict(pair.split(":") for pair in """
alabama:al, alaska:ak, arizona:az, arkansas:ar, california:ca, colorado:co, connecticut:ct, delaware:de, florida:fl,
georgia:ga, hawaii:hi, idaho:id, illinois:il, indiana:in, iowa:ia, kansas:ks, kentucky:ky, louisiana:la, maine:me,
maryland:md, massachusetts:ma, michigan:mi, minnesota:mn, mississippi:ms, missouri:mo, montana:mt, nebraska:ne,
nevada:nv, new hampshire:nh, new jersey:nj, new mexico:nm, new york:ny, north carolina:nc, north dakota:nd, ohio:oh,
oklahoma:ok, oregon:or, pennsylvania:pa, rhode island:ri, south carolina:sc, south dakota:sd, tennessee:tn, texas:tx,
utah:ut, vermont:vt, virginia:va, washington:wa, west virginia:wv, wisconsin:wi, wyoming:wy""".replace("\n", " ").strip().split(", "))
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
            names["world"][ISO3[code]] = by_name[to]
    states = [g for g in us["objects"]["states"]["geometries"] if g["properties"]["name"].lower() not in NOT_STATES]
    for g in states:
        names["us"][fold(g["properties"]["name"])] = g["id"]
        names["us"][STATE_CODES[g["properties"]["name"].lower()]] = g["id"]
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
