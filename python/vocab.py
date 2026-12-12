"""The lexicon of the type network.

These lists become the rows of two embedding tables in type_net.py: a
word table (months and quarters) and a cell table (places). A word or a
cell that is not listed has an all-zero embedding.
"""

MONTHS = """jan feb mar apr may jun jul aug sep sept oct nov dec january february march april
june july august september october november december""".split()

QUARTERS = "q1 q2 q3 q4".split()

COUNTRIES = [c.strip() for c in """
afghanistan, albania, algeria, andorra, angola, argentina, armenia, australia, austria,
azerbaijan, bahamas, bahrain, bangladesh, barbados, belarus, belgium, belize, benin, bhutan,
bolivia, bosnia and herzegovina, botswana, brazil, brunei, bulgaria, burkina faso, burundi,
cambodia, cameroon, canada, cape verde, central african republic, chad, chile, china, colombia,
comoros, congo, costa rica, croatia, cuba, cyprus, czech republic, czechia, denmark, djibouti,
dominica, dominican republic, ecuador, egypt, el salvador, equatorial guinea, eritrea, estonia,
eswatini, ethiopia, fiji, finland, france, gabon, gambia, georgia, germany, ghana, greece,
grenada, guatemala, guinea, guinea-bissau, guyana, haiti, honduras, hong kong, hungary, iceland,
india, indonesia, iran, iraq, ireland, israel, italy, ivory coast, jamaica, japan, jordan,
kazakhstan, kenya, kiribati, kosovo, kuwait, kyrgyzstan, laos, latvia, lebanon, lesotho,
liberia, libya, liechtenstein, lithuania, luxembourg, madagascar, malawi, malaysia, maldives,
mali, malta, mauritania, mauritius, mexico, moldova, monaco, mongolia, montenegro, morocco,
mozambique, myanmar, namibia, nepal, netherlands, new zealand, nicaragua, niger, nigeria,
north korea, north macedonia, norway, oman, pakistan, palestine, panama, papua new guinea,
paraguay, peru, philippines, poland, portugal, puerto rico, qatar, romania, russia, rwanda,
saudi arabia, senegal, serbia, seychelles, sierra leone, singapore, slovakia, slovenia,
somalia, south africa, south korea, south sudan, spain, sri lanka, sudan, suriname, sweden,
switzerland, syria, taiwan, tajikistan, tanzania, thailand, togo, tonga, trinidad and tobago,
tunisia, turkey, turkmenistan, uganda, ukraine, united arab emirates, uae, united kingdom, uk,
great britain, united states, united states of america, usa, uruguay, uzbekistan, vanuatu,
venezuela, vietnam, yemen, zambia, zimbabwe
""".split(",")]

ISO2 = """ad ae af ag al am ao ar at au az ba bb bd be bf bg bh bi bj bn bo br bs bt bw by bz
ca cd cf cg ch ci cl cm cn co cr cu cv cy cz de dj dk dm do dz ec ee eg er es et fi fj fr ga
gb gd ge gh gm gn gq gr gt gw gy hk hn hr ht hu id ie il in iq ir is it jm jo jp ke kg kh ki
km kp kr kw kz la lb li lk lr ls lt lu lv ly ma mc md me mg mk ml mm mn mr mt mu mv mw mx my
mz na ne ng ni nl no np nz om pa pe pg ph pk pl pr ps pt py qa ro rs ru rw sa sc sd se sg si
sk sl sn so sr ss sv sy sz td tg th tj tm tn to tr tt tw tz ua ug us uy uz ve vn vu ye za zm
zw""".split()

US_STATES = [c.strip() for c in """
alabama, alaska, arizona, arkansas, california, colorado, connecticut, delaware, florida,
hawaii, idaho, illinois, indiana, iowa, kansas, kentucky, louisiana, maine, maryland,
massachusetts, michigan, minnesota, mississippi, missouri, montana, nebraska, nevada,
new hampshire, new jersey, new mexico, new york, north carolina, north dakota, ohio, oklahoma,
oregon, pennsylvania, rhode island, south carolina, south dakota, tennessee, texas, utah,
vermont, virginia, washington, west virginia, wisconsin, wyoming
""".split(",")]

# Three-letter country codes, and the postal abbreviations of the US states.
ISO3 = """are afg alb arm ago arg aut aus aze bih bgd bel bfa bgr bdi ben brn bol bra bhs btn bwa blr blz can
cod caf cog che civ chl cmr chn col cri cub cyp cze deu dji dnk dom dza ecu est egy eri esp eth fin
fji fra gab gbr geo gha gmb gin gnq grc gtm gnb guy hnd hrv hti hun idn irl isr ind irq irn isl ita
jam jor jpn ken kgz khm prk kor kwt kaz lao lbn lka lbr lso ltu lux lva lby mar mda mne mdg mkd mli
mmr mng mrt mwi mex mys moz nam ner nga nic nld nor npl nzl omn pan per png phl pak pol pri pse prt
pry qat rou srb rus rwa sau sdn swe svn svk sle sen som sur ssd slv syr swz tcd tgo tha tjk tkm tun
tur tto twn tza ukr uga usa ury uzb ven vnm vut yem zaf zmb zwe""".split()

STATE_CODES = """ak al ar az ca co ct de fl ga hi ia id il in ks ky la ma md me mi mn mo ms mt nc nd ne nh nj nm nv
ny oh ok or pa ri sc sd tn tx ut va vt wa wi wv wy""".split()

# Territories, small states and one country that the list above lacks, as statistics list them.
TERRITORIES = [c.strip() for c in """
macao, macau, bermuda, aruba, guam, french polynesia, cayman islands, faroe islands, gibraltar,
isle of man, american samoa, martinique, reunion, french guiana, mayotte, cook islands, niue,
tokelau, montserrat, anguilla, british virgin islands, united states virgin islands,
northern mariana islands, saint kitts and nevis, saint vincent and the grenadines,
sao tome and principe, micronesia, nauru, tuvalu, samoa, antigua and barbuda, saint lucia,
cabo verde, swaziland, guadeloupe, curacao, san marino, palau, marshall islands, timor-leste,
greenland, new caledonia, solomon islands, falkland islands, western sahara, antarctica, macedonia,
democratic republic of the congo
""".split(",")]

# Other spellings of a country, as the World Bank, the United Nations and the
# surveys write them, each with the name of the lexicon it stands for.
COUNTRY_SPELLINGS = {
    "lao pdr": "laos", "lao people's democratic republic": "laos", "kyrgyz republic": "kyrgyzstan",
    "syrian arab republic": "syria", "viet nam": "vietnam", "brunei darussalam": "brunei",
    "iran (islamic republic of)": "iran", "islamic republic of iran": "iran", "iran, islamic rep.": "iran",
    "republic of moldova": "moldova", "united republic of tanzania": "tanzania",
    "dr congo": "democratic republic of the congo",
    "congo (kinshasa)": "democratic republic of the congo", "congo, dem. rep.": "democratic republic of the congo",
    "congo (brazzaville)": "congo", "republic of the congo": "congo", "congo, rep.": "congo",
    "cote d'ivoire": "ivory coast", "côte d'ivoire": "ivory coast", "turkiye": "turkey", "türkiye": "turkey",
    "burma": "myanmar", "russian federation": "russia", "slovak republic": "slovakia",
    "the former yugoslav republic of macedonia": "north macedonia", "libyan arab jamahiriya": "libya",
    "taiwan province of china": "taiwan", "state of palestine": "palestine",
    "republic of korea": "south korea", "korea, rep.": "south korea",
    "democratic people's republic of korea": "north korea", "dem. people's rep. korea": "north korea",
    "korea, dem. people's rep.": "north korea", "egypt, arab rep.": "egypt", "venezuela, rb": "venezuela",
    "venezuela (bolivarian republic of)": "venezuela", "bolivia (plurinational state of)": "bolivia",
    "yemen, rep.": "yemen", "gambia, the": "gambia", "bahamas, the": "bahamas",
    "hong kong sar, china": "hong kong", "hong kong s.a.r. of china": "hong kong", "macao sar, china": "macao",
}

PLACE_NAMES = COUNTRIES + TERRITORIES + list(COUNTRY_SPELLINGS) + US_STATES     # read whatever their case
PLACE_CODES = [c.upper() for c in ISO2 + ISO3 + STATE_CODES if c not in PLACE_NAMES]   # read in capitals only: "ok", "in" and "no" are words
PLACES = PLACE_NAMES + PLACE_CODES

# What stands for "no value" in exports of databases, sheets and statistics tools.
NULLS = """null nil none na n/a nan #n/a #na #null! - -- --- ? . .. (null) <null> [null] \\n undefined""".split() + ["n.a.", "not available"]

# Currency symbols and codes: the only labels that may stand before a number.
# A letter or a word after a number that multiplies it, with the power of ten it stands for.
# Those in SURE have no other common meaning; m, b and t may be metres, bytes and tonnes.
MULTIPLIERS = {"k": 3, "thousand": 3, "m": 6, "mn": 6, "mio": 6, "million": 6, "b": 9, "bn": 9, "billion": 9,
               "t": 12, "tn": 12, "trillion": 12}
SURE_MULTIPLIERS = ["k", "thousand", "mn", "mio", "million", "bn", "billion", "tn", "trillion"]

CURRENCIES = """$ € £ ¥ ₹ ₽ ₩ ₺ ₴ ₪ ฿ us$ c$ a$ r$ kr zł kč ft lei chf usd eur gbp jpy cny rmb sek nok dkk pln czk
huf ron bgn cad aud nzd inr brl mxn rub try zar sgd hkd krw ils aed sar""".split()
