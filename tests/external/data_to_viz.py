"""Sets the decision tree of From Data to Viz beside what the networks decide.

    python3 tests/external/data_to_viz.py <ours.json> [<more>.json ...]

ours.json: for each data file, the output of run_one.py. A further file holds the
output for one file and is named after it (probly_long.csv.json).

The tree is copied by hand from the site: each leaf names a shape of data and the
charts that suit it. Each leaf here has the example file the site gives for it, or,
where the site gives none in its repository, a file of that shape named below."""
import json
import pathlib
import sys

from compare import WORDS, kinds, said, verdict

# leaf of the tree, the charts on it, the file of that shape
TREE = [
    ("Numeric: one variable", "histogram density", "1_OneNum.csv"),
    ("Numeric: two, not ordered, many points", "scatter density2d density violin", "2_TwoNum.csv"),
    ("Numeric: two, ordered", "line area connectedscatter", "3_TwoNumOrdered_comma.csv"),
    ("Numeric: two, ordered (cut by spaces)", "line area connectedscatter", "3_TwoNumOrdered.csv"),
    ("Numeric: three, not ordered", "bubble boxplot violin 3d", "4_ThreeNum.csv"),
    ("Numeric: several, ordered", "line area stackedarea streamgraph", "5_OneCatSevNumOrdered_wide.csv"),
    ("Numeric: several, not ordered", "heatmap correlogram dendrogram boxplot violin ridgeline pca", "6_SeveralNum.csv"),
    ("Categoric: independent lists", "venn", "14_SeveralIndepLists.csv"),
    ("One numeric, one categoric: one value per group", "barplot lollipop pie donut treemap circularpacking wordcloud waffle",
     "7_OneCatOneNum_header.csv"),
    ("One numeric, one categoric: several values per group", "boxplot violin ridgeline density histogram", "probly_long.csv"),
    ("One categoric, several numeric: no order", "scatter density2d boxplot violin correlogram pca", "iris.csv"),
    ("One categoric, several numeric: one is ordered", "line area stackedarea streamgraph connectedscatter", "5_OneCatSevNumOrdered.csv"),
    ("One categoric, several numeric: one value per group", "groupedbar stackedbar lollipop heatmap scatter parallel spider sankey",
     "weather.csv"),
    ("Several categoric, one numeric: subgroups, one value each", "groupedbar stackedbar lollipop heatmap scatter parallel spider sankey",
     "9_OneNumSevCatSubgroupOneObs.csv"),
    ("Several categoric, one numeric: subgroups, several values each", "boxplot violin", "10_OneNumSevCatSubgroupsSevObs.csv"),
    ("Several categoric, one numeric: nested, one value each", "barplot treemap sunburst circularpacking dendrogram",
     "11_SevCatOneNumNestedOneObsPerGroup.csv"),
    ("Adjacency: one row for each pair", "heatmap network chord arc sankey", "13_AdjacencyDirectedWeighted_long.csv"),
    ("Adjacency: square matrix", "heatmap network chord arc sankey", "13_AdjacencyUndirecterWeighted.csv"),
    ("Adjacency: square matrix (cut by spaces)", "heatmap network chord arc sankey", "13_AdjacencyDirectedWeighted.csv"),
    ("Time: one series", "line area barplot lollipop boxplot violin ridgeline", "3_TwoNumOrdered_comma.csv"),
    ("Time: several series", "line stackedarea streamgraph heatmap boxplot violin ridgeline", "5_OneCatSevNumOrdered.csv"),
    ("Map: places", "hexbinmap map", "17_ListGPSCoordinates.csv"),
    ("Map: places with a value", "bubblemap", "18_ListGPSCoordinatesWithValue.csv"),
    ("Map: connections", "connection map", "19_MapConnection.csv"),
]

ours = json.load(open(sys.argv[1]))
for extra in sys.argv[2:]:
    ours[pathlib.Path(extra).name.removesuffix(".json")] = json.load(open(extra))

tally = dict.fromkeys(WORDS, 0)
print("| Leaf of their tree | Their charts | File | Ours | Our alternatives | Verdict |\n| --- | --- | --- | --- | --- | --- |")
for leaf, charts, name in TREE:
    r = ours.get(name, {"error": "not run"})
    v = verdict(r, set(charts.split()))
    tally[v] += 1
    mine = "-" if v in ("failed", "unread") else said(r)
    others = "-" if v in ("failed", "unread") else ", ".join(r["placements"].get(a, a) for a in r["alternatives"] if a != "table") or "-"
    print(f"| {leaf} | {charts.replace(' ', ', ')} | `{name}` | {mine} | {others} | {WORDS[v]} |")
print()
print(json.dumps({k: n for k, n in tally.items() if n}))
