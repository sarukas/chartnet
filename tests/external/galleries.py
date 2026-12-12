"""Lists, for each data file of the Holtz galleries, the kinds of chart drawn from it.

    cd <directory that holds the four checkouts> && python3 -I <path>/galleries.py > usage.json

The directory holds data_to_viz, D3-graph-gallery, The-Python-Graph-Gallery and
R-graph-gallery, as cloned from github.com/holtzy. A chart is named after the
page that reads the file: the kind is taken from the name of the page."""
import collections
import glob
import json
import os
import re
import sys

KINDS=[("stacked-area|stackedarea|stacked_area|area-chart-stacked","stackedarea"),("stream","streamgraph"),("area","area"),("lollipop|cleveland|dumbbell","lollipop"),
 ("circular-bar|circular_bar|circular barplot|polar-bar|radial-bar","circularbarplot"),("stacked-bar|stacked_bar|stacked-and-percent|grouped-stacked","stackedbar"),("grouped-bar|grouped_bar","groupedbar"),
 ("barplot|bar-plot|bar-chart|barchart|barh|bars","barplot"),("histogram|histo","histogram"),("ridge|joyplot","ridgeline"),("density-2d|2d-density|density2d|hexbin|contour","density2d"),
 ("density|kde","density"),("violin","violin"),("boxplot|box-plot","boxplot"),("beeswarm|swarm|stripplot|strip-plot","beeswarm"),("bubble-map|bubblemap","bubblemap"),("bubble","bubble"),
 ("connected-scatter|connectedscatter","connectedscatter"),("correlogram|pairplot|scatterplot-matrix|pair-plot","correlogram"),("scatter","scatter"),("heatmap|heat-map|calendar","heatmap"),
 ("slope|bump","slope"),("line|time-serie|timeseries|sparkline","line"),("pie","pie"),("donut|doughnut","donut"),("treemap","treemap"),("circle-pack|circular-pack|circlepack","circularpacking"),
 ("sunburst","sunburst"),("dendrogram","dendrogram"),("sankey|alluvial","sankey"),("chord","chord"),("network","network"),("arc-diagram|arc_diagram","arc"),("venn","venn"),("wordcloud|word-cloud","wordcloud"),
 ("waffle","waffle"),("parallel","parallel"),("radar|spider","spider"),("choropleth|cartogram|map","map"),("table","table"),("waterfall","waterfall"),("funnel","funnel"),("candlestick","candlestick"),("3d|surface","3d")]


def kind(name):
    for pattern, k in KINDS:
        if re.search(pattern, name.lower()):
            return k
    return None


use = collections.defaultdict(lambda: collections.defaultdict(list))


def scan(files, label, namer):
    for f in files:
        text = open(f, errors="ignore").read()
        for m in set(re.findall(r"([\w\-.% ]+?\.(?:csv|tsv))\b", text)):
            use[os.path.basename(m).replace("%20", " ").strip()][kind(namer(f)) or "other"].append(label + ":" + namer(f))


scan(glob.glob("D3-graph-gallery/graph/*.html"), "d3", lambda f: os.path.basename(f)[:-5])
scan(glob.glob("The-Python-Graph-Gallery/content/posts/*/index.md"), "py", lambda f: f.split("/")[-2])
scan(glob.glob("R-graph-gallery/*.Rmd"), "r", lambda f: os.path.basename(f)[:-4])
have = {}
for d in ["data_to_viz/Example_dataset", "D3-graph-gallery/DATA", "The-Python-Graph-Gallery/static/data", "R-graph-gallery/DATA"]:
    for f in glob.glob(d + "/*.csv"):
        have.setdefault(os.path.basename(f), f)
json.dump({n: {"path": have[n], "charts": dict(use[n])} for n in sorted(have)}, sys.stdout, indent=1)
