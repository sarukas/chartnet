# Against charts that other people drew

The judged cases and the visual suite were written here, most of them to
trap the networks. This directory holds a test that was not: the data
files of four sites by Yan Holtz, run through the networks as they stand,
and set beside what those sites draw from the same files.

- [The Python Graph Gallery](https://python-graph-gallery.com),
  [the R Graph Gallery](https://r-graph-gallery.com) and
  [the D3 Graph Gallery](https://d3-graph-gallery.com): hundreds of
  charts, each with its code and the CSV it reads.
- [From Data to Viz](https://www.data-to-viz.com): a decision tree from
  the shape of the data to the charts that suit it, with an example file
  for most leaves.

The galleries answer "does our chart match one a person chose for this
file". The tree answers a different question: where do two ways of
deciding agree, and where do they part.

Nothing of the sites is kept in this repository: the scripts read
checkouts that lie elsewhere, and only the tables of results are
committed, in [`results/`](results/).

## Run

```
git clone --depth 1 https://github.com/holtzy/data_to_viz            # and D3-graph-gallery,
                                                                     # The-Python-Graph-Gallery, R-graph-gallery
python3 -I tests/external/galleries.py > usage.json                  # from the directory of the checkouts
python3 tests/external/run_all.py usage.json ours.json cut/          # about 40 minutes for 124 files
python3 tests/external/compare.py usage.json ours.json               # the galleries
python3 tests/external/data_to_viz.py ours.json                      # the tree
```

`galleries.py` finds which page reads which file and takes the kind of
chart from the name of the page. `run_one.py` runs the networks on one
file; a file over 3,000 rows is cut to its first 3,000. `compare.py`
puts our chart into the words of the galleries (bars with a colour are a
grouped or stacked barplot, a point per row with a size is a bubble
plot) and gives each file a verdict. The mapping is by keyword, so each
"differs" below was also looked at by hand.

## The galleries

124 files, none failed. 84 of them are read by at least one gallery page.

| Verdict | Files | Meaning |
| --- | --- | --- |
| same | 23 | our recommendation is a kind of chart that a gallery draws from the file |
| theirs is our alternative | 8 | the gallery's kind is among the alternatives we offer |
| differs | 16 | we can draw their kind, and neither recommend nor offer it |
| no such chart here | 32 | every chart drawn there is of a kind the networks have no token for |
| file not read | 5 | the reader left the file as one column (7 files in all; 2 are drawn by no page) |

Where a comparison is possible, 47 files, the recommendation matches on
23 and the gallery's chart is the recommendation or an alternative on 31.
That is a lower bound on agreement of a loose kind: a gallery page shows
how to draw one kind of chart and picks a file for it, and often uses two
columns of a file that has ten. It was not asked what suits the table.

### What the differences are

Looked at one by one, the 16 fall into three groups.

**Faults of ours (7).**

| File | Theirs | Ours | What goes wrong |
| --- | --- | --- | --- |
| `data_doubleHist.csv` | two histograms | a bar of the mean per group | 1,000 values for each of 2 groups are averaged into 2 bars. A histogram per group is within the tokens we have (bins and a colour) and is never chosen |
| `footprint.csv` | scatter | bars of 5 measures per country | a row per country and 8 numbers is "the rows are things", as with the cars, and should be points |
| `mtcars.csv` | heatmap | bars of 11 measures per model | the same shape; 11 measures on bars show little |
| `trentino_temperature.csv` | heatmap of day by hour, boxplot | a line over the date in 24 panels, one per hour | date and hour are two parts of one moment, and are read as a date and a dimension |
| `data_connectedscatter.csv` | lines | bars by `time` | `time` runs 1 to 10; ten evenly spaced values are read as labels, not as an order |
| `US-presidents.csv` | a segment from start to end | bars of start and end year | no range mark (the same gap as the monarchs of the Vega-Lite gallery) |
| `japan-population.csv` | area | line | a single series over time offers dots as the alternative and not the area |

**A different and defensible reading (6).** `corruption.csv` holds
countries over years; the gallery draws one measure against the other,
we draw the measures over the years, a line per region.
`disaster-events.csv` is stacked there and a panel per kind of disaster
here; its kinds include "All disasters", which would be stacked on its
own parts. `heatmap_data_norm.csv` is a heatmap of region
by year there and a line per region here. `resume.csv` and
`data_cleveland.csv` are bars or a dot plot there and a scatter of the
two numbers here. `fiscal_sponsor_directory.csv` is drawn from columns
we do not pick.

**The same chart under another name (2), and one that depends on taste.**
`insee_salaries.csv` is a histogram that arrives already binned: our bars
by salary range are that histogram. `data_for_density2d.csv` is a density
of the two numbers that we draw as points. `usa-salary.csv`, a salary for
each of 51 states, is a histogram there and a bar per state here.

Three more faults sit under other verdicts:

- `heatmap_data.csv` (a value from 6 to 99 for each of 10 by 10
  combinations): the value column is read as a dimension and counted. The
  heatmap is offered as an alternative, of the wrong thing.
- `tennis-best-players.csv`: of five columns of titles won, two are read
  as dimensions. Small whole numbers that repeat look like codes.
- `13_AdjacencyUndirecterWeighted.csv`: a square matrix of distances
  between 28 cities is drawn as bars of 28 measures. Nothing reads that
  the column titles repeat the row names.

And the reader: five files cut by spaces (R's `write.table`), and two
whose header is one cell shorter than the rows (R's row names), stay one
column. The delimiter head knows comma, semicolon, tab and pipe.

### What cannot be drawn here

32 files are only drawn as charts for which there is no token. By
family, in files: maps 11 (choropleth, bubble map, connection map),
distributions 8 (ridgeline, violin, 2D density, beeswarm), hierarchies 4
(treemap), flows 3 (sankey, arc), waffle 2, and one each of circular
barplot, streamgraph, correlogram and a 3D surface. In most of
these we draw bars or points that are true to the table and say less.

### All files drawn by a gallery

| File | Drawn in the galleries | Ours | Verdict |
| --- | --- | --- | --- |
| `10_OneNumSevCatSubgroupsSevObs.csv` | violin | bars of mean total_bill, tip by size, colour sex, panels day, and smoker | no such chart here |
| `13_AdjacencyDirectedWeighted.csv` | chord | one column | file not read |
| `13_AdjacencyUndirectedUnweighted.csv` | - | one column | file not read |
| `14_SeveralIndepLists.csv` | venn | one column | file not read |
| `17_ListGPSCoordinates.csv` | density2d | one column | file not read |
| `18_ListGPSCoordinatesWithValue.csv` | - | one column | file not read |
| `1_OneNum.csv` | density, histogram | histogram of count number of rows by price | same |
| `2_TwoNum.csv` | scatter | points of SalePrice by GrLivArea | same |
| `3_TwoNumOrdered.csv` | area, line, scatter | one column | file not read |
| `3_TwoNumOrdered_comma.csv` | area, line | line of value by date | same |
| `4_ThreeNum.csv` | bubble | points of lifeExp, pop, gdpPercap by country, panels continent | same |
| `5_OneCatSevNumOrdered.csv` | area, connectedscatter, line, stackedarea | line of n, prop by year, colour name | same |
| `5_OneCatSevNumOrdered_wide.csv` | stackedarea, streamgraph | line of Amanda, Ashley, Betty… by year | theirs is our alternative |
| `7_OneCatOneNum.csv` | beeswarm, circularbarplot | bars of Value by Country | no such chart here |
| `7_OneCatOneNum_header.csv` | barplot, lollipop | bars of Value by Country | same |
| `State_mariage_rate.csv` | density2d | bars of y_2015, y_2014, y_2013… by state | no such chart here |
| `TweetSurfData.csv` | map | points of homelon, homelat by n, colour homecontinent | no such chart here |
| `US-presidents.csv` | line | bars of Start_Year, End_Year by president, panels prez_party | differs |
| `WHRreport2024.csv` | map | bars of Ladder score, upperwhisker, lowerwhisker… by Country name | no such chart here |
| `america-vote.csv` | stackedarea | line of pct by year, colour party, panels state | theirs is our alternative |
| `artist_data.csv` | treemap | bars of id by name, panels gender | no such chart here |
| `artwork.csv` | treemap | points of id, artistId, year… by accession_number, colour artistRole, panels creditLine | no such chart here |
| `asia.csv` | map | points of Total Population, Surface Area (sq. km) by Country | no such chart here |
| `barplot_change_data.csv` | barplot, lollipop | bars of var1, var2 by group | same |
| `belgium-unemployment.csv` | barplot | bars of Werkloosheidsgraad by Gemeente | same |
| `bike.csv` | line | line of season, holiday, workingday… by datetime | same |
| `cancer_rate.csv` | map | bars of Cancer by Country | no such chart here |
| `co2PerCapita.csv` | map | line of Total, Coal, Oil… by Year, panels Country | no such chart here |
| `connectedscatter.csv` | connectedscatter | line of value by date | theirs is our alternative |
| `connections.csv` | arc | points of from, weights, position by to | no such chart here |
| `corruption.csv` | scatter | line of mean cpi, hdi by year, colour region | differs |
| `data-CO2.csv` | bubble | points of &nbsp;, &nbsp;.1, Gain… by ISO3, colour Color, panels Categoryy | same |
| `dataConsumerConfidence.csv` | line | line of France, Germany, Italy… by Time | same |
| `data_IC.csv` | line | line of y, CI_left, CI_right by x | same |
| `data_cleveland.csv` | lollipop | points of value1, value2 by group | differs |
| `data_connectedscatter.csv` | connectedscatter, line | bars of valueA, valueB, valueC by time | differs |
| `data_connectionmap.csv` | map | bars of mean long2, lat1, lat2 by long1 | no such chart here |
| `data_correlogram.csv` | correlogram | bars of mpg, cyl, disp… by column 1 | no such chart here |
| `data_doubleHist.csv` | density, histogram | bars of mean value by type | differs |
| `data_for_density2d.csv` | density2d, histogram | points of y by x | differs |
| `data_gpsLocSurfer.csv` | bubblemap | points of homelon, n by homelat, colour homecontinent | no such chart here |
| `data_hierarchy_1level.csv` | treemap | bars of value by name | no such chart here |
| `data_on_french_states.csv` | map | one column | file not read |
| `data_stacked.csv` | barplot | bars of Nitrogen, normal, stress by group | same |
| `data_stackedXL.csv` | barplot | bars of A, B, C… by group | same |
| `democrats-and-republicans.csv` | line | line of advantage by year | same |
| `df_plot.csv` | ridgeline | points of mean_price, mean_beds by post_id, panels beds | no such chart here |
| `disaster-events.csv` | stackedarea | line of Disasters by Year, panels Entity | differs |
| `earthquakes.csv` | bubblemap, map | points of Latitude, Longitude, year by Time (utc), colour Mode | no such chart here |
| `eclipse_annular_2023.csv` | scatter | points of lat, lon by name, colour state | same |
| `eclipse_total_2024.csv` | scatter | points of lat, lon by name, panels state | same |
| `erasmus.csv` | barplot | line of participants_x, participants_y, receiving_all… by academic_year, panels sending_country_code | theirs is our alternative |
| `fiscal_sponsor_directory.csv` | barplot | line of mean n_sponsored by year_501c3 | differs |
| `footprint.csv` | scatter | bars of lifexp, gdpCapita, populationMillions… by country, panels region | differs |
| `gapminderData.csv` | bubble, histogram, line, scatter | line of mean pop, lifeExp, gdpPercap by year, colour continent | same |
| `heatmap_data.csv` | heatmap | histogram of count number of rows by value, colour variable, panels group | theirs is our alternative |
| `heatmap_data_norm.csv` | heatmap | line of Île-de-France, Hauts-de-France, Auvergne-Rhône-Alpes… by libelle_region | differs |
| `hike_data.csv` | circularbarplot | points of gain, highpoint, rating by name | no such chart here |
| `insee_salaries.csv` | histogram | bars of people by range | differs |
| `iris.csv` | boxplot, correlogram, density, histogram, line, parallel, scatter, violin | points of Sepal_Width, Petal_Length, Petal_Width by Sepal_Length, colour Species | same |
| `japan-population.csv` | area | line of pop_var by date | differs |
| `london_recycling.csv` | waffle | points of household_waste_recycled_green_perc, household_waste_not_recycled_perc_est by Display_name | no such chart here |
| `madeUp.csv` | map | points of Y.Axis, randVals by X.Axis | no such chart here |
| `mtcars.csv` | dendrogram, heatmap | bars of mpg, cyl, disp… by model | differs |
| `mutant_moneyball.csv` | streamgraph | bars of column 2, column 3, column 4… by column 1 | no such chart here |
| `pop_US.csv` | density2d | bars of pop by state | no such chart here |
| `rent.csv` | ridgeline | points of price, address, lat… by descr, colour nhood, panels room_in_apt, and county | no such chart here |
| `rent_title_words.csv` | ridgeline | line of mean price, beds by year | no such chart here |
| `resume.csv` | barplot | points of mean_rec, receiving_all, mean_send by country_name | differs |
| `rolling_stone.csv` | lollipop | bars of rank_2003, rank_2012, differential… by album, colour type, panels years_between | theirs is our alternative |
| `selling_sunset.csv` | scatter | points of x, y by name | same |
| `share-cereals.csv` | waffle | bars of percent by lab, colour type | no such chart here |
| `simple-treemap.csv` | treemap | bars of value by name, panels parent | no such chart here |
| `space_objects.csv` | line | line of mean num_objects by Year | same |
| `sqa_data.csv` | violin | bars of mean dist by name | no such chart here |
| `stacked_barplot_negative_values.csv` | stackedbar | bars of groupA, groupB, groupC… by x | same |
| `storms.csv` | line | line of n by year, colour status | same |
| `summer_movie_genres.csv` | sankey | bars of count number of rows by genres | no such chart here |
| `summer_movies.csv` | sankey | bars of num_votes by tconst, panels title_type | no such chart here |
| `temperature-variation.csv` | lollipop | line of Change, Lowess(5) by Year | theirs is our alternative |
| `tennis-best-players.csv` | table | bars of australian_open, wimbledon, titles by player, panels region | theirs is our alternative |
| `trentino_temperature.csv` | boxplot, heatmap | line of temp, flag by date, panels hour | differs |
| `unemployment-x.csv` | map | bars of id by county, panels state | no such chart here |
| `usa-salary.csv` | histogram | bars of salary by state | differs |
| `volcano.csv` | 3d | line of mean V2, V3, V4… by V1 | no such chart here |
| `world_population.csv` | map | points of pop, column 4 by name | no such chart here |

The 38 files that no page reads are in [`results/galleries.md`](results/galleries.md).

## From Data to Viz

The tree asks the reader what the columns are (numeric, categoric, both,
time, a map, a network) and then one or two questions about their shape.
Each leaf is a set of charts, without an order. The table sets each leaf
that has an example file beside what the networks make of that file. Two
leaves have no file in the repository of the site: for "several values
per group" the page reads a table of 46 answers for each of 17 phrases
from another repository, used here in its long form, and for "one
categoric, several numeric, no order" the table is `iris.csv` of the D3
gallery.

| Leaf of their tree | Their charts | File | Ours | Our alternatives | Verdict |
| --- | --- | --- | --- | --- | --- |
| Numeric: one variable | histogram, density | `1_OneNum.csv` | histogram of count number of rows by price | dots | same |
| Numeric: two, not ordered, many points | scatter, density2d, density, violin | `2_TwoNum.csv` | points of SalePrice by GrLivArea | - | same |
| Numeric: two, ordered | line, area, connectedscatter | `3_TwoNumOrdered_comma.csv` | line of value by date | dots | same |
| Numeric: two, ordered (cut by spaces) | line, area, connectedscatter | `3_TwoNumOrdered.csv` | - | - | file not read |
| Numeric: three, not ordered | bubble, boxplot, violin, 3d | `4_ThreeNum.csv` | points of lifeExp, pop, gdpPercap by country, panels continent | - | same |
| Numeric: several, ordered | line, area, stackedarea, streamgraph | `5_OneCatSevNumOrdered_wide.csv` | line of Amanda, Ashley, Betty… by year | dots, area, heatmap, grid | same |
| Numeric: several, not ordered | heatmap, correlogram, dendrogram, boxplot, violin, ridgeline, pca | `6_SeveralNum.csv` | bars of mpg, cyl, disp… by column 1 | dots, stacked | differs |
| Categoric: independent lists | venn | `14_SeveralIndepLists.csv` | - | - | file not read |
| One numeric, one categoric: one value per group | barplot, lollipop, pie, donut, treemap, circularpacking, wordcloud, waffle | `7_OneCatOneNum_header.csv` | bars of Value by Country | dots | same |
| One numeric, one categoric: several values per group | boxplot, violin, ridgeline, density, histogram | `probly_long.csv` | bars of mean value by text | dots | differs |
| One categoric, several numeric: no order | scatter, density2d, boxplot, violin, correlogram, pca | `iris.csv` | points of Sepal_Width, Petal_Length, Petal_Width by Sepal_Length, colour Species | bubble | same |
| One categoric, several numeric: one is ordered | line, area, stackedarea, streamgraph, connectedscatter | `5_OneCatSevNumOrdered.csv` | line of n, prop by year, colour name | dots, area, scatter | same |
| One categoric, several numeric: one value per group | groupedbar, stackedbar, lollipop, heatmap, scatter, parallel, spider, sankey | `weather.csv` | bars of JAN, FEB, MAR… by Country | dots | theirs is our alternative |
| Several categoric, one numeric: subgroups, one value each | groupedbar, stackedbar, lollipop, heatmap, scatter, parallel, spider, sankey | `9_OneNumSevCatSubgroupOneObs.csv` | line of Value by TIME, panels Country | Country on the axis, dots, columns | theirs is our alternative |
| Several categoric, one numeric: subgroups, several values each | boxplot, violin | `10_OneNumSevCatSubgroupsSevObs.csv` | bars of mean total_bill, tip by size, colour sex, panels day, and smoker | smoker as the colour, dots, day as the colour, sex on the axis, smoker on the axis, time on the axis, scatter | no such chart here |
| Several categoric, one numeric: nested, one value each | barplot, treemap, sunburst, circularpacking, dendrogram | `11_SevCatOneNumNestedOneObsPerGroup.csv` | bars of mean value by subregion, panels region | region as the colour, key on the axis, dots, region on the axis | same |
| Adjacency: one row for each pair | heatmap, network, chord, arc, sankey | `13_AdjacencyDirectedWeighted_long.csv` | bars of value by from, colour to | to on the axis, dots, stacked, heatmap, grid | theirs is our alternative |
| Adjacency: square matrix | heatmap, network, chord, arc, sankey | `13_AdjacencyUndirecterWeighted.csv` | bars of Berlin, Buenos Aires, Cairo… by Cities | dots | differs |
| Adjacency: square matrix (cut by spaces) | heatmap, network, chord, arc, sankey | `13_AdjacencyDirectedWeighted.csv` | - | - | file not read |
| Time: one series | line, area, barplot, lollipop, boxplot, violin, ridgeline | `3_TwoNumOrdered_comma.csv` | line of value by date | dots | same |
| Time: several series | line, stackedarea, streamgraph, heatmap, boxplot, violin, ridgeline | `5_OneCatSevNumOrdered.csv` | line of n, prop by year, colour name | dots, area, scatter | same |
| Map: places | hexbinmap, map | `17_ListGPSCoordinates.csv` | - | - | file not read |
| Map: places with a value | bubblemap | `18_ListGPSCoordinatesWithValue.csv` | - | - | file not read |
| Map: connections | connection, map | `19_MapConnection.csv` | bars of mean homelat, homelon, travellat… by homecontinent, colour travelcontinent | homename on the axis, homecountry on the axis, dots | no such chart here |

24 rows: 11 the same, 3 where their chart is our alternative, 3 that
differ, 2 that need a chart we do not have, 5 files not read.

### Where the two agree

The questions of the tree have counterparts in the networks, found from
the numbers and not asked of the reader:

| Their question | What reads it here | Then both |
| --- | --- | --- |
| Is a numeric variable ordered? | the role of the column (a date, or an evenly spaced scale) and the smoothness of the measure along it | draw a line over an order and points without one |
| One, two, three numeric variables? | the count of measures | histogram for one; x and y for two; a bubble for three |
| One value per group, or several? | rows per mark, in the aggregate head | one value: a bar per group. Several: see below |
| Subgroups or nested? | the relation head: crossed or parent | crossed: colour or a grid; nested: the parent sets the panels, where they draw a treemap |
| One series or several over time? | the colour slot | one line, or a line per series, stacked area as another choice |
| Adjacency | two text columns that are fully crossed | heatmap, with us as an alternative to grouped bars |

On the leaves of plain shape the answers are the same: a histogram for
one column of numbers, points for two, a bubble for three, a line over a
date, a line per name over the years, bars for a value per country.

### Where they differ

- **Several values per group.** Five leaves of the tree end in boxplot,
  violin, ridgeline, density or histogram: the tree shows the spread. The
  networks answer with the mean, one bar per group. This is the largest
  difference, and theirs is the better answer: 46 answers per phrase are
  drawn here as 17 bars. Only a lone numeric column gets a histogram.
- **Many points.** The tree changes chart when two numeric variables have
  many points (2D density instead of scatter). The networks draw 1,460
  points and have no reading of overplotting.
- **Several numeric variables without an order.** The tree compares the
  variables (correlogram, heatmap, PCA). The networks compare the rows:
  bars per name, or a scatter of the first measures.
- **A set and a ranking.** A leaf is a set of 2 to 8 charts with no first
  choice, and the reader picks. The networks give one chart, with a
  confidence, then alternatives in order of probability.
- **Who reads the shape.** The tree starts after the reader has said what
  the columns are and which of them matter. The networks start from text:
  the roles, the order, the nesting and which columns to leave out are
  part of the answer, and of the errors.
- **Placement.** For "subgroups" the tree says grouped barplot and stops.
  Which column is the axis, which the colour and which the panels is not
  its question; here it is a decision with probabilities ("Country on the
  axis").
- **Charts without a token here.** Part of a whole and hierarchies
  (treemap, sunburst, circle packing; pie only as an alternative), flows
  and networks (sankey, chord, arc), maps, and parallel or spider plots.
- **What the tree has no question for.** Whether values add up, and so
  whether bars may be stacked; whether measures can share an axis; when
  panels serve better than colours. Stacked and grouped barplot are one
  leaf of the tree.

## What this test says to do next

In order of how many files each would move:

1. A chart of the spread for several values per group: at least a
   histogram per group, which needs no new token.
2. The reader: a space as a delimiter, and a header that is one cell
   short.
3. A table with a row per named thing and many numbers (`footprint`,
   `mtcars`): points, or a heatmap of names by measures.
4. Whole numbers as measures (`heatmap_data`, `tennis`), a square matrix,
   and date with hour as one moment.
5. New marks: map, range, and a hierarchy as a treemap.
