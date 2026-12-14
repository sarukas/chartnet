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

124 files, none failed, all read. 84 of them are read by at least one
gallery page. The test was run nine times: on the networks as they
stood, after the repairs it led to, after the first charts it showed to
be missing were added (a range, a density, a map of points, a treemap),
after the second set (a map of areas by name, a table, every row as
a point, a box per group, parallel lines, an area under one line),
after a pass over the networks and the code around them that was not
aimed at these files (see "What the fifth run changed"), and after the
limits that pass had left were taken up, two of which came from this
test (see "What the sixth run changed"), and after the gaps that this
test still showed were taken up in turn: maps of areas, codes and ids,
the spread of several measures, and an area under one line (see "What
the seventh run changed"), and after seven charts were added that the
shape of a table can ask for (see "What the eighth run changed"), and
after a scatter of many measures became every pair of them (see "What
the ninth run changed").

| Verdict | First run | Second run | Third run | Fourth run | Sixth run | Seventh run | Eighth run | Now | Meaning |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| same | 23 | 26 | 28 | 29 | 29 | 29 | 29 | 28 | our recommendation is a kind of chart that a gallery draws from the file |
| theirs is our alternative | 8 | 7 | 13 | 13 | 13 | 17 | 18 | 19 | the gallery's kind is among the alternatives we offer |
| differs | 16 | 15 | 26 | 26 | 26 | 22 | 26 | 27 | we can draw their kind, and neither recommend nor offer it |
| no such chart here | 32 | 36 | 17 | 16 | 16 | 16 | 11 | 10 | every chart drawn there is of a kind the networks have no token for |
| file not read | 5 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | the reader left the file as one column |

Where a comparison is possible, now 74 files where it was 48, the
recommendation matches on 28 and the gallery's chart is the
recommendation or an alternative on 47, where it was 33. The files that
came into reach did not all turn into agreement: in the third run 19
left "no such chart here", 7 of them for "same" or "alternative" and 12
for "differs", for the reasons under "What the new charts changed". The
fourth run changed the chart on 44 of the 124 files and the verdict on
two, for the reasons under "What the fourth run changed". The fifth
run changed the chart or its alternatives on 25 files and the verdict on
two, one each way, so the totals stand. The sixth run changed the
chart on four files, all of them matrices that the galleries draw as a
chord diagram or a correlogram or not at all, so the totals of the
galleries stand again and the change shows in the tree. The seventh
run moved four files from "differs" to "theirs is our alternative" and
none the other way. The eighth run brought five files into reach, one
of them as an alternative and four as "differs". The ninth run moved
one file from "same" to "theirs is our alternative" and brought one
more into reach, as "differs". That is a lower bound on agreement of a loose kind: a gallery page
shows how to draw one kind of chart and picks a file for it, and often
uses two columns of a file that has ten. It was not asked what suits the
table.

### What the first run found, and what became of it

Looked at one by one, 7 of the first 16 differences were faults of ours,
and three more faults sat under other verdicts. With the reader, that
made five things to repair. Four are repaired, each in the networks:

| Fault | Files | Repair |
| --- | --- | --- |
| A file cut by spaces, or with a header one name short (R's `write.table` and its row names), stayed one column | 7 | The delimiter head has the space as a fifth candidate, with a bias against it, and compares every line with the first line of values instead of the header |
| 1,000 values for each of 2 groups became two bars of means | `data_doubleHist`, `sqa_data`, the phrases of From Data to Viz | A new reading, mean or spread: one measure, 2 to about 20 groups and 16 rows or more in each put the measure on the axis, in bins, a panel per group. The mean stays as the other reading |
| A row per country with 8 numbers, or per car with 11, was bars of the first measures | `footprint`, `mtcars`, `6_SeveralNum`, `multivariate` | Measures that share an axis count as one quantity in several columns only while few axes are needed; these tables are a point per row now |
| Whole numbers and ratings beside names were set aside as running numbers | `tennis-best-players`, `heatmap_data` | A running number must have a value of its own in every row; a scale of many values that is the only number beside names is measured, not counted along |

Not repaired:

| File | Theirs | Ours | What goes wrong |
| --- | --- | --- | --- |
| `trentino_temperature.csv` | heatmap of day by hour, boxplot | a line over the date for each hour: 24 panels until the fifth run, since then one chart with 24 lines in two hues; since the sixth run one line over the days and hours is offered beside it | date and hour are two parts of one moment: that is seen now, and offered as an alternative, while are read as a date and a dimension |
| `data_connectedscatter.csv` | lines | bars by `time`; since the fifth run the line is offered beside them | `time` runs 1 to 10; ten evenly spaced values are read as labels, not as an order, so the bars stay the first choice |
| `japan-population.csv` | area | line | a single series over time offers dots as the alternative and not the area |

A fifth row stood here until the sixth run: the distances between 28
cities as a square matrix, which was bars of 28 measures and is a
heatmap now.

The other differences are a different and defensible reading, or the
same chart under another name. `corruption.csv` holds countries over
years; the gallery draws one measure against the other, we draw the
measures over the years, a line per region. `disaster-events.csv` is
stacked there and a panel per kind of disaster here; its kinds include
"All disasters", which would be stacked on its own parts.
`heatmap_data_norm.csv` is a heatmap of region by year there and a line
per region here. `resume.csv`, `data_cleveland.csv` and
`rolling_stone.csv` are bars or a dot plot there and a scatter of the
numbers here. `mtcars.csv` is a heatmap of models by measures there.
`insee_salaries.csv` is a histogram that arrives already binned: our
bars by salary range are that histogram. `usa-salary.csv`, a
salary for each of 51 states, is a histogram there and a bar per state
here.

### What the new charts changed

The second run left 36 files that a gallery only draws as a chart the
networks had no token for. Four such charts were added, chosen by how
many files they account for and by whether the numbers can say when they
apply: a bar from a start to an end, a density for a scatter of many
points, a map for a latitude and a longitude, and a treemap as an
alternative to bars of one value per name.

| What | Files | Now |
| --- | --- | --- |
| A latitude and a longitude | `TweetSurfData`, `data_gpsLocSurfer`, `earthquakes`, `data_connectionmap`, `17_`, `18_` and `19_` of the tree, the two eclipse files, `rent` | points on a map cut to them; a count or a magnitude is the size. Where the gallery draws lines between two places, only the first place of each row is drawn |
| A treemap | `data_hierarchy_1level`, `simple-treemap`, `artist_data` | offered beside the bars, nested in the parent where there is one; on 16 of the 124 files in all |
| Two numbers with many rows | `data_for_density2d`, `2_TwoNum` | the plane in bins. The gallery page of `2_TwoNum` draws its 1,460 points as a scatter, the tree asks for a density: the scatter is now the alternative |
| A start and an end | `US-presidents` | a bar from the first year in office to the last, by president. The gallery calls its segments a line plot, so the keyword verdict still says "differs" |

Twelve files moved from "no such chart here" to "differs", and they show
what the new charts do not cover:

- **A map of areas.** `cancer_rate`, `asia`, `WHRreport2024`,
  `co2PerCapita`, `pop_US`, `State_mariage_rate`, `world_population`,
  `unemployment-x` and `data_on_french_states` hold a country, a state or
  a county and a number, and the gallery draws the areas, filled with a
  colour or as a density over them.
  In the third run the networks knew that the column is a place and
  still drew bars or points. The fourth run draws the areas where the
  table is one number for each country or state; see below for the
  files where it is not.
- **A density of the wrong numbers.** `artwork`, `unemployment-x` and
  `data_on_french_states` were scatters of an id against another number
  before, which says nothing, and at 3,000 rows they are now densities of
  the same two columns. The form is right for the size and the choice of
  columns is the older fault: a table of many text columns and a few
  codes has no chart that the networks find.
- **`madeUp.csv`** has columns named `X.Axis` and `Y.Axis` that are a
  longitude and a latitude. Nothing in the header says so, so it is a
  density and not a map.

### What the fourth run changed

The third run pointed at a map of areas, at tables where no chart says
anything, and at ids drawn as measures. The fourth run has a form for
the first two, two rules in the type network for the third, and four
more alternatives.

| What | Files | Now |
| --- | --- | --- |
| A country or a state by name and one number | `cancer_rate`, `asia_population`, `pop_US`, `usa-salary`, `7_OneCatOneNum` | the areas filled with a colour by the value, from 26 places up; below that the bars stay and the map is the alternative (`7_OneCatOneNum_header`, 9 countries). `cancer_rate` now agrees with its gallery page. The galleries draw `pop_US` as a density over the map and `usa-salary` as a histogram, so those two still count as "differs" |
| Names and nothing to measure | `data_hierarchy_2level` (a name and its parent) | the rows as a table, where it was bars that count one row each |
| A key that was drawn as a measure | `unemployment-x`, `data_on_french_states` | `unemployment-x` was a density of the county id against the rate and is bars of the rate by county. In `data_on_french_states` the running number is gone and the codes that are in no order are still measures |
| Parallel lines over the measures | 26 files | offered where named rows have three measures or more |
| A heatmap where a panel column crosses the axis, an area under a single line | 5 files more each (26 and 14 in all) | offered |
| Every row as a point, a box per group | 2 files and 1 | offered where one measure has several rows for each name. Most files of that shape have 2 to 20 groups and are already drawn as a histogram per group, which is where the galleries draw a violin or a ridgeline |

The place-name files that are still no map of areas show the limits of
the rule, which asks for one number and one row for each place:
`asia`, `WHRreport2024`, `world_population` and `State_mariage_rate`
have several numbers for each place and stay points or bars;
`co2PerCapita` has a row for each country and year and stays lines;
`unemployment-x` and `data_on_french_states` are counties and communes,
for which there are no outlines here.

### What the fifth run changed

The fifth run followed a pass that was not about these files: more of
the spec is decided by the chart network (whether the axis starts at
zero, how many bins, a count by month, markers on a line), colours with
an order take up to 60 values as steps of two hues, a line and bars
side by side became alternatives, a map of areas takes several numbers,
years before 1900 are read by their column, and country and state codes
are places. On these files:

| What | Files | Now |
| --- | --- | --- |
| A line beside bars over values with an order | `data_connectedscatter` and 9 more | offered; `data_connectedscatter` moved from "differs" to "theirs is our alternative" |
| Bars side by side beside stacked bars | 10 files | offered |
| A map of areas beside points or bars, for a place with several numbers | `resume`, `simple-scatterplot`, `4_ThreeNum` | offered, a map for each number |
| A column with an order as the colour | `trentino_temperature`, `heatmap_data_long`, `movies-review` | the 24 hours are 24 lines in one chart where they were 24 panels; the verdicts stand |
| Years before 1900 | `artist_data` | the years of birth run from the 15th century on, are read as dates and took the axis: a line of the mean id by year of birth, where it was bars by name with the treemap beside them. Neither chart says anything, since the only number is an id, but the verdict moved from "theirs is our alternative" to "differs" |

Nothing else moved, which is the point of the run: 25 changes to the
networks and the code, and the charts of 99 of the 124 files are the
same as before, alternatives included.

### What the sixth run changed

The sixth run followed the work on five limits: multipliers such as
`12k`, a position found by its values, a cross table written wide, a
date with its hour as one moment, and a worker for the page. On these
files:

| What | Files | Now |
| --- | --- | --- |
| A cross table with a column for each name | `13_AdjacencyUndirecterWeighted`, `13_AdjacencyDirectedWeighted`, `data_correlogram`, `simple-heatmap` | read as a row for each pair and drawn as a matrix where it was bars of up to 28 measures. Among the 28 cities one is `Washington` across and `Washington D.C.` down; the two sides of a matrix may differ in one name out of twenty |
| A date and the hour of the day | `trentino_temperature` | one line over the days and hours is offered beside the 24 lines |
| A position by its values | none | every file with coordinates names them in its header, and no other file was taken for places |
| Multipliers | none | no file writes its numbers with them |

The charts of the other 119 files are the same as in the fifth run;
`storms` lists two of its alternatives in the other order.

### What the seventh run changed

The seventh run followed the work on the gaps this test had left. The
chart or its alternatives changed on 15 of the 124 files:

| What | Files | Now |
| --- | --- | --- |
| Countries under official spellings, and territories | `asia`, `world_population`, `WHRreport2024`, `footprint`, `polar_data` | `Lao PDR`, `Viet Nam`, `Macao` and their like are known as places, so the column is a place and not text. `asia` had 8 of 48 names unknown, `world_population` 79 of 246 |
| A map for each number, for any number of them | the same, and `weather`, `State_mariage_rate` | offered as an alternative: 2 maps for `asia`, 17 for the happiness report. Three of these files are drawn as a map by a gallery and moved from "differs" to "theirs is our alternative". The first choice stays a scatter or bars: nothing in the numbers says that where the places lie matters more than how the numbers lie to each other |
| A zero in front | `data_on_french_states`, `unemployment-x` | `01001` is a code and no measure. The French communes lose two of their three codes as measures; the county rates were bars before and are bars now, with the code out of the way, since there are no outlines of counties |
| An id in no order | `artist_data` | 3,000 artists with ids up to 19,000, where some 240 pairs should have met and none did: the id was handed out and not measured, so the chart is the number of artists by year of birth and no longer a line of ids |
| An area under one line below zero | `japan-population`, `democrats-and-republicans` | offered; `japan-population` is drawn as an area by a gallery and moved |
| Rows and boxes for more measures and more kinds of bars | `10_OneNumSevCatSubgroupsSevObs`, `14_intersection_dataset`, `19_MapConnection`, `data_connectionmap` | every row as a point is offered for the bills and tips; a box is not, since day, sex, smoker and size together leave fewer than 5 rows for a box |

Two things were tried and taken back. A ranking is whole, unique and
crowded like an id: `rolling_stone` lost its rank of 2012 until the
rule also asked that no other number follows the column, which a rank
of 2003 does. That same condition keeps the id of `artwork` a measure,
because the works are filed artist by artist and the artist's id
follows the id of the work. And a share in whole per cent for 30
countries that all differ gave 11 meetings due, so the bar is 20.

### What the eighth run changed

The eighth run followed seven additions that the shape of a table can
ask for: the mean with its spread, the curve of a distribution, a
connected scatter, shares of each bar, a range as its two ends, the
median for a measure with a long tail, and a colour scale for a wide
range that includes zero. No first choice changed its kind of chart.

| What | Files | Now |
| --- | --- | --- |
| The curve of a distribution | `sqa_data`, and three more among the alternatives | a violin, a ridgeline and a density are charts we have now, so five files left "no such chart here". `sqa_data`, a histogram per name, offers the curve and agrees as an alternative. `df_plot`, `rent`, `rent_title_words` and the tips table are read as something else (a density of two numbers, a map, a line over years, bars with four keys), so the curve is not offered and they count as "differs" |
| The median | `gapminderData`, `space_objects`, `fiscal_sponsor_directory`, `rent_title_words`, `11_SevCatOneNumNestedOneObsPerGroup`, `14_intersection_dataset` | several rows fall on a mark and the measure has a long tail: population by continent and year is the median country, not the mean that China and India pull up |
| The mean with its spread | 6 files | offered wherever every row is |
| Shares of each bar | 4 files | offered for bars split by a crossed colour |
| A connected scatter | 2 files | offered for two measures over time |
| A range as its two ends | `US-presidents` | offered |

### What the ninth run changed

A scatter over names showed two measures and a third as the size, and
left the others out. From four measures on it is now every pair of
them, a panel each, with the points and their size as the first
alternative; from three measures on every pair, and each measure
against the others, are alternatives of bars, lines and points alike.

| What | Files | Now |
| --- | --- | --- |
| Every pair as the chart | 13 files, among them `mtcars`, `6_SeveralNum`, `footprint`, `multivariate`, `WHRreport2024` | a named row with four numbers or more is a point in each pair of them. For `6_SeveralNum` the tree asks for a comparison of the variables, a correlogram among others, and the leaf agrees now |
| A bubble chart of three chosen columns | `data-CO2` | the gallery picks two axes and a size among more measures; that was our chart and is our first alternative now, under the grid of pairs |
| A correlogram | `data_correlogram` | the kind is drawn here now, so the file left "no such chart here". It is a matrix of correlations already worked out, which we draw as a heatmap and the gallery as circles; a grid of scatters needs the rows behind it, so it differs |
| Every pair, and each measure against the others, as alternatives | 31 and 44 files | offered from three measures on; no verdict depends on them besides the above |

### What still cannot be drawn here

10 files are only drawn as charts for which there is no token: flows
(sankey, arc, chord), waffle, circular barplot, streamgraph,
a 3D surface and a Venn diagram. In most of these we draw bars or points that are
true to the table and say less. Where the gallery draws a violin or a
ridgeline of one measure in groups, we draw a histogram per group,
which is the same question answered with the marks we have.

### All files drawn by a gallery

| File | Drawn in the galleries | Ours | Verdict |
| --- | --- | --- | --- |
| `10_OneNumSevCatSubgroupsSevObs.csv` | violin | bars of mean total_bill, tip by size, colour sex, panels day, and smoker | differs |
| `13_AdjacencyDirectedWeighted.csv` | chord | heatmap of value by row, colour column | no such chart here |
| `14_SeveralIndepLists.csv` | venn | bars of count number of rows by song | no such chart here |
| `17_ListGPSCoordinates.csv` | density2d | map of homelat, homelon by column 1 | differs |
| `1_OneNum.csv` | density, histogram | histogram of count number of rows by price | same |
| `2_TwoNum.csv` | scatter | density of SalePrice by GrLivArea | theirs is our alternative |
| `3_TwoNumOrdered.csv` | area, line, scatter | line of value by date | same |
| `3_TwoNumOrdered_comma.csv` | area, line | line of value by date | same |
| `4_ThreeNum.csv` | bubble | points of lifeExp, pop, gdpPercap by country, panels continent | same |
| `5_OneCatSevNumOrdered.csv` | area, connectedscatter, line, stackedarea | line of n, prop by year, colour name | same |
| `5_OneCatSevNumOrdered_wide.csv` | stackedarea, streamgraph | line of Amanda, Ashley, Betty… by year | theirs is our alternative |
| `7_OneCatOneNum.csv` | beeswarm, circularbarplot | map of areas of Value by Country | differs |
| `7_OneCatOneNum_header.csv` | barplot, lollipop | bars of Value by Country | same |
| `State_mariage_rate.csv` | density2d | bars of y_2015, y_2014, y_2013… by state | differs |
| `TweetSurfData.csv` | map | map of homelon, homelat by n, colour homecontinent | same |
| `US-presidents.csv` | line | ranges of Start_Year, End_Year by president, panels prez_party | differs |
| `WHRreport2024.csv` | map | points of Ladder score, upperwhisker, lowerwhisker… by Country name | theirs is our alternative |
| `america-vote.csv` | stackedarea | line of pct by year, colour party, panels state | theirs is our alternative |
| `artist_data.csv` | treemap | line of count number of rows by yearOfBirth, colour gender | differs |
| `artwork.csv` | treemap | density of id, artistId, acquisitionYear… by accession_number, colour artistRole, panels creditLine | differs |
| `asia.csv` | map | points of Total Population, Surface Area (sq. km) by Country | theirs is our alternative |
| `barplot_change_data.csv` | barplot, lollipop | bars of var1, var2 by group | same |
| `belgium-unemployment.csv` | barplot | bars of Werkloosheidsgraad by Gemeente | same |
| `bike.csv` | line | line of season, holiday, workingday… by datetime | same |
| `cancer_rate.csv` | map | map of areas of Cancer by Country | same |
| `co2PerCapita.csv` | map | line of Total, Coal, Oil… by Year, panels Country | differs |
| `connectedscatter.csv` | connectedscatter | line of value by date | theirs is our alternative |
| `connections.csv` | arc | points of from, weights, position by to | no such chart here |
| `corruption.csv` | scatter | line of mean cpi, hdi by year, colour region | differs |
| `data-CO2.csv` | bubble | points of &nbsp;, &nbsp;.1, Gain… by ISO3, colour Color, panels Categoryy | same |
| `dataConsumerConfidence.csv` | line | line of France, Germany, Italy… by Time | same |
| `data_IC.csv` | line | line of y, CI_left, CI_right by x | same |
| `data_cleveland.csv` | lollipop | points of value1, value2 by group | differs |
| `data_connectedscatter.csv` | connectedscatter, line | bars of valueA, valueB, valueC by time | theirs is our alternative |
| `data_connectionmap.csv` | map | map of mean long2, lat1, lat2 by long1 | same |
| `data_correlogram.csv` | correlogram | heatmap of value by row, colour column | no such chart here |
| `data_doubleHist.csv` | density, histogram | histogram of count number of rows by value, panels type | same |
| `data_for_density2d.csv` | density2d, histogram | density of y by x | same |
| `data_gpsLocSurfer.csv` | bubblemap | map of homelon, n by homelat, colour homecontinent | same |
| `data_hierarchy_1level.csv` | treemap | bars of value by name | theirs is our alternative |
| `data_on_french_states.csv` | map | density of reg, nb_equip by dciris, panels dep | differs |
| `data_stacked.csv` | barplot | bars of Nitrogen, normal, stress by group | same |
| `data_stackedXL.csv` | barplot | bars of A, B, C… by group | same |
| `democrats-and-republicans.csv` | line | line of advantage by year | same |
| `df_plot.csv` | ridgeline | density of mean_price, mean_beds by post_id, panels beds | differs |
| `disaster-events.csv` | stackedarea | line of Disasters by Year, panels Entity | differs |
| `earthquakes.csv` | bubblemap, map | map of Magnitude, Depth (km), Latitude… by Time (utc), colour Mode | same |
| `eclipse_annular_2023.csv` | scatter | map of lat, lon, duration by name, colour state | theirs is our alternative |
| `eclipse_total_2024.csv` | scatter | map of lat, lon, duration by name, panels state | theirs is our alternative |
| `erasmus.csv` | barplot | line of participants_x, participants_y, receiving_all… by academic_year, panels sending_country_code | theirs is our alternative |
| `fiscal_sponsor_directory.csv` | barplot | line of median n_sponsored by year_501c3 | differs |
| `footprint.csv` | scatter | points of lifexp, gdpCapita, populationMillions… by country, panels region | same |
| `gapminderData.csv` | bubble, histogram, line, scatter | line of median pop, lifeExp, gdpPercap by year, colour continent | same |
| `heatmap_data.csv` | heatmap | bars of value by group, colour variable | theirs is our alternative |
| `heatmap_data_norm.csv` | heatmap | line of Île-de-France, Hauts-de-France, Auvergne-Rhône-Alpes… by libelle_region | differs |
| `hike_data.csv` | circularbarplot | density of gain, highpoint, rating by name | no such chart here |
| `insee_salaries.csv` | histogram | bars of people by range | differs |
| `iris.csv` | boxplot, correlogram, density, histogram, line, parallel, scatter, violin | points of Sepal_Width, Petal_Length, Petal_Width by Sepal_Length, colour Species | same |
| `japan-population.csv` | area | line of pop_var by date | theirs is our alternative |
| `london_recycling.csv` | waffle | points of household_waste_recycled_dry_perc, household_waste_recycled_green_perc, household_waste_not_recycled_perc_est by Display_name | no such chart here |
| `madeUp.csv` | map | density of Y.Axis, randVals by X.Axis | differs |
| `mtcars.csv` | dendrogram, heatmap | points of mpg, cyl, disp… by model | differs |
| `mutant_moneyball.csv` | streamgraph | points of column 2, column 3, column 4… by column 1 | no such chart here |
| `pop_US.csv` | density2d | map of areas of pop by state | differs |
| `rent.csv` | ridgeline | map of price, beds, baths… by descr, colour nhood, panels room_in_apt, and county | differs |
| `rent_title_words.csv` | ridgeline | line of median price, beds by year | differs |
| `resume.csv` | barplot | points of mean_rec, receiving_all, mean_send by country_name | differs |
| `rolling_stone.csv` | lollipop | points of rank_2003, rank_2012, differential… by album, colour type, panels years_between | differs |
| `selling_sunset.csv` | scatter | points of x, y by name | same |
| `share-cereals.csv` | waffle | bars of percent by lab, colour type | no such chart here |
| `simple-treemap.csv` | treemap | bars of value by name, panels parent | theirs is our alternative |
| `space_objects.csv` | line | line of median num_objects by Year | same |
| `sqa_data.csv` | violin | histogram of count number of rows by dist, panels name | theirs is our alternative |
| `stacked_barplot_negative_values.csv` | stackedbar | bars of groupA, groupB, groupC… by x | same |
| `storms.csv` | line | line of n by year, colour status | same |
| `summer_movie_genres.csv` | sankey | bars of count number of rows by genres | no such chart here |
| `summer_movies.csv` | sankey | points of runtime_minutes, average_rating, num_votes by tconst, panels title_type | no such chart here |
| `temperature-variation.csv` | lollipop | line of Change, Lowess(5) by Year | theirs is our alternative |
| `tennis-best-players.csv` | table | bars of rank, australian_open, french_open… by player, panels region | theirs is our alternative |
| `trentino_temperature.csv` | boxplot, heatmap | line of temp, flag by date, colour hour | differs |
| `unemployment-x.csv` | map | bars of rate by county, panels state | differs |
| `usa-salary.csv` | histogram | map of areas of salary by state | differs |
| `volcano.csv` | 3d | line of mean V2, V3, V4… by V1 | no such chart here |
| `world_population.csv` | map | points of pop, column 4 by name | theirs is our alternative |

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
| Numeric: one variable | histogram, density | `1_OneNum.csv` | histogram of count number of rows by price | dots, smooth | same |
| Numeric: two, not ordered, many points | scatter, density2d, density, violin | `2_TwoNum.csv` | density of SalePrice by GrLivArea | plain | same |
| Numeric: two, ordered | line, area, connectedscatter | `3_TwoNumOrdered_comma.csv` | line of value by date | dots, area | same |
| Numeric: two, ordered (cut by spaces) | line, area, connectedscatter | `3_TwoNumOrdered.csv` | line of value by date | dots, area | same |
| Numeric: three, not ordered | bubble, boxplot, violin, 3d | `4_ThreeNum.csv` | points of lifeExp, pop, gdpPercap by country, panels continent | areas, parallel | same |
| Numeric: several, ordered | line, area, stackedarea, streamgraph | `5_OneCatSevNumOrdered_wide.csv` | line of Amanda, Ashley, Betty… by year | dots, area, heatmap, grid | same |
| Numeric: several, not ordered | heatmap, correlogram, dendrogram, boxplot, violin, ridgeline, pca | `6_SeveralNum.csv` | points of mpg, cyl, disp… by column 1 | parallel | differs |
| Categoric: independent lists | venn | `14_SeveralIndepLists.csv` | bars of count number of rows by song | dots, artist on the axis, word on the axis | no such chart here |
| One numeric, one categoric: one value per group | barplot, lollipop, pie, donut, treemap, circularpacking, wordcloud, waffle | `7_OneCatOneNum_header.csv` | bars of Value by Country | dots, treemap, areas | same |
| One numeric, one categoric: several values per group | boxplot, violin, ridgeline, density, histogram | `probly_long.csv` | histogram of count number of rows by value, panels text | dots, smooth, the mean of value | same |
| One categoric, several numeric: no order | scatter, density2d, boxplot, violin, correlogram, pca | `iris.csv` | points of Sepal_Width, Petal_Length, Petal_Width by Sepal_Length, colour Species | bubble | same |
| One categoric, several numeric: one is ordered | line, area, stackedarea, streamgraph, connectedscatter | `5_OneCatSevNumOrdered.csv` | line of n, prop by year, colour name | dots, area, scatter | same |
| One categoric, several numeric: one value per group | groupedbar, stackedbar, lollipop, heatmap, scatter, parallel, spider, sankey | `weather.csv` | bars of JAN, FEB, MAR… by Country | dots, parallel, areas | theirs is our alternative |
| Several categoric, one numeric: subgroups, one value each | groupedbar, stackedbar, lollipop, heatmap, scatter, parallel, spider, sankey | `9_OneNumSevCatSubgroupOneObs.csv` | line of Value by TIME, panels Country | Country on the axis, dots, columns, area, heatmap | theirs is our alternative |
| Several categoric, one numeric: subgroups, several values each | boxplot, violin | `10_OneNumSevCatSubgroupsSevObs.csv` | bars of mean total_bill, tip by size, colour sex, panels day, and smoker | smoker as the colour, day as the colour, dots, strip, errorbars, sex on the axis, smoker on the axis, time on the axis, line, scatter | differs |
| Several categoric, one numeric: nested, one value each | barplot, treemap, sunburst, circularpacking, dendrogram | `11_SevCatOneNumNestedOneObsPerGroup.csv` | bars of median value by subregion, panels region | region as the colour, key on the axis, region on the axis, dots, strip, boxplot, errorbars | same |
| Adjacency: one row for each pair | heatmap, network, chord, arc, sankey | `13_AdjacencyDirectedWeighted_long.csv` | bars of value by from, colour to | to on the axis, dots, stacked, share, heatmap, grid | theirs is our alternative |
| Adjacency: square matrix | heatmap, network, chord, arc, sankey | `13_AdjacencyUndirecterWeighted.csv` | heatmap of value by Cities, colour Cities | bars, Cities on the axis, grid | same |
| Adjacency: square matrix (cut by spaces) | heatmap, network, chord, arc, sankey | `13_AdjacencyDirectedWeighted.csv` | heatmap of value by row, colour column | bars, column on the axis, grid | same |
| Time: one series | line, area, barplot, lollipop, boxplot, violin, ridgeline | `3_TwoNumOrdered_comma.csv` | line of value by date | dots, area | same |
| Time: several series | line, stackedarea, streamgraph, heatmap, boxplot, violin, ridgeline | `5_OneCatSevNumOrdered.csv` | line of n, prop by year, colour name | dots, area, scatter | same |
| Map: places | hexbinmap, map | `17_ListGPSCoordinates.csv` | map of homelat, homelon by column 1 | plain, dots, homecontinent on the axis, heatmap, scatter, path | same |
| Map: places with a value | bubblemap | `18_ListGPSCoordinatesWithValue.csv` | map of lat, long, pop by name | plain, parallel | same |
| Map: connections | connection, map | `19_MapConnection.csv` | map of mean homelat, homelon, travellat… by homecontinent, colour travelcontinent | homename on the axis, homecountry on the axis, plain, dots, strip, boxplot, errorbars | same |

24 rows. First run: 11 the same, 3 where their chart is our alternative,
3 that differ, 2 that need a chart we do not have, 5 files not read.
Second run: 13 the same, 4 as our alternative, 2 that differ, 5 that need
a chart we do not have. Now: 16 the same, 4 as our alternative, 2 that
differ, 2 that need a chart we do not have; the three leaves that moved
were the three of the map branch. Fourth run: 16 the same, 4 as our
alternative, 3 that differ, 1 that needs a chart we do not have. The
leaf that moved is the tips table with subgroups and several values
each: the tree asks for a boxplot, which is now a chart we have, and it
is not offered there because the table has two measures and the box per
group is for one. Fifth run: the same four numbers, and three leaves
gained an alternative. Sixth run: 18 the same, 3 as our alternative, 2
that differ, 1 that needs a chart we do not have. The two leaves that
moved are the square matrices, which are heatmaps now, as the tree
asks. Ninth run: 19 the same, 3 as our alternative, 1 that differs, 1
that needs a chart we do not have: the leaf of several numbers without
an order, where the tree compares the variables and the grid of pairs
now does. Seventh run: the same four numbers. The tips leaf gained every
row as a point among its alternatives, and still differs, since the
tree asks for a box and four keys leave too few rows for one.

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
one column of numbers, points for two and a density where they are many,
a bubble for three, a line over a date, a line per name over the years,
bars for a value per country, a map for coordinates.

### Where they differ

- **Several values per group.** Five leaves of the tree end in boxplot,
  violin, ridgeline, density or histogram: the tree shows the spread. On
  the first run the networks answered with the mean, one bar per group,
  and this was the largest difference. For one measure in groups they now
  answer as the tree does, with a histogram per group; the mean is the
  other reading. With more keys than one, as in the 244 restaurant bills
  by day, sex and smoker, they still average, and offer every row as a
  point; a box is offered where each bar has 5 rows or more.
- **Many points.** The tree changes chart when two numeric variables have
  many points (2D density instead of scatter), and so do the networks
  now, from about 1,000 rows. The tree leaves "many" to the reader; here
  it is a ramp on the number of rows, with the points as the alternative.
- **Several numeric variables without an order.** The tree compares the
  variables (correlogram, heatmap, PCA). The networks compared the rows: a
  point per row, two measures as the axes and a third as the size. From
  four measures on they now draw every pair of the variables, which is
  the tree's correlogram with the points left in.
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
- **Part of a whole and hierarchies.** The tree gives treemap, sunburst
  and circle packing as equals of the barplot. Here a treemap and a pie
  are alternatives only: bars are compared more exactly than areas, so
  they stay the first choice.
- **Charts without a token here.** Flows and networks (sankey, chord,
  arc), maps of connections, and spider plots. Parallel lines and a map
  of areas are alternatives or forms since the fourth run.
- **What the tree has no question for.** Whether values add up, and so
  whether bars may be stacked; whether measures can share an axis; when
  panels serve better than colours. Stacked and grouped barplot are one
  leaf of the tree.

## What is left

1. A map of areas as the first choice for a table with several numbers
   for each place: it is an alternative for any number of them since
   the seventh run, and stays one. A map for a row for each place and
   year, and outlines below countries and US states: counties and
   communes are known as codes now, and have no shapes.
2. A date with its hour as one moment as the first choice: it is an
   alternative since the sixth run, and one measure by day and hour is
   now a heatmap. `trentino_temperature` has a second number beside the
   temperature, so it stays 24 lines and still differs from the
   gallery's heatmap. A square matrix is read since the sixth run.
3. A box where a table has so many keys that a bar has fewer than 5
   rows; points are offered there since the seventh run, also for
   several measures.
4. A short run of whole numbers as an order. `data_connectedscatter`
   has 10 steps, drawn as bars with the line as an alternative. Below
   12 points the smoothness of a measure cannot tell a curve from 10
   items, so this was left as it is.
5. Ids that repeat, and ids that another number follows, which are
   still read as measures: `artwork` is still a density of two of
   them. `data_on_french_states` is a density of a region code without
   a zero in front.
6. The curve of a distribution where the table is read as something
   other than one measure in groups, and flows and maps of connections.
7. A break in a line where steps of a date axis are missing: the type
   network reads the spacing of number columns only.
