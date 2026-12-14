| Leaf of their tree | Their charts | File | Ours | Our alternatives | Verdict |
| --- | --- | --- | --- | --- | --- |
| Numeric: one variable | histogram, density | `1_OneNum.csv` | histogram of count number of rows by price | smooth, dots | same |
| Numeric: two, not ordered, many points | scatter, density2d, density, violin | `2_TwoNum.csv` | density of SalePrice by GrLivArea | plain | same |
| Numeric: two, ordered | line, area, connectedscatter | `3_TwoNumOrdered_comma.csv` | line of value by date | dots, area | same |
| Numeric: two, ordered (cut by spaces) | line, area, connectedscatter | `3_TwoNumOrdered.csv` | line of value by date | dots, area | same |
| Numeric: three, not ordered | bubble, boxplot, violin, 3d | `4_ThreeNum.csv` | points of lifeExp, pop, gdpPercap by country, panels continent | areas, pairs, against, parallel | same |
| Numeric: several, ordered | line, area, stackedarea, streamgraph | `5_OneCatSevNumOrdered_wide.csv` | line of Amanda, Ashley, Betty… by year | dots, area, heatmap, grid, pairs, against | same |
| Numeric: several, not ordered | heatmap, correlogram, dendrogram, boxplot, violin, ridgeline, pca | `6_SeveralNum.csv` | every pair of the measures of mpg, cyl, disp… by column 1 | against, parallel, plain | same |
| Categoric: independent lists | venn | `14_SeveralIndepLists.csv` | bars of count number of rows by song | dots, artist on the axis, word on the axis | no such chart here |
| One numeric, one categoric: one value per group | barplot, lollipop, pie, donut, treemap, circularpacking, wordcloud, waffle | `7_OneCatOneNum_header.csv` | bars of Value by Country | dots, treemap, areas | same |
| One numeric, one categoric: several values per group | boxplot, violin, ridgeline, density, histogram | `probly_long.csv` | histogram of count number of rows by value, panels text | smooth, dots, the mean of value | same |
| One categoric, several numeric: no order | scatter, density2d, boxplot, violin, correlogram, pca | `iris.csv` | points of Sepal_Width, Petal_Length, Petal_Width by Sepal_Length, colour Species | bubble, pairs, against | same |
| One categoric, several numeric: one is ordered | line, area, stackedarea, streamgraph, connectedscatter | `5_OneCatSevNumOrdered.csv` | line of n, prop by year, colour name | dots, area, scatter | same |
| One categoric, several numeric: one value per group | groupedbar, stackedbar, lollipop, heatmap, scatter, parallel, spider, sankey | `weather.csv` | bars of JAN, FEB, MAR… by Country | dots, pairs, against, parallel, areas | theirs is our alternative |
| Several categoric, one numeric: subgroups, one value each | groupedbar, stackedbar, lollipop, heatmap, scatter, parallel, spider, sankey | `9_OneNumSevCatSubgroupOneObs.csv` | line of Value by TIME, panels Country | Country on the axis, dots, columns, area, heatmap | theirs is our alternative |
| Several categoric, one numeric: subgroups, several values each | boxplot, violin | `10_OneNumSevCatSubgroupsSevObs.csv` | bars of mean total_bill, tip by size, colour sex, panels day, and smoker | smoker as the colour, day as the colour, dots, strip, errorbars, sex on the axis, line, smoker on the axis, time on the axis, scatter | differs |
| Several categoric, one numeric: nested, one value each | barplot, treemap, sunburst, circularpacking, dendrogram | `11_SevCatOneNumNestedOneObsPerGroup.csv` | bars of median value by subregion, panels region | region as the colour, key on the axis, region on the axis, dots, strip, boxplot, errorbars | same |
| Adjacency: one row for each pair | heatmap, network, chord, arc, sankey | `13_AdjacencyDirectedWeighted_long.csv` | bars of value by from, colour to | to on the axis, dots, stacked, share, heatmap, grid | theirs is our alternative |
| Adjacency: square matrix | heatmap, network, chord, arc, sankey | `13_AdjacencyUndirecterWeighted.csv` | heatmap of value by Cities, colour Cities | bars, Cities on the axis, grid | same |
| Adjacency: square matrix (cut by spaces) | heatmap, network, chord, arc, sankey | `13_AdjacencyDirectedWeighted.csv` | heatmap of value by row, colour column | bars, column on the axis, grid | same |
| Time: one series | line, area, barplot, lollipop, boxplot, violin, ridgeline | `3_TwoNumOrdered_comma.csv` | line of value by date | dots, area | same |
| Time: several series | line, stackedarea, streamgraph, heatmap, boxplot, violin, ridgeline | `5_OneCatSevNumOrdered.csv` | line of n, prop by year, colour name | dots, area, scatter | same |
| Map: places | hexbinmap, map | `17_ListGPSCoordinates.csv` | map of homelat, homelon by column 1 | plain, dots, homecontinent on the axis, heatmap, scatter, path | same |
| Map: places with a value | bubblemap | `18_ListGPSCoordinatesWithValue.csv` | map of lat, long, pop by name | plain, parallel | same |
| Map: connections | connection, map | `19_MapConnection.csv` | map of mean homelat, homelon, travellat… by homecontinent, colour travelcontinent | homename on the axis, homecountry on the axis, plain, dots, strip, boxplot, errorbars | same |

{"same": 19, "alternative": 3, "differ": 1, "reach": 1}
