// A few of the visual test cases, to try the networks on.
import hierarchy from "../../tests/visual/cases/cities_in_countries_in_regions.csv?raw";
import bubbles from "../../tests/visual/cases/countries_gdp_life_population.csv?raw";
import monthly from "../../tests/visual/cases/monthly_revenue.csv?raw";
import profit from "../../tests/visual/cases/profit_by_month_unit.csv?raw";
import long from "../../tests/visual/cases/revenue_by_month_region_long.csv?raw";
import regions from "../../tests/visual/cases/revenue_by_region_product.csv?raw";
import single from "../../tests/visual/cases/single_number_header.csv?raw";
import turned from "../../tests/visual/cases/transposed_monthly.csv?raw";

export const SAMPLES: [string, string][] = [
  ["Revenue by month", monthly],
  ["Revenue by month and region", long],
  ["Revenue by region and product", regions],
  ["Profit and loss by month and unit", profit],
  ["Cities in countries in regions", hierarchy],
  ["Countries: GDP, life expectancy, population", bubbles],
  ["A table lying on its side", turned],
  ["A single number", single],
];
