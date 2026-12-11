"""Writes the vega-datasets files that the Vega-Lite example gallery draws
to cases/gallery_<name>.csv, whole: every row and every column. Two cases
are one file seen through the columns of one gallery chart (the types of
weather per day, the ratings of the films), since the chart is about
those columns. The expected chart of each is in cases.tsv: what the
gallery makes of the data, as judged.

    git clone --depth 1 https://github.com/vega/vega-datasets
    python3 tests/visual/gallery_samples.py vega-datasets/data
"""
import csv
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent


def rows(path):
    if path.suffix == ".json":
        return json.loads(path.read_text(encoding="utf-8"))
    return list(csv.DictReader(open(path, encoding="utf-8")))


def write(name, table, columns):
    with open(HERE / "cases" / f"gallery_{name}.csv", "w", encoding="utf-8", newline="") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(columns)
        for row in table:
            w.writerow(["" if row.get(c) is None else row[c] for c in columns])


def main(data):
    data = Path(data)
    whole = lambda name: rows(data / name)
    write("stocks", whole("stocks.csv"), ["symbol", "date", "price"])
    write("iowa_electricity", whole("iowa-electricity.csv"), ["year", "source", "net_generation"])
    write("seattle_weather", whole("seattle-weather.csv"), ["date", "precipitation", "temp_max", "temp_min", "wind", "weather"])
    write("weather_types", whole("seattle-weather.csv"), ["date", "weather"])
    write("cars", whole("cars.json"), ["Name", "Miles_per_Gallon", "Cylinders", "Displacement", "Horsepower",
                                       "Weight_in_lbs", "Acceleration", "Year", "Origin"])
    write("penguins", whole("penguins.json"), ["Species", "Island", "Beak Length (mm)", "Beak Depth (mm)",
                                               "Flipper Length (mm)", "Body Mass (g)", "Sex"])
    write("population", whole("population.json"), ["year", "age", "sex", "people"])
    write("barley", whole("barley.json"), ["yield", "variety", "year", "site"])
    write("crimea", whole("crimea.json"), ["date", "wounds", "other", "disease", "army_size"])
    write("monarchs", whole("monarchs.json"), ["name", "start", "end", "index", "commonwealth"])
    write("obesity", whole("obesity.json"), ["id", "rate", "state"])
    write("airports", whole("airports.csv"), ["iata", "name", "city", "state", "country", "latitude", "longitude"])
    write("movie_ratings", whole("movies.json"), ["IMDB Rating"])
    write("unemployment", whole("unemployment-across-industries.json"), ["series", "year", "month", "count", "rate", "date"])
    write("gapminder_health_income", whole("gapminder-health-income.csv"), ["country", "income", "health", "population", "region"])
    write("wheat", whole("wheat.json"), ["year", "wheat", "wages"])


if __name__ == "__main__":
    main(sys.argv[1])
