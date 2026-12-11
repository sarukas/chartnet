"""Cuts samples out of the vega-datasets files that the Vega-Lite example
gallery draws, and writes them to cases/gallery_<name>.csv.

Each sample keeps the shape of its table (one row per pair stays one row
per pair) and is small enough for the suite. The expected chart of each is
in cases.tsv: what the gallery makes of the same columns, as judged.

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
    t = [r for r in rows(data / "stocks.csv") if r["date"].startswith(("Jan", "Apr", "Jul", "Oct")) and r["date"][-4:] >= "2005"]
    write("stocks", t, ["symbol", "date", "price"])

    write("iowa_electricity", rows(data / "iowa-electricity.csv"), ["year", "source", "net_generation"])

    t = [r for r in rows(data / "seattle-weather.csv") if r["date"] < "2014"][::6]
    write("seattle_weather", t, ["date", "precipitation", "temp_max", "temp_min", "wind", "weather"])
    write("weather_types", [r for r in rows(data / "seattle-weather.csv") if r["date"] < "2013"][::3], ["date", "weather"])

    write("cars", rows(data / "cars.json")[::4], ["Name", "Miles_per_Gallon", "Horsepower", "Weight_in_lbs", "Year", "Origin"])

    write("penguins", rows(data / "penguins.json")[::3], ["Species", "Flipper Length (mm)", "Body Mass (g)"])

    write("population", [r for r in rows(data / "population.json") if r["year"] == 2000], ["age", "sex", "people"])

    write("barley", rows(data / "barley.json"), ["yield", "variety", "year", "site"])

    write("crimea", rows(data / "crimea.json"), ["date", "wounds", "other", "disease", "army_size"])

    write("monarchs", rows(data / "monarchs.json"), ["name", "start", "end"])

    write("obesity", rows(data / "obesity.json"), ["id", "rate", "state"])

    write("airports", rows(data / "airports.csv")[::34], ["iata", "name", "city", "state", "country", "latitude", "longitude"])

    t = [r for r in rows(data / "movies.json") if r["IMDB Rating"] is not None][::26]
    write("movie_ratings", t, ["IMDB Rating"])

    keep = ["Government", "Construction", "Manufacturing", "Finance", "Information"]
    t = [r for r in rows(data / "unemployment-across-industries.json") if r["series"] in keep and r["month"] in (1, 7)]
    write("unemployment", t, ["series", "year", "month", "count", "rate", "date"])

    write("gapminder_health_income", rows(data / "gapminder-health-income.csv")[::2], ["country", "income", "health", "population", "region"])

    write("wheat", rows(data / "wheat.json"), ["year", "wheat", "wages"])


if __name__ == "__main__":
    main(sys.argv[1])
