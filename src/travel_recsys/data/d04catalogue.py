import pandas as pd

from travel_recsys.config import DATA_INTERIM, DATA_PROCESSED

CATALOGUE_SIZE = 1000
MAX_PER_COUNTRY_IN_CATALOGUE = 40
N_EDGE = 10
N_TOP_COUNTRIES = 15
OUTPUT = DATA_PROCESSED / "catalogue.csv"


def load_views() -> pd.DataFrame:
    """Every matched city with its page views and country, most viewed first."""
    views = pd.read_csv(DATA_INTERIM / "pageviews.csv")
    countries = pd.read_csv(
        DATA_INTERIM / "matched_cities.csv",
        usecols=["geonameid", "country_code"],
        keep_default_na=False,
    )
    return views.merge(countries, on="geonameid", how="left").sort_values("views", ascending=False)


def select_catalogue(cities, n=CATALOGUE_SIZE, cap=MAX_PER_COUNTRY_IN_CATALOGUE) -> pd.DataFrame:
    """The n most viewed cities, with at most cap from any one country."""
    return cities.groupby("country_code", sort=False).head(cap).head(n)


def main():
    catalogue = select_catalogue(load_views())

    print(
        f"{len(catalogue)} cities across {catalogue['country_code'].nunique()} countries, "
        f"median {int(catalogue['views'].median()):,} views, fewest {int(catalogue['views'].min()):,}"
    )
    counts = catalogue["country_code"].value_counts().head(N_TOP_COUNTRIES)
    print(f"\ncountries with the most cities:\n{counts.to_string()}")
    print(f"\nleast viewed cities in the catalogue:\n{catalogue.tail(N_EDGE).to_string(index=False)}")

    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    catalogue[["geonameid", "title", "country_code", "views"]].to_csv(OUTPUT, index=False)
    print(f"\nsaved to {OUTPUT}")


if __name__ == "__main__":
    main()
