import time
from urllib.parse import quote

import pandas as pd
import requests
from tqdm import tqdm

from travel_recsys.config import DATA_INTERIM

API = (
    "https://wikimedia.org/api/rest_v1/metrics/pageviews/per-article/"
    "en.wikivoyage/all-access/user/{title}/monthly/{start}/{end}"
)
START, END = "20241201", "20261130"
HEADERS = {"User-Agent": "travel-recommender (https://github.com/joanaritalopes/travel-recommender)"}
PAUSE_SECONDS = 0.1
RETRY_SECONDS = 5
OUTPUT = DATA_INTERIM / "pageviews.csv"


def request_views(session, url):
    """One API call, waiting and retrying once if the API asks to slow down."""
    response = session.get(url, headers=HEADERS, timeout=30)
    if response.status_code == 429:
        time.sleep(RETRY_SECONDS)
        response = session.get(url, headers=HEADERS, timeout=30)
    return response


def yearly_views(session, title) -> int:
    """Total page views of a Wikivoyage article over the chosen months; 0 if none were recorded."""
    url = API.format(title=quote(title.replace(" ", "_"), safe=""), start=START, end=END)
    response = request_views(session, url)
    if response.status_code == 404:
        return 0
    response.raise_for_status()
    return sum(item["views"] for item in response.json()["items"])


def main():
    cities = pd.read_csv(DATA_INTERIM / "matched_cities.csv", keep_default_na=False)[["geonameid", "title"]]
    views = []
    with requests.Session() as session:
        for title in tqdm(cities["title"], desc="page views"):
            views.append(yearly_views(session, title))
            time.sleep(PAUSE_SECONDS)

    cities["views"] = views
    cities.to_csv(OUTPUT, index=False)
    print(cities.nlargest(30, "views").to_string(index=False))


if __name__ == "__main__":
    main()
