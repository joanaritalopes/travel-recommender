import json
import time

import pandas as pd
from tqdm import tqdm

from travel_recsys.config import DATA_PROCESSED, DATA_RAW
from travel_recsys.data.d02wikivoyage import PAUSE, query

OUTPUT = DATA_RAW / "wikivoyage_pages.jsonl"


def fetch_text(title) -> str:
    """Download the plain-text content of one Wikivoyage page."""
    result = query({"titles": title, "prop": "extracts", "explaintext": 1})
    return result["pages"][0].get("extract", "")


def main():
    catalogue = pd.read_csv(DATA_PROCESSED / "catalogue.csv", keep_default_na=False)
    with open(OUTPUT, "w", encoding="utf-8") as file:
        for geonameid, title in tqdm(zip(catalogue["geonameid"], catalogue["title"]), total=len(catalogue)):
            record = {"geonameid": int(geonameid), "title": title, "text": fetch_text(title)}
            file.write(json.dumps(record, ensure_ascii=False) + "\n")
            time.sleep(PAUSE)
    print(f"{len(catalogue)} pages saved to {OUTPUT}")


if __name__ == "__main__":
    main()
