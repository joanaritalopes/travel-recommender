import shutil
from collections import Counter

import pandas as pd

from travel_recsys.config import ACTIVITY_LABELS, ROOT
from travel_recsys.evaluation.baseline import method_lists, tag_matrix
from travel_recsys.evaluation.tuning import all_quiz_weights, load_population
from travel_recsys.models.content_based import load_city_data
from travel_recsys.models.quizz import load_quiz

FAMOUS_CITIES = [
    "Rome", "Florence", "Vienna", "Prague", "Barcelona", "Lisbon", "Amsterdam", "Edinburgh",
    "Dubrovnik", "Reykjavík", "Istanbul", "Marrakech", "Cape Town", "Kyoto", "Bangkok",
    "Sydney", "Rio de Janeiro", "Cuzco", "New Orleans",
]
N_PER_METHOD = 10
SEED = 42
GOLD_DIR = ROOT / "data" / "gold"
LABELS_PATH = GOLD_DIR / "gold_labels.csv"
GROUPS_PATH = GOLD_DIR / "gold_groups.csv"
BACKUP_PATH = GOLD_DIR / "gold_labels_1608.csv"


def disagreement_counts(cities, embeddings, population, quiz_weights) -> tuple[Counter, Counter]:
    """How often each city is recommended by one method but not the other, across all quiz answers."""
    tags = tag_matrix(cities)
    only_recommender, only_tag_count = Counter(), Counter()
    for weights in quiz_weights:
        lists = method_lists(cities, embeddings, population, tags, weights)
        recommender, tag_count = set(lists["recommender"]), set(lists["tag_count"])
        only_recommender.update(recommender - tag_count)
        only_tag_count.update(tag_count - recommender)
    return only_recommender, only_tag_count


def pick(counter, n, taken) -> list[str]:
    """The n most frequent cities in the counter that haven't been picked yet."""
    picked = []
    for title, _ in counter.most_common():
        if title not in taken:
            picked.append(title)
            taken.add(title)
        if len(picked) == n:
            break
    return picked


def labelled_rows(path) -> pd.DataFrame:
    """Rows of an existing label file that have been labelled; an empty cell in them means unclear."""
    if not path.exists():
        return pd.DataFrame(columns=["title", *ACTIVITY_LABELS])
    previous = pd.read_csv(path, keep_default_na=False, dtype=str)
    labelled = (previous[ACTIVITY_LABELS] != "").any(axis=1)
    return previous.loc[labelled, ["title", *ACTIVITY_LABELS]]


def main():
    GOLD_DIR.mkdir(parents=True, exist_ok=True)
    if LABELS_PATH.exists() and not BACKUP_PATH.exists():
        shutil.copy(LABELS_PATH, BACKUP_PATH)
    previous = labelled_rows(LABELS_PATH)

    cities, embeddings = load_city_data()
    available = set(cities["title"])
    famous = [title for title in FAMOUS_CITIES if title in available]
    missing = [title for title in FAMOUS_CITIES if title not in available]
    if missing:
        print(f"famous cities not in the data: {missing}")

    only_recommender, only_tag_count = disagreement_counts(
        cities, embeddings, load_population(cities), all_quiz_weights(load_quiz())
    )
    taken = set(famous)
    groups = pd.DataFrame(
        [(title, "famous") for title in famous]
        + [(title, "only_recommender") for title in pick(only_recommender, N_PER_METHOD, taken)]
        + [(title, "only_tag_count") for title in pick(only_tag_count, N_PER_METHOD, taken)],
        columns=["title", "group"],
    )

    countries = dict(zip(cities["title"], cities["country_code"]))
    labels = groups[["title"]].sample(frac=1, random_state=SEED).reset_index(drop=True)
    labels.insert(1, "country_code", labels["title"].map(countries))
    labels = labels.merge(previous, on="title", how="left")
    labels[ACTIVITY_LABELS] = labels[ACTIVITY_LABELS].fillna("")
    to_label = (labels[ACTIVITY_LABELS] == "").all(axis=1)

    groups.to_csv(GROUPS_PATH, index=False)
    labels.to_csv(LABELS_PATH, index=False)
    print(f"{len(labels)} cities in {LABELS_PATH}: {len(labels) - to_label.sum()} reused, {to_label.sum()} to label")
    print(labels.loc[to_label, ["title", "country_code"]].to_string(index=False))


if __name__ == "__main__":
    main()