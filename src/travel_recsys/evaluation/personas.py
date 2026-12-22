from collections import defaultdict

import numpy as np
import pandas as pd

from travel_recsys.config import DATA_RAW, REPORTS
from travel_recsys.features.f050tags import ACTIVITY_LABELS
from travel_recsys.models.content_based import TOP_K, load_city_data, recommend

PERSONAS = {
    "Slow Explorer": ["relaxation", "beaches"],
    "Culture Hunter": ["museums", "history", "architecture", "art"],
    "Trail Seeker": ["hiking", "nature"],
    "City Buzz Seeker": ["nightlife", "food", "shopping", "festivals"],
}
CONTRAST_LABELS = {
    "Slow Explorer": "nightlife",
    "Culture Hunter": "beaches",
    "Trail Seeker": "museums",
    "City Buzz Seeker": "hiking",
}
N_HUBS = 10


def tag_vectors(cities) -> np.ndarray:
    """Activity percentile profiles centred on the median and L2-normalised, so the dot product compares shapes."""
    profiles = cities[[f"{label}_pct" for label in ACTIVITY_LABELS]].fillna(0.5).to_numpy() - 0.5
    norms = np.linalg.norm(profiles, axis=1, keepdims=True)
    return profiles / np.where(norms == 0, 1.0, norms)


def load_continents() -> dict[str, str]:
    """Country code to continent code from GeoNames, skipping the header lines that start with '#'."""
    continents = {}
    with open(DATA_RAW / "countryInfo.txt", encoding="utf-8") as file:
        for line in file:
            if line.startswith("#"):
                continue
            fields = line.rstrip("\n").split("\t")
            continents[fields[0]] = fields[8]
    return continents


def persona_weights(labels) -> dict[str, float]:
    """Equal weight on every label of the persona."""
    return {label: 1 / len(labels) for label in labels}


def top_city(cities, label) -> str:
    """The city with the highest percentile for a label."""
    return cities.loc[cities[f"{label}_pct"].idxmax(), "title"]


def continent_share(frame, continents, continent) -> float:
    """Share of a list's cities on the given continent."""
    return frame["country_code"].map(continents).eq(continent).mean()


def list_metrics(top, quiz_top, continents, liked_continent) -> dict:
    """Overlap with the quiz-only list, diversity, and pull towards the liked city's continent."""
    metrics = {
        "overlap_with_quiz": len(set(top["title"]) & set(quiz_top["title"])) / TOP_K,
        "n_countries": top["country_code"].nunique(),
        "n_continents": top["country_code"].map(continents).nunique(),
        "liked_continent_share": np.nan,
        "quiz_continent_share": np.nan,
    }
    if liked_continent:
        metrics["liked_continent_share"] = continent_share(top, continents, liked_continent)
        metrics["quiz_continent_share"] = continent_share(quiz_top, continents, liked_continent)
    return metrics


def evaluate(cities, embeddings, continents) -> tuple[pd.DataFrame, pd.Series]:
    """Every persona under every scenario and similarity source, plus how many personas each city reaches."""
    sources = {"text": embeddings, "tags": tag_vectors(cities)}
    country_of = dict(zip(cities["title"], cities["country_code"]))
    rows = []
    personas_per_city = defaultdict(set)

    for persona, labels in PERSONAS.items():
        weights = persona_weights(labels)
        quiz_top = recommend(cities, embeddings, activity_weights=weights)
        for title in quiz_top["title"]:
            personas_per_city[title].add(persona)
        rows.append({"persona": persona, "scenario": "quiz", "source": "", "liked": ""}
                    | list_metrics(quiz_top, quiz_top, continents, None))

        scenarios = {
            "like_top": quiz_top.loc[0, "title"],
            "like_outside": top_city(cities, CONTRAST_LABELS[persona]),
        }
        for scenario, liked in scenarios.items():
            liked_continent = continents[country_of[liked]]
            for source, vectors in sources.items():
                top = recommend(cities, vectors, activity_weights=weights, liked=[liked])
                for title in top["title"]:
                    personas_per_city[title].add(persona)
                rows.append({"persona": persona, "scenario": scenario, "source": source, "liked": liked}
                            | list_metrics(top, quiz_top, continents, liked_continent))

    reach = pd.Series({title: len(personas) for title, personas in personas_per_city.items()}, name="n_personas")
    return pd.DataFrame(rows), reach.sort_values(ascending=False)


def main():
    cities, embeddings = load_city_data()
    results, reach = evaluate(cities, embeddings, load_continents())

    REPORTS.mkdir(parents=True, exist_ok=True)
    results.to_csv(REPORTS / "persona_evaluation.csv", index=False)

    print(results.round(2).to_string(index=False))
    print(f"\ndistinct cities across all lists: {len(reach)} of {len(cities)}")
    print(f"\ncities reaching the most personas:\n{reach.head(N_HUBS).to_string()}")


if __name__ == "__main__":
    main()
