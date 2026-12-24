from collections import Counter
from itertools import product

import numpy as np
import pandas as pd

from travel_recsys.config import DATA_INTERIM, REPORTS
from travel_recsys.evaluation.personas import (
    CONTRAST_LABELS,
    PERSONAS,
    continent_share,
    load_continents,
    persona_weights,
    top_city,
)
from travel_recsys.models.content_based import (
    GENERALITY_WEIGHT,
    POPULARITY_WEIGHT,
    TOP_K,
    activity_score,
    load_city_data,
    recommend,
)
from travel_recsys.models.quizz import answers_to_weights, load_quiz

GENERALITY_WEIGHTS = [0.0, 0.25, 0.5, 0.75, 1.0]
FEEDBACK_PRIORS = [6, 12, 24, 48]
POPULARITY_WEIGHTS = [0.0, 0.05, 0.1, 0.2, 0.3]
MIN_DISTINCT_CITIES = 300
BUDGETS = ["any", "affordable"]
N_QUIZ_SAMPLE = 512
SEED = 42


def all_quiz_weights(quiz, n_sample=N_QUIZ_SAMPLE, seed=SEED) -> list[dict[str, float]]:
    """Activity weights for every combination of quiz answers, or a fixed random sample when there are too many."""
    combos = list(product(*[range(len(q["options"])) for q in quiz["questions"]]))
    if len(combos) > n_sample:
        rng = np.random.default_rng(seed)
        picked = np.sort(rng.choice(len(combos), size=n_sample, replace=False))
        combos = [combos[i] for i in picked]
    return [answers_to_weights(quiz, list(answers)) for answers in combos]


def load_population(cities) -> pd.Series:
    """GeoNames population of every city, indexed by title."""
    population = pd.read_csv(DATA_INTERIM / "selected_cities.csv", usecols=["geonameid", "population"])
    merged = cities[["geonameid"]].merge(population, on="geonameid", how="left")
    return pd.Series(merged["population"].to_numpy(), index=cities["title"])


def coverage_row(
    cities, embeddings, population, group, weight_sets, budgets, generality_weight,
    popularity_weight=POPULARITY_WEIGHT,
) -> dict:
    """Coverage, relevance, typical city size and fame of the first lists for one group of users."""
    popularity = cities.set_index("title")["popularity"]
    counts = Counter()
    matches, populations, fame = [], [], []
    for weights in weight_sets:
        match = activity_score(cities, weights, generality_weight=0.0)
        for budget in budgets:
            top = recommend(
                cities, embeddings,
                activity_weights=weights, budget=budget,
                generality_weight=generality_weight, popularity_weight=popularity_weight,
            )
            counts.update(top["title"])
            matches.append(match[cities["title"].isin(top["title"])].mean())
            populations.extend(population.loc[top["title"]].tolist())
            fame.extend(popularity.loc[top["title"]].tolist())

    leader, leader_count = counts.most_common(1)[0]
    return {
        "group": group,
        "generality_weight": generality_weight,
        "popularity_weight": popularity_weight,
        "distinct_cities": len(counts),
        "most_common_city": leader,
        "most_common_share": leader_count / (len(weight_sets) * len(budgets)),
        "mean_match": np.mean(matches),
        "median_population": np.median(populations),
        "mean_popularity": np.mean(fame),
    }


def feedback_row(cities, embeddings, continents, feedback_prior) -> dict:
    """Overlap with the quiz list and regional pull after one like, across every persona and like scenario."""
    country_of = dict(zip(cities["title"], cities["country_code"]))
    overlaps, pulls = [], []
    for persona, labels in PERSONAS.items():
        weights = persona_weights(labels)
        quiz_top = recommend(cities, embeddings, activity_weights=weights)
        for liked in [quiz_top.loc[0, "title"], top_city(cities, CONTRAST_LABELS[persona])]:
            top = recommend(
                cities, embeddings,
                activity_weights=weights, liked=[liked], feedback_prior=feedback_prior,
            )
            continent = continents[country_of[liked]]
            overlaps.append(len(set(top["title"]) & set(quiz_top["title"])) / TOP_K)
            pulls.append(
                continent_share(top, continents, continent) - continent_share(quiz_top, continents, continent)
            )

    return {
        "feedback_prior": feedback_prior,
        "weight_after_one_like": 1 / (1 + feedback_prior),
        "mean_overlap": np.mean(overlaps),
        "min_overlap": np.min(overlaps),
        "mean_pull": np.mean(pulls),
    }


def main():
    cities, embeddings = load_city_data()
    population = load_population(cities)
    continents = load_continents()
    quiz_weights = all_quiz_weights(load_quiz())
    groups = {
        "quiz": (quiz_weights, BUDGETS),
        "personas": ([persona_weights(labels) for labels in PERSONAS.values()], ["any"]),
    }

    generality = pd.DataFrame([
        coverage_row(cities, embeddings, population, group, weight_sets, budgets, weight)
        for group, (weight_sets, budgets) in groups.items()
        for weight in GENERALITY_WEIGHTS
    ])
    reference = generality.groupby("group")["mean_match"].transform("first")
    generality["match_change"] = generality["mean_match"] / reference - 1

    feedback = pd.DataFrame(
        [feedback_row(cities, embeddings, continents, prior) for prior in FEEDBACK_PRIORS]
    )

    popularity = pd.DataFrame([
        coverage_row(cities, embeddings, population, "quiz", quiz_weights, BUDGETS, GENERALITY_WEIGHT, weight)
        for weight in POPULARITY_WEIGHTS
    ])
    popularity["match_change"] = popularity["mean_match"] / popularity["mean_match"].iloc[0] - 1

    REPORTS.mkdir(parents=True, exist_ok=True)
    generality.to_csv(REPORTS / "tuning_generality.csv", index=False)
    feedback.to_csv(REPORTS / "tuning_feedback.csv", index=False)
    popularity.to_csv(REPORTS / "tuning_popularity.csv", index=False)

    print(f"median population of all cities: {population.median():,.0f}")
    print(f"generality sweep with popularity weight {POPULARITY_WEIGHT}:\n")
    print(generality.drop(columns=["popularity_weight", "mean_popularity"]).round(3).to_string(index=False))
    print()
    print(feedback.round(3).to_string(index=False))
    print(
        f"\npopularity bonus (quiz users, generality weight {GENERALITY_WEIGHT}; "
        f"needs {MIN_DISTINCT_CITIES}+ cities):"
    )
    print(popularity.drop(columns=["group", "generality_weight"]).round(3).to_string(index=False))


if __name__ == "__main__":
    main()
