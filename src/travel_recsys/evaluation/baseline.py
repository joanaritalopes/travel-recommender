from collections import Counter, defaultdict

import numpy as np
import pandas as pd

from travel_recsys.config import ACTIVITY_LABELS, REPORTS
from travel_recsys.evaluation.tuning import all_quiz_weights, load_population
from travel_recsys.models.content_based import (
    GENERALITY_WEIGHT,
    MAX_PER_COUNTRY,
    POPULARITY_WEIGHT,
    TOP_K,
    activity_score,
    diversify,
    load_city_data,
    recommend,
)
from travel_recsys.models.quizz import load_quiz


def tag_matrix(cities) -> pd.DataFrame:
    """1 where a city carries the label among its relative tags, 0 otherwise."""
    return pd.DataFrame(
        {label: cities["tags"].str.contains(rf"\b{label}\b").astype(int) for label in ACTIVITY_LABELS},
        index=cities.index,
    )


def tag_share(tags, weights) -> pd.Series:
    """Weighted share of the user's activities a city is tagged with, from 0 to 1."""
    weight_series = pd.Series(weights)
    return tags[weight_series.index].mul(weight_series, axis=1).sum(axis=1) / weight_series.sum()


def top_by(cities, scores, population) -> pd.DataFrame:
    """Top cities by score, ties broken by population, with the recommender's cap per country."""
    ranked = cities.assign(score=scores.to_numpy(), population=population.to_numpy())
    ranked = ranked.sort_values(["score", "population"], ascending=False)
    return diversify(ranked, TOP_K, MAX_PER_COUNTRY)


def method_lists(
    cities, embeddings, population, tags, weights,
    generality_weight=GENERALITY_WEIGHT, popularity_weight=POPULARITY_WEIGHT,
) -> dict[str, list[str]]:
    """The ten cities each method recommends for one set of quiz weights."""
    no_preference = pd.Series(0.0, index=cities.index)
    return {
        "popularity": top_by(cities, no_preference, population)["title"].tolist(),
        "tag_count": top_by(cities, tag_share(tags, weights), population)["title"].tolist(),
        "recommender": recommend(
            cities, embeddings, activity_weights=weights,
            generality_weight=generality_weight, popularity_weight=popularity_weight,
        )["title"].tolist(),
    }


def evaluate(cities, embeddings, population, quiz_weights) -> pd.DataFrame:
    """Coverage, two relevance measures and typical city size for each method across all quiz answers."""
    tags = tag_matrix(cities)
    counts = defaultdict(Counter)
    matches, shares, populations = defaultdict(list), defaultdict(list), defaultdict(list)

    for weights in quiz_weights:
        match = activity_score(cities, weights, generality_weight=0.0)
        share = tag_share(tags, weights)
        for method, titles in method_lists(cities, embeddings, population, tags, weights).items():
            selected = cities["title"].isin(titles)
            counts[method].update(titles)
            matches[method].append(match[selected].mean())
            shares[method].append(share[selected].mean())
            populations[method].extend(population.loc[titles].tolist())

    rows = []
    for method, method_counts in counts.items():
        leader, leader_count = method_counts.most_common(1)[0]
        rows.append({
            "method": method,
            "distinct_cities": len(method_counts),
            "most_common_city": leader,
            "most_common_share": leader_count / len(quiz_weights),
            "mean_match": np.mean(matches[method]),
            "tag_share": np.mean(shares[method]),
            "median_population": np.median(populations[method]),
        })
    return pd.DataFrame(rows)


def main():
    cities, embeddings = load_city_data()
    population = load_population(cities)
    results = evaluate(cities, embeddings, population, all_quiz_weights(load_quiz()))

    REPORTS.mkdir(parents=True, exist_ok=True)
    results.to_csv(REPORTS / "baseline_comparison.csv", index=False)
    print(results.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
