from collections import Counter
from itertools import product

import numpy as np
import pandas as pd

from travel_recsys.config import REPORTS
from travel_recsys.evaluation.personas import (
    CONTRAST_LABELS,
    PERSONAS,
    continent_share,
    load_continents,
    persona_weights,
    top_city,
)
from travel_recsys.models.content_based import TOP_K, activity_score, load_city_data, recommend
from travel_recsys.models.quizz import answers_to_weights, load_quiz

GENERALITY_WEIGHTS = [0.0, 0.25, 0.5, 0.75, 1.0]
FEEDBACK_PRIORS = [6, 12, 24, 48]
BUDGETS = ["any", "affordable"]


def all_quiz_weights(quiz) -> list[dict[str, float]]:
    """Activity weights for every possible combination of quiz answers."""
    combinations = product([0, 1], repeat=len(quiz["questions"]))
    return [answers_to_weights(quiz, list(answers)) for answers in combinations]


def coverage_row(cities, embeddings, quiz_weights, generality_weight) -> dict:
    """Coverage and relevance of the first lists across every quiz answer and budget."""
    counts = Counter()
    matches = []
    for weights in quiz_weights:
        match = activity_score(cities, weights, generality_weight=0.0)
        for budget in BUDGETS:
            top = recommend(
                cities, embeddings,
                activity_weights=weights, budget=budget, generality_weight=generality_weight,
            )
            counts.update(top["title"])
            matches.append(match[cities["title"].isin(top["title"])].mean())

    leader, leader_count = counts.most_common(1)[0]
    return {
        "generality_weight": generality_weight,
        "distinct_cities": len(counts),
        "most_common_city": leader,
        "most_common_share": leader_count / (len(quiz_weights) * len(BUDGETS)),
        "mean_match": np.mean(matches),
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
    quiz_weights = all_quiz_weights(load_quiz())
    continents = load_continents()

    generality = pd.DataFrame(
        [coverage_row(cities, embeddings, quiz_weights, weight) for weight in GENERALITY_WEIGHTS]
    )
    feedback = pd.DataFrame(
        [feedback_row(cities, embeddings, continents, prior) for prior in FEEDBACK_PRIORS]
    )

    REPORTS.mkdir(parents=True, exist_ok=True)
    generality.to_csv(REPORTS / "tuning_generality.csv", index=False)
    feedback.to_csv(REPORTS / "tuning_feedback.csv", index=False)

    print(generality.round(3).to_string(index=False))
    print()
    print(feedback.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
