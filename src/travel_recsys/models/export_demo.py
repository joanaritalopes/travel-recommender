import json

import numpy as np

from travel_recsys.config import ACTIVITY_LABELS, ROOT
from travel_recsys.models import content_based as cb
from travel_recsys.models.quizz import (
    answers_to_weights,
    budget_from_answer,
    continent_from_answer,
    load_quiz,
    persona_for,
)

DATA_DIR = ROOT / "docs" / "data"
REFERENCE_PATH = ROOT / "tests" / "js" / "reference_cases.json"
N_REFERENCE_CASES = 30
REFERENCE_K = 30
SEED = 42


def settings() -> dict:
    """The recommender's constants, so the browser uses exactly the same values."""
    return {
        "generality_weight": cb.GENERALITY_WEIGHT,
        "feedback_prior": cb.FEEDBACK_PRIOR,
        "dislike_weight": cb.DISLIKE_WEIGHT,
        "popularity_weight": cb.POPULARITY_WEIGHT,
        "match_percentile": cb.MATCH_PERCENTILE,
        "max_reasons": cb.MAX_REASONS,
        "max_per_country": cb.MAX_PER_COUNTRY,
        "score_decimals": cb.SCORE_DECIMALS,
    }


def city_table(cities) -> dict:
    """Everything the browser needs per city, with the same missing-value handling as the recommender."""
    percentiles = cities[[f"{label}_pct" for label in ACTIVITY_LABELS]].fillna(0.0)
    return {
        "title": cities["title"].tolist(),
        "country": cities["country_code"].tolist(),
        "continent": cities["continent"].tolist(),
        "percentiles": percentiles.to_numpy().tolist(),
        "general": cb.general_level(cities).tolist(),
        "budget_bonus": cb.budget_adjustment(cities, "affordable").tolist(),
        "popularity": cities["popularity"].tolist(),
    }


def reference_cases(cities, embeddings, quiz) -> list[dict]:
    """Random quiz answers and feedback with the Python recommender's results, for checking the JavaScript."""
    rng = np.random.default_rng(SEED)
    positions = {title: i for i, title in enumerate(cities["title"])}
    cases = []
    for _ in range(N_REFERENCE_CASES):
        region_answer = int(rng.integers(len(quiz["region_question"]["options"])))
        answers = [int(rng.integers(len(question["options"]))) for question in quiz["questions"]]
        budget_answer = int(rng.integers(len(quiz["budget_question"]["options"])))
        continent = continent_from_answer(quiz, region_answer)
        weights = answers_to_weights(quiz, answers)
        budget = budget_from_answer(quiz, budget_answer)

        first = cb.recommend(
            cities, embeddings, activity_weights=weights, budget=budget, k=REFERENCE_K, continent=continent,
        )
        n_liked, n_disliked = int(rng.integers(0, 3)), int(rng.integers(0, 2))
        picks = first["title"].to_numpy()[rng.choice(len(first), n_liked + n_disliked, replace=False)]
        liked, disliked = list(picks[:n_liked]), list(picks[n_liked:])

        result = cb.recommend(
            cities, embeddings,
            activity_weights=weights, liked=liked, disliked=disliked, budget=budget, k=REFERENCE_K,
            continent=continent,
        )
        cases.append({
            "region_answer": region_answer,
            "answers": answers,
            "budget_answer": budget_answer,
            "liked": [positions[title] for title in liked],
            "disliked": [positions[title] for title in disliked],
            "persona": persona_for(quiz, weights),
            "expected": [
                [positions[title], score, reason]
                for title, score, reason in zip(result["title"], result["score"], result["reason"])
            ],
        })
    return cases


def write_json(path, data) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as file:
        json.dump(data, file, ensure_ascii=False, separators=(",", ":"))


def main():
    cities, embeddings = cb.load_city_data()
    quiz = load_quiz()

    write_json(DATA_DIR / "cities.json", {
        "labels": ACTIVITY_LABELS,
        "settings": settings(),
        "quiz": quiz,
        "cities": city_table(cities),
        "embedding_dim": embeddings.shape[1],
    })
    np.ascontiguousarray(embeddings, dtype="<f4").tofile(DATA_DIR / "embeddings.bin")
    write_json(REFERENCE_PATH, reference_cases(cities, embeddings, quiz))

    for path in [DATA_DIR / "cities.json", DATA_DIR / "embeddings.bin", REFERENCE_PATH]:
        print(f"{path.relative_to(ROOT)}: {path.stat().st_size / 1e6:.2f} MB")


if __name__ == "__main__":
    main()