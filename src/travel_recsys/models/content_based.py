from collections import Counter

import numpy as np
import pandas as pd

from travel_recsys.config import (
    ACTIVITY_LABELS,
    ARTIFACTS,
    DATA_INTERIM,
    DATA_RAW,
    TOP_SHARE,
    budget_output_path,
    relative_output_path,
)
from travel_recsys.models.quizz import answers_to_weights, budget_from_answer, load_quiz, persona_for

GENERALITY_WEIGHT = 0.5
FEEDBACK_PRIOR = 12
DISLIKE_WEIGHT = 0.5
BUDGET_WEIGHT = 0.2
POPULARITY_WEIGHT = 0.1
BUDGET_COLUMN = "prices_confident_mean"
BUDGET_COUNT_COLUMN = "prices_n_confident"
MIN_CONFIDENT_CHUNKS = 3
MAX_PER_COUNTRY = 2
MATCH_PERCENTILE = 1 - TOP_SHARE
MAX_REASONS = 3
TOP_K = 10
CONTINENT_OVERRIDES = {"TR": "EU"}
SCORE_DECIMALS = 9


def load_continents(path=DATA_RAW / "countryInfo.txt") -> dict[str, str]:
    """Country code to continent code from GeoNames, with the project's own corrections, such as Turkey in Europe."""
    continents = {}
    with open(path, encoding="utf-8") as file:
        for line in file:
            if line.startswith("#"):
                continue
            fields = line.rstrip("\n").split("\t")
            continents[fields[0]] = fields[8]
    return continents | CONTINENT_OVERRIDES


def load_city_data() -> tuple[pd.DataFrame, np.ndarray]:
    """Every city's percentiles, budget, popularity, country and continent, aligned with the embeddings."""
    embeddings = np.load(ARTIFACTS / "city_embeddings.npy")
    index = pd.read_csv(ARTIFACTS / "city_index.csv", keep_default_na=False)
    tags = pd.read_csv(relative_output_path()).drop(columns="title")
    budget = pd.read_csv(budget_output_path(), usecols=["geonameid", BUDGET_COLUMN, BUDGET_COUNT_COLUMN])
    views = pd.read_csv(DATA_INTERIM / "pageviews.csv", usecols=["geonameid", "views"])
    countries = pd.read_csv(
        DATA_INTERIM / "matched_cities.csv",
        usecols=["geonameid", "country_code"],
        keep_default_na=False,
    )

    cities = (
        index.merge(tags, on="geonameid", how="left")
        .merge(budget, on="geonameid", how="left")
        .merge(views, on="geonameid", how="left")
        .merge(countries, on="geonameid", how="left")
    )
    cities["tags"] = cities["tags"].fillna("")
    cities["popularity"] = cities["views"].rank(pct=True).fillna(0.0)
    cities["continent"] = cities["country_code"].map(load_continents()).fillna("")
    if len(cities) != len(embeddings):
        raise ValueError(f"{len(cities)} cities but {len(embeddings)} embeddings")
    return cities, embeddings


def city_positions(cities, titles) -> list[int]:
    """Row positions of the given city titles, with a clear error for unknown names."""
    positions = []
    for title in titles:
        matches = cities.index[cities["title"] == title]
        if len(matches) == 0:
            raise ValueError(f"city not in the data: {title}")
        positions.append(int(matches[0]))
    return positions


def general_level(cities) -> pd.Series:
    """How all-round a city is: its average percentile over every activity label."""
    return cities[[f"{label}_pct" for label in ACTIVITY_LABELS]].fillna(0.0).mean(axis=1)


def activity_score(cities, activity_weights, generality_weight=GENERALITY_WEIGHT) -> pd.Series:
    """Weighted average percentile over the user's activities, minus a share of how all-round the city is."""
    if not activity_weights:
        return pd.Series(0.0, index=cities.index)
    unknown = set(activity_weights) - set(ACTIVITY_LABELS)
    if unknown:
        raise ValueError(f"unknown activities: {sorted(unknown)}")
    labels = list(activity_weights)
    weights = np.array([activity_weights[label] for label in labels])
    percentiles = cities[[f"{label}_pct" for label in labels]].fillna(0.0).to_numpy()
    with np.errstate(divide="ignore", over="ignore", invalid="ignore"):
        scores = percentiles @ weights / weights.sum()
    if not np.isfinite(scores).all():
        raise ValueError("activity scores contain non-finite values")
    return pd.Series(scores, index=cities.index) - generality_weight * general_level(cities)


def mean_similarity(vectors, positions) -> np.ndarray:
    """Average cosine similarity of every city to the cities at the given positions."""
    with np.errstate(divide="ignore", over="ignore", invalid="ignore"):
        similarities = (vectors @ vectors[positions].T).mean(axis=1)
    if not np.isfinite(similarities).all():
        raise ValueError("similarity scores contain non-finite values")
    return similarities


def similarity_score(cities, vectors, liked, disliked) -> pd.Series:
    """Raw similarity to liked cities, minus a weaker push away from disliked ones."""
    raw = np.zeros(len(cities))
    if liked:
        raw += mean_similarity(vectors, city_positions(cities, liked))
    if disliked:
        raw -= DISLIKE_WEIGHT * mean_similarity(vectors, city_positions(cities, disliked))
    return pd.Series(raw, index=cities.index)


def match_scale(values, reference) -> pd.Series:
    """Rescale values to the mean and spread of reference, so one weight means the same for both."""
    spread = values.std()
    if spread == 0 or reference.std() == 0:
        return values.rank(pct=True)
    return (values - values.mean()) / spread * reference.std() + reference.mean()


def feedback_weight(activity_weights, n_judged, prior=FEEDBACK_PRIOR) -> float:
    """Share of the score given to feedback: grows with the number of judged cities, all of it without a quiz."""
    if not activity_weights:
        return 1.0
    return n_judged / (n_judged + prior)


def budget_adjustment(cities, budget) -> pd.Series:
    """Small bonus for affordable cities when the user asks for it, only where the budget estimate is reliable."""
    if budget == "any":
        return pd.Series(0.0, index=cities.index)
    if budget != "affordable":
        raise ValueError("budget must be 'any' or 'affordable'")
    reliable = cities[BUDGET_COUNT_COLUMN] >= MIN_CONFIDENT_CHUNKS
    cheapness = (0.5 - cities[BUDGET_COLUMN]).where(reliable, 0.0).fillna(0.0)
    return BUDGET_WEIGHT * cheapness


def popularity_bonus(cities, popularity_weight=POPULARITY_WEIGHT) -> pd.Series:
    """A share of each city's page-view percentile, so that among similar matches the better-known city wins."""
    if popularity_weight == 0:
        return pd.Series(0.0, index=cities.index)
    return popularity_weight * cities["popularity"]


def diversify(ranked, k, max_per_country) -> pd.DataFrame:
    """Walk down the ranking and keep cities until k are chosen, with at most max_per_country per country."""
    chosen = []
    per_country = Counter()
    for position, country in zip(ranked.index, ranked["country_code"]):
        if per_country[country] < max_per_country:
            chosen.append(position)
            per_country[country] += 1
        if len(chosen) == k:
            break
    return ranked.loc[chosen]


def explain(row, activity_weights, liked, budget) -> str:
    """The city's strongest matches for this user, plus similarity and budget when they apply."""
    strengths = sorted(
        (label for label in activity_weights if row[f"{label}_pct"] >= MATCH_PERCENTILE),
        key=lambda label: activity_weights[label] * row[f"{label}_pct"],
        reverse=True,
    )
    reasons = strengths[:MAX_REASONS]
    if liked and row["similarity_pct"] >= MATCH_PERCENTILE:
        reasons.append(f"similar to {', '.join(liked)}")
    if budget == "affordable" and row["budget_bonus"] > 0:
        reasons.append("affordable")
    return ", ".join(reasons)


def recommend(
    cities, vectors, activity_weights=None, liked=(), disliked=(), budget="any", k=TOP_K,
    generality_weight=GENERALITY_WEIGHT, feedback_prior=FEEDBACK_PRIOR, continent=None,
    popularity_weight=POPULARITY_WEIGHT,
) -> pd.DataFrame:
    """Top k cities for a user, with scores and reasons; vectors decide what 'similar' means."""
    activity_weights = activity_weights or {}
    liked, disliked = list(liked), list(disliked)
    if not activity_weights and not (liked or disliked):
        raise ValueError("give activity weights, liked cities or disliked cities")
    if continent and continent not in set(cities["continent"]):
        raise ValueError(f"no cities on continent: {continent}")

    similarity_weight = feedback_weight(activity_weights, len(liked) + len(disliked), feedback_prior)

    scored = cities.copy()
    scored["activity"] = activity_score(cities, activity_weights, generality_weight)
    raw_similarity = similarity_score(cities, vectors, liked, disliked)
    scored["similarity_pct"] = raw_similarity.rank(pct=True)
    scored["similarity"] = match_scale(raw_similarity, scored["activity"])
    scored["budget_bonus"] = budget_adjustment(cities, budget)
    scored["score"] = (
        (1 - similarity_weight) * scored["activity"]
        + similarity_weight * scored["similarity"]
        + scored["budget_bonus"]
        + popularity_bonus(cities, popularity_weight)
    ).round(SCORE_DECIMALS)

    judged = set(liked) | set(disliked)
    candidates = scored[~scored["title"].isin(judged)]
    if continent:
        candidates = candidates[candidates["continent"] == continent]
    ranked = candidates.sort_values("score", ascending=False, kind="stable")
    top = diversify(ranked, k, MAX_PER_COUNTRY)
    top["reason"] = top.apply(lambda row: explain(row, activity_weights, liked, budget), axis=1)
    return top[["title", "country_code", "score", "reason"]].round(3).reset_index(drop=True)


def main():
    cities, embeddings = load_city_data()
    quiz = load_quiz()

    weights = answers_to_weights(quiz, [0, 1, 0, 0, 1, 1])
    budget = budget_from_answer(quiz, 0)
    print(f"persona: {persona_for(quiz, weights)}")
    print(f"weights: { {label: round(w, 2) for label, w in weights.items()} }")
    print(f"budget: {budget}\n")

    first = recommend(cities, embeddings, activity_weights=weights, budget=budget)
    print(first.to_string(index=False))

    print("\nsame answers, Europe only:")
    europe = recommend(cities, embeddings, activity_weights=weights, budget=budget, continent="EU")
    print(europe.to_string(index=False))

    liked, disliked = ["Da Nang"], ["Sydney"]
    print(f"\nafter liking {liked} and disliking {disliked}:")
    second = recommend(
        cities, embeddings,
        activity_weights=weights, liked=liked, disliked=disliked, budget=budget,
    )
    print(second.to_string(index=False))


if __name__ == "__main__":
    main()