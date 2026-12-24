from collections import defaultdict

import numpy as np
import pandas as pd

from travel_recsys.config import ACTIVITY_LABELS, REPORTS
from travel_recsys.evaluation.baseline import method_lists, tag_matrix
from travel_recsys.evaluation.gold_sample import LABELS_PATH
from travel_recsys.evaluation.tuning import POPULARITY_WEIGHTS, all_quiz_weights, load_population
from travel_recsys.models.content_based import GENERALITY_WEIGHT, POPULARITY_WEIGHT, load_city_data
from travel_recsys.models.quizz import load_quiz

WEIGHTS_TO_CHECK = [0.0, 0.25, 0.5]


def load_gold() -> pd.DataFrame:
    """Hand labels: 1 or 0 per city and activity, NaN where unsure."""
    return pd.read_csv(LABELS_PATH, usecols=["title"] + ACTIVITY_LABELS)


def ratio(numerator, denominator) -> float:
    """Division that gives NaN instead of an error when the denominator is zero."""
    return numerator / denominator if denominator else np.nan


def auc(truth, scores) -> float:
    """Probability that a random positive city scores higher than a random negative one."""
    n_pos = int(truth.sum())
    n_neg = len(truth) - n_pos
    if n_pos == 0 or n_neg == 0:
        return np.nan
    ranks = scores.rank()
    return (ranks[truth == 1].sum() - n_pos * (n_pos + 1) / 2) / (n_pos * n_neg)


def tag_accuracy(cities, gold) -> pd.DataFrame:
    """Precision, recall and AUC of each activity label against the hand labels."""
    tags = tag_matrix(cities).add_suffix("_tag").assign(title=cities["title"])
    percentiles = cities[["title"] + [f"{label}_pct" for label in ACTIVITY_LABELS]]
    merged = gold.merge(tags, on="title").merge(percentiles, on="title")

    rows = []
    for label in ACTIVITY_LABELS:
        known = merged[merged[label].notna()]
        truth = known[label].astype(int)
        predicted = known[f"{label}_tag"]
        hits = int((truth & predicted).sum())
        rows.append({
            "label": label,
            "n": len(known),
            "base_rate": truth.mean(),
            "precision": ratio(hits, predicted.sum()),
            "recall": ratio(hits, truth.sum()),
            "auc": auc(truth, known[f"{label}_pct"]),
            "hits": hits,
            "predicted": int(predicted.sum()),
            "positives": int(truth.sum()),
        })

    results = pd.DataFrame(rows)
    totals = results[["hits", "predicted", "positives", "n"]].sum()
    overall = {
        "label": "all",
        "n": totals["n"],
        "base_rate": totals["positives"] / totals["n"],
        "precision": ratio(totals["hits"], totals["predicted"]),
        "recall": ratio(totals["hits"], totals["positives"]),
        "auc": results["auc"].mean(),
    }
    return pd.concat([results, pd.DataFrame([overall])], ignore_index=True).drop(
        columns=["hits", "predicted", "positives"]
    )


def gold_relevance(labels, weights) -> float:
    """Weighted share of the user's activities that the hand labels say a city offers."""
    known = {label: weight for label, weight in weights.items() if pd.notna(labels[label])}
    if not known:
        return np.nan
    return sum(weight * labels[label] for label, weight in known.items()) / sum(known.values())


def method_comparison(
    cities, embeddings, gold, quiz_weights,
    generality_weight=GENERALITY_WEIGHT, popularity_weight=POPULARITY_WEIGHT,
) -> pd.DataFrame:
    """Hand-label relevance of the cities only one method recommends, across all quiz answers."""
    gold_by_title = gold.set_index("title")
    gold_titles = set(gold_by_title.index)
    tags = tag_matrix(cities)
    population = load_population(cities)
    scores, judged = defaultdict(list), defaultdict(set)

    for weights in quiz_weights:
        for title in gold_titles:
            scores["any_gold_city"].append(gold_relevance(gold_by_title.loc[title], weights))
            judged["any_gold_city"].add(title)

        lists = method_lists(cities, embeddings, population, tags, weights, generality_weight, popularity_weight)
        recommender, tag_count = set(lists["recommender"]), set(lists["tag_count"])
        for method, own, other in [("recommender", recommender, tag_count), ("tag_count", tag_count, recommender)]:
            for title in (own - other) & gold_titles:
                scores[method].append(gold_relevance(gold_by_title.loc[title], weights))
                judged[method].add(title)

    return pd.DataFrame([
        {
            "method": method,
            "judged_picks": int(np.sum(~np.isnan(scores[method]))),
            "distinct_cities": len(judged[method]),
            "gold_relevance": np.nanmean(scores[method]),
        }
        for method in ["recommender", "tag_count", "any_gold_city"]
    ])


def sweep(cities, embeddings, gold, quiz_weights, setting, values) -> pd.DataFrame:
    """The method comparison for each value of one setting, with the other at its current value."""
    rows = []
    for value in values:
        comparison = method_comparison(cities, embeddings, gold, quiz_weights, **{setting: value})
        rows.append(comparison.assign(**{setting: value}))
    return pd.concat(rows).pivot(index=setting, columns="method", values=["gold_relevance", "distinct_cities"])


def main():
    cities, embeddings = load_city_data()
    gold = load_gold()
    quiz_weights = all_quiz_weights(load_quiz())

    accuracy = tag_accuracy(cities, gold)
    comparison = method_comparison(cities, embeddings, gold, quiz_weights)

    REPORTS.mkdir(parents=True, exist_ok=True)
    accuracy.to_csv(REPORTS / "gold_tag_accuracy.csv", index=False)
    comparison.to_csv(REPORTS / "gold_method_comparison.csv", index=False)

    print(accuracy.round(2).to_string(index=False))
    print()
    print(comparison.round(3).to_string(index=False))

    print("\nmethod comparison by generality weight:")
    print(sweep(cities, embeddings, gold, quiz_weights, "generality_weight", WEIGHTS_TO_CHECK).round(3).to_string())
    print("\nmethod comparison by popularity weight:")
    print(sweep(cities, embeddings, gold, quiz_weights, "popularity_weight", POPULARITY_WEIGHTS).round(3).to_string())


if __name__ == "__main__":
    main()
