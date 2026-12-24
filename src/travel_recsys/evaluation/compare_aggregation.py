import pandas as pd

from travel_recsys.config import ACTIVITY_LABELS, DATA_PROCESSED, REPORTS
from travel_recsys.evaluation.gold_eval import auc, load_gold
from travel_recsys.features.f050tags import AGGREGATIONS, aggregate, chunk_output_path

CHUNK_OPTIONS = [2, 3]
BASELINE = ("max", 2)
MIN_GAIN = 0.03
TIE = 0.01
EXAMPLE_CITY = "Kyoto"
EXAMPLE_LABELS = ["history", "architecture", "museums", "food"]


def versions() -> list[tuple[str, int]]:
    """Every combination to compare, simplest first: fewer chunks, then the order of AGGREGATIONS."""
    return [(method, n) for n in CHUNK_OPTIONS for method in AGGREGATIONS]


def name(version) -> str:
    method, n = version
    return f"{method} ({n})"


def percentiles(chunks, n_cities, version) -> pd.DataFrame:
    """Each city's percentile per label under one version, as the recommender would see it."""
    method, n = version
    return aggregate(chunks, n_cities, method, n).rank(pct=True)


def label_aucs(pct, titles, gold) -> pd.Series:
    """AUC of each label's percentiles against the hand labels."""
    table = pct.assign(title=titles.to_numpy()).merge(gold, on="title", suffixes=("_pct", ""))
    aucs = {}
    for label in ACTIVITY_LABELS:
        known = table[table[label].notna()]
        aucs[label] = auc(known[label].astype(int), known[f"{label}_pct"])
    return pd.Series(aucs)


def choose(overall) -> tuple[str, int]:
    """The decision rule fixed in advance: the best version, only if it beats the baseline clearly, simplest on ties."""
    best = max(overall.values())
    if best - overall[BASELINE] < MIN_GAIN:
        return BASELINE
    return next(version for version in versions() if overall[version] >= best - TIE)


def main():
    chunks = pd.read_csv(chunk_output_path())
    titles = pd.read_json(DATA_PROCESSED / "city_texts.jsonl", lines=True)["title"]
    gold = load_gold()

    results, examples = {}, {}
    for version in versions():
        pct = percentiles(chunks, len(titles), version)
        results[version] = label_aucs(pct, titles, gold)
        examples[name(version)] = pct.loc[titles == EXAMPLE_CITY, EXAMPLE_LABELS].iloc[0]

    table = pd.DataFrame({name(version): aucs for version, aucs in results.items()})
    table.loc["all"] = table.mean()
    overall = {version: table.loc["all", name(version)] for version in versions()}
    winner = choose(overall)

    REPORTS.mkdir(parents=True, exist_ok=True)
    table.to_csv(REPORTS / "aggregation_comparison.csv")

    print("AUC against the hand labels:")
    print(table.round(2).to_string())
    print(f"\n{EXAMPLE_CITY}'s percentiles:")
    print(pd.DataFrame(examples).round(2).to_string())
    print(f"\nbaseline {name(BASELINE)}: {overall[BASELINE]:.3f}, best: {max(overall.values()):.3f}")
    print(f"decision: {name(winner)}")


if __name__ == "__main__":
    main()
