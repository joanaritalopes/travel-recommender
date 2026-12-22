import pandas as pd

from travel_recsys.features.f053budget import BUDGET_HYPOTHESES, budget_output_path

BUDGET_CHECK_CITIES = ["Zurich", "Geneva", "Oslo", "Lisbon", "Mexico City", "Kraków", "Bangkok", "Hanoi"]
N_EXTREMES = 10


def score_columns() -> list[str]:
    """All city-level budget score columns: two aggregations for each hypothesis."""
    return [f"{name}_{method}" for name in BUDGET_HYPOTHESES for method in ("mean", "confident_mean")]


def known_cities(budget, columns) -> pd.DataFrame:
    """Budget scores of well-known cities for every method, side by side."""
    missing = sorted(set(BUDGET_CHECK_CITIES) - set(budget["title"]))
    if missing:
        print(f"not in the data: {missing}")
    found = budget[budget["title"].isin(BUDGET_CHECK_CITIES)]
    return found[["title"] + columns].round(2)


def extremes(budget, column, n=N_EXTREMES) -> pd.DataFrame:
    """The n most expensive and n most affordable cities for one method."""
    ranked = budget.dropna(subset=[column])
    return pd.DataFrame({
        "most expensive": ranked.nlargest(n, column)["title"].tolist(),
        "most affordable": ranked.nsmallest(n, column)["title"].tolist(),
    })


def main():
    budget = pd.read_csv(budget_output_path(), dtype={"title": str})
    columns = score_columns()

    print("known cities:")
    print(known_cities(budget, columns).to_string(index=False))

    for name in BUDGET_HYPOTHESES:
        no_evidence = (budget[f"{name}_n_confident"] == 0).mean()
        print(f"\n{name}: {no_evidence:.0%} of cities have no confident chunks")

    for column in columns:
        print(f"\n{column}:")
        print(extremes(budget, column).to_string(index=False))


if __name__ == "__main__":
    main()
