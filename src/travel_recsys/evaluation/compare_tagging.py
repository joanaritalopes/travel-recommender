import pandas as pd

from travel_recsys.config import ARTIFACTS, REPORTS
from travel_recsys.features.f050tags import ACTIVITY_LABELS, model_short_name, output_path

TOP_K = 20
N_DISAGREEMENTS = 5
REVIEW_LABELS = [
    "beaches", "nightlife", "museums", "history", "architecture", "art",
    "hiking", "nature", "food", "shopping", "festivals", "relaxation",
]

def load_scores() -> pd.DataFrame:
    """Zero-shot and embedding-similarity scores side by side, one row per city."""
    zero_shot = pd.read_csv(output_path(), dtype={"title": str})
    embedding = pd.read_csv(ARTIFACTS / "city_tags_embedding.csv", dtype={"title": str})
    return zero_shot[["geonameid", "title"] + ACTIVITY_LABELS].merge(
        embedding[["geonameid"] + ACTIVITY_LABELS],
        on="geonameid",
        suffixes=("_zs", "_emb"),
    )


def rank_correlation(scores) -> pd.Series:
    """Spearman correlation between the two methods' scores, per label."""
    return pd.Series({
        label: scores[f"{label}_zs"].corr(scores[f"{label}_emb"], method="spearman")
        for label in ACTIVITY_LABELS
    })


def top_k_overlap(scores, k=TOP_K) -> pd.Series:
    """Share of each method's top k cities that the other method also has in its top k, per label."""
    overlaps = {}
    for label in ACTIVITY_LABELS:
        top_zero_shot = set(scores.nlargest(k, f"{label}_zs")["geonameid"])
        top_embedding = set(scores.nlargest(k, f"{label}_emb")["geonameid"])
        overlaps[label] = len(top_zero_shot & top_embedding) / k
    return pd.Series(overlaps)


def disagreements(scores, label, n=N_DISAGREEMENTS) -> pd.DataFrame:
    """Cities ranked very differently by the two methods for one label, compared as percentiles."""
    table = pd.DataFrame({
        "title": scores["title"],
        "zero_shot_pct": scores[f"{label}_zs"].rank(pct=True),
        "embedding_pct": scores[f"{label}_emb"].rank(pct=True),
    })
    table["gap"] = table["zero_shot_pct"] - table["embedding_pct"]
    return pd.concat([table.nlargest(n, "gap"), table.nsmallest(n, "gap")]).round(2)


def main():
    scores = load_scores()
    summary = pd.DataFrame({
        "spearman": rank_correlation(scores),
        f"top_{TOP_K}_overlap": top_k_overlap(scores),
    }).round(2)

    print(f"agreement between zero-shot and embedding similarity ({len(scores)} cities):")
    print(summary.to_string())

    for label in REVIEW_LABELS:
        print(f"\n{label}: biggest disagreements (positive gap = zero-shot ranks the city higher)")
        print(disagreements(scores, label).to_string(index=False))

    REPORTS.mkdir(exist_ok=True)
    out_path = REPORTS / f"tagging_comparison_{model_short_name()}.csv"
    summary.to_csv(out_path, index_label="label")
    print(f"\nsaved to {out_path}")


if __name__ == "__main__":
    main()
