import pandas as pd

from travel_recsys.config import ACTIVITY_LABELS, TOP_SHARE, relative_output_path
from travel_recsys.features.f050tags import (
    CHUNKS_USED,
    MAX_TAGS,
    TAG_THRESHOLD,
    aggregate,
    chunk_output_path,
    output_path,
)

EXAMPLE_CITIES = ["Lisbon", "Paris", "Kyoto", "Bangkok", "Zurich", "Pokhara"]


def label_percentiles(scores) -> pd.DataFrame:
    """Each city's percentile rank per label, from 0 (lowest score) to 1 (highest)."""
    return scores[ACTIVITY_LABELS].rank(pct=True)


def strongest_chunks(n_cities) -> pd.DataFrame:
    """Each city's single strongest chunk per label: the evidence that a label applies at all."""
    chunks = pd.read_csv(chunk_output_path())
    return aggregate(chunks, n_cities, method="max", chunks_used=CHUNKS_USED)


def eligible_labels(percentiles, evidence) -> pd.DataFrame:
    """True where a city is in the top TOP_SHARE for a label and its strongest chunk is at least TAG_THRESHOLD."""
    return (percentiles >= 1 - TOP_SHARE) & (evidence[ACTIVITY_LABELS] >= TAG_THRESHOLD)


def relative_tags(percentiles, eligible) -> pd.Series:
    """Eligible labels per city, ordered by how much the city stands out, at most MAX_TAGS."""
    ranked = percentiles.where(eligible)
    return ranked.apply(
        lambda row: ", ".join(row.dropna().sort_values(ascending=False).head(MAX_TAGS).index),
        axis=1,
    )


def main():
    scores = pd.read_csv(output_path(), dtype={"title": str})
    percentiles = label_percentiles(scores)
    eligible = eligible_labels(percentiles, strongest_chunks(len(scores)))

    result = pd.concat([scores[["geonameid", "title"]], percentiles.add_suffix("_pct").round(3)], axis=1)
    result["tags"] = relative_tags(percentiles, eligible)
    result.to_csv(relative_output_path(), index=False)

    print("share of cities tagged per label:")
    print(eligible.mean().round(2).to_string())
    print("\nnumber of tags per city:")
    print(eligible.sum(axis=1).value_counts().sort_index().to_string())
    print("\nexamples:")
    print(result.loc[result["title"].isin(EXAMPLE_CITIES), ["title", "tags"]].to_string(index=False))
    print(f"\nsaved to {relative_output_path()}")


if __name__ == "__main__":
    main()
