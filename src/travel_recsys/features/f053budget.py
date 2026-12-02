import pandas as pd
from tqdm import tqdm
from transformers import pipeline

from travel_recsys.config import ARTIFACTS, DATA_PROCESSED
from travel_recsys.features.f04embeddings import chunk, pick_device
from travel_recsys.features.f050tags import (
    BLOCK_SIZE,
    BUDGET_SECTIONS,
    CHECKPOINT_DIR,
    MAX_CHUNKS_PER_SECTION,
    MODEL_NAME,
    model_short_name,
)

BUDGET_HYPOTHESES = {
    "visiting": ("Visiting this place is {}.", ["affordable", "expensive"]),
    "prices": ("Prices here are {}.", ["low", "high"]),
}
CONFIDENCE_MARGIN = 0.2


def budget_output_path():
    """Where the city-level budget scores for the current model are saved."""
    return ARTIFACTS / f"city_budget_{model_short_name()}.csv"


def chunk_rows(records, offset, sections) -> pd.DataFrame:
    """One row per chunk, with the city's position in the full data and the section it came from."""
    rows = [
        {"city": offset + i, "section": section, "text": piece}
        for i, record in enumerate(records)
        for section in sections
        for piece in chunk(record[section])[:MAX_CHUNKS_PER_SECTION]
    ]
    return pd.DataFrame(rows, columns=["city", "section", "text"])


def score_chunks(classifier, texts, template, labels) -> list[float]:
    """Probability of the second label ('expensive' or 'high') for each chunk."""
    results = classifier(
        texts,
        candidate_labels=labels,
        hypothesis_template=template,
        multi_label=False,
        batch_size=16,
    )
    if isinstance(results, dict):
        results = [results]
    return [dict(zip(r["labels"], r["scores"]))[labels[1]] for r in results]


def chunk_scores(classifier, df, name, template, labels) -> pd.DataFrame:
    """Score every budget chunk block by block, saving each block so an interrupted run can resume."""
    checkpoint_dir = CHECKPOINT_DIR / f"{model_short_name()}_budget_chunks_{name}"
    checkpoint_dir.mkdir(parents=True, exist_ok=True)
    records = df.to_dict("records")

    blocks = []
    for start in tqdm(range(0, len(records), BLOCK_SIZE), desc=f"budget ({name})", unit="block"):
        path = checkpoint_dir / f"block_{start:05d}.csv"
        if path.exists():
            blocks.append(pd.read_csv(path))
            continue
        block = chunk_rows(records[start:start + BLOCK_SIZE], start, BUDGET_SECTIONS)
        block["expensive"] = score_chunks(classifier, block["text"].tolist(), template, labels) if len(block) else []
        block = block[["city", "section", "expensive"]]
        block.to_csv(path, index=False)
        blocks.append(block)

    return pd.concat(blocks, ignore_index=True)


def aggregate(chunks, n_cities, margin=CONFIDENCE_MARGIN) -> pd.DataFrame:
    """Per city: mean over all chunks, mean over confident chunks only, and the number of confident chunks."""
    confident = chunks[(chunks["expensive"] - 0.5).abs() >= margin]
    by_city = pd.DataFrame({
        "mean": chunks.groupby("city")["expensive"].mean(),
        "confident_mean": confident.groupby("city")["expensive"].mean(),
        "n_confident": confident.groupby("city").size(),
    }).reindex(range(n_cities))
    by_city["n_confident"] = by_city["n_confident"].fillna(0).astype(int)
    return by_city


def main():
    df = pd.read_json(DATA_PROCESSED / "city_texts.jsonl", lines=True)
    classifier = pipeline("zero-shot-classification", model=MODEL_NAME, device=pick_device())
    print(f"running {model_short_name()} on {classifier.device} for {len(df)} cities")

    parts = [df[["geonameid", "title"]]]
    for name, (template, labels) in BUDGET_HYPOTHESES.items():
        chunks = chunk_scores(classifier, df, name, template, labels)
        chunks.to_csv(ARTIFACTS / f"budget_chunks_{name}_{model_short_name()}.csv", index=False)
        parts.append(aggregate(chunks, len(df)).add_prefix(f"{name}_"))

    result = pd.concat(parts, axis=1)
    result.to_csv(budget_output_path(), index=False)
    print(f"saved to {budget_output_path()}")


if __name__ == "__main__":
    main()
