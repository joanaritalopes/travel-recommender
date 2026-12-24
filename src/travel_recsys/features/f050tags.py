import pandas as pd
from tqdm import tqdm
from transformers import pipeline

from travel_recsys.config import ACTIVITY_LABELS, ARTIFACTS, DATA_PROCESSED, MODEL_NAME, model_short_name
from travel_recsys.features.f04embeddings import chunk, pick_device

ACTIVITY_SECTIONS = ["intro", "understand", "see", "do", "eat", "drink", "buy"]
ACTIVITY_TEMPLATE = "This place is good for {}."

SCORED_CHUNKS_PER_SECTION = 3
CHUNKS_USED = 2
TAG_THRESHOLD = 0.75
MAX_TAGS = 5

AGGREGATIONS = ["max", "top3_mean", "share_above"]
AGGREGATION = "top3_mean"
TOP_N_CHUNKS = 3
SHARE_THRESHOLD = 0.9

BLOCK_SIZE = 50
CHECKPOINT_DIR = ARTIFACTS / "tag_checkpoints"


def output_path():
    """Where the final tag table for the current model is saved."""
    return ARTIFACTS / f"city_tags_{model_short_name()}.csv"


def chunk_output_path():
    """Where the score of every chunk for the current model is saved."""
    return ARTIFACTS / f"chunk_scores_{model_short_name()}.csv"


def score_block(classifier, records, offset) -> pd.DataFrame:
    """Score every chunk of one block of cities: one row per chunk, with its city, section and position."""
    rows = [
        (offset + i, section, position, piece)
        for i, record in enumerate(records)
        for section in ACTIVITY_SECTIONS
        for position, piece in enumerate(chunk(record[section])[:SCORED_CHUNKS_PER_SECTION])
    ]
    table = pd.DataFrame(rows, columns=["city", "section", "position", "text"])
    if table.empty:
        return pd.DataFrame(columns=["city", "section", "position", *ACTIVITY_LABELS])

    results = classifier(
        table["text"].tolist(),
        candidate_labels=ACTIVITY_LABELS,
        hypothesis_template=ACTIVITY_TEMPLATE,
        multi_label=True,
        batch_size=16,
    )
    if isinstance(results, dict):
        results = [results]
    scores = pd.DataFrame(
        [[dict(zip(r["labels"], r["scores"]))[label] for label in ACTIVITY_LABELS] for r in results],
        columns=ACTIVITY_LABELS,
    )
    return pd.concat([table[["city", "section", "position"]], scores], axis=1)


def chunk_scores(classifier, df) -> pd.DataFrame:
    """Score every chunk of every city block by block, saving each block so an interrupted run can resume."""
    checkpoint_dir = CHECKPOINT_DIR / f"{model_short_name()}_activity_chunks{SCORED_CHUNKS_PER_SECTION}"
    checkpoint_dir.mkdir(parents=True, exist_ok=True)
    records = df.to_dict("records")

    blocks = []
    for start in tqdm(range(0, len(records), BLOCK_SIZE), desc="activity", unit="block"):
        path = checkpoint_dir / f"block_{start:05d}.csv"
        if path.exists():
            blocks.append(pd.read_csv(path))
            continue
        block = score_block(classifier, records[start:start + BLOCK_SIZE], start)
        block.to_csv(path, index=False)
        blocks.append(block)

    return pd.concat(blocks, ignore_index=True)


def aggregate(chunks, n_cities, method=AGGREGATION, chunks_used=CHUNKS_USED) -> pd.DataFrame:
    """One score per city and label from the first chunks_used chunks of each section, using the given method."""
    grouped = chunks[chunks["position"] < chunks_used].groupby("city")[ACTIVITY_LABELS]
    if method == "max":
        scores = grouped.max()
    elif method == "top3_mean":
        scores = grouped.agg(lambda column: column.nlargest(TOP_N_CHUNKS).mean())
    elif method == "share_above":
        scores = grouped.agg(lambda column: (column >= SHARE_THRESHOLD).mean())
    else:
        raise ValueError(f"unknown aggregation: {method}; choose from {AGGREGATIONS}")
    return scores.reindex(range(n_cities))


def top_tags(row) -> str:
    """Labels scoring at least TAG_THRESHOLD, strongest first, at most MAX_TAGS."""
    strong = row[row >= TAG_THRESHOLD].sort_values(ascending=False).head(MAX_TAGS)
    return ", ".join(strong.index)


def main():
    df = pd.read_json(DATA_PROCESSED / "city_texts.jsonl", lines=True)
    classifier = pipeline("zero-shot-classification", model=MODEL_NAME, device=pick_device())
    print(f"running {model_short_name()} on {classifier.device} for {len(df)} cities")

    chunks = chunk_scores(classifier, df)
    chunks.to_csv(chunk_output_path(), index=False)

    scores = aggregate(chunks, len(df))
    result = pd.concat([df[["geonameid", "title"]], scores], axis=1)
    result["tags"] = scores.apply(top_tags, axis=1)
    result.to_csv(output_path(), index=False)
    print(
        f"tagged {len(result)} cities from {len(chunks)} chunks "
        f"({AGGREGATION}, {CHUNKS_USED} per section), saved to {output_path()}"
    )


if __name__ == "__main__":
    main()