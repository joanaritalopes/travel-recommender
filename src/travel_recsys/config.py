from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
DATA_RAW = ROOT / "data" / "raw"
DATA_INTERIM = ROOT / "data" / "interim"
DATA_PROCESSED = ROOT / "data" / "processed"
ARTIFACTS = ROOT / "artifacts"
REPORTS = ROOT / "reports"

# small model: "MoritzLaurer/deberta-v3-base-zeroshot-v2.0", trained for zero-shot classification
# on many NLI datasets; smaller and faster
# large model: "MoritzLaurer/deberta-v3-large-zeroshot-v2.0", more accurate, but about 2 to 3 times slower
MODEL_NAME = "MoritzLaurer/deberta-v3-large-zeroshot-v2.0"

ACTIVITY_LABELS = [
    "beaches", "nightlife", "museums", "history", "architecture", "art",
    "hiking", "nature", "food", "shopping", "festivals", "relaxation",
]
TOP_SHARE = 0.3


def model_short_name() -> str:
    """The part of the model name after the slash, used in file names."""
    return MODEL_NAME.split("/")[-1]


def relative_output_path():
    """Where the relative tag table for the current model is saved."""
    return ARTIFACTS / f"city_tags_relative_{model_short_name()}.csv"


def budget_output_path():
    """Where the city-level budget scores for the current model are saved."""
    return ARTIFACTS / f"city_budget_{model_short_name()}.csv"
