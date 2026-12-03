from collections import Counter

import numpy as np
import pandas as pd

from travel_recsys.config import ARTIFACTS, DATA_INTERIM
from travel_recsys.features.f050tags import ACTIVITY_LABELS
from travel_recsys.features.f052relative_tags import TOP_SHARE, relative_output_path
from travel_recsys.features.f053budget import budget_output_path
from travel_recsys.models.quiz import answers_to_weights, budget_from_answer, load_quiz, persona_for

SIMILARITY_WEIGHT = 0.4
DISLIKE_WEIGHT = 0.5
BUDGET_WEIGHT = 0.2
BUDGET_COLUMN = "prices_confident_mean"
BUDGET_COUNT_COLUMN = "prices_n_confident"
MIN_CONFIDENT_CHUNKS = 3
MAX_PER_COUNTRY = 2
MATCH_PERCENTILE = 1 - TOP_SHARE
TOP_K = 10
