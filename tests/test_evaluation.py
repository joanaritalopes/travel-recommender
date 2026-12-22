import numpy as np
import pandas as pd

from travel_recsys.evaluation.gold_eval import auc, gold_relevance, ratio
from travel_recsys.evaluation.personas import continent_share, persona_weights


def test_auc_is_one_for_a_perfect_ranking():
    assert auc(pd.Series([0, 0, 1, 1]), pd.Series([0.1, 0.2, 0.8, 0.9])) == 1.0


def test_auc_is_zero_for_a_reversed_ranking():
    assert auc(pd.Series([1, 1, 0, 0]), pd.Series([0.1, 0.2, 0.8, 0.9])) == 0.0


def test_auc_counts_ties_as_half():
    assert auc(pd.Series([0, 1]), pd.Series([0.5, 0.5])) == 0.5


def test_auc_needs_both_classes():
    assert np.isnan(auc(pd.Series([1, 1]), pd.Series([0.2, 0.8])))


def test_ratio_returns_nan_instead_of_dividing_by_zero():
    assert np.isnan(ratio(3, 0))


def test_gold_relevance_skips_unknown_labels():
    labels = pd.Series({"beaches": 1.0, "museums": np.nan, "food": 0.0})
    weights = {"beaches": 0.5, "museums": 0.3, "food": 0.2}
    assert gold_relevance(labels, weights) == 0.5 / 0.7


def test_persona_weights_are_equal_and_sum_to_one():
    weights = persona_weights(["hiking", "nature"])
    assert weights == {"hiking": 0.5, "nature": 0.5}


def test_continent_share_counts_cities_on_a_continent():
    frame = pd.DataFrame({"country_code": ["VN", "CN", "ES", "BR"]})
    continents = {"VN": "AS", "CN": "AS", "ES": "EU", "BR": "SA"}
    assert continent_share(frame, continents, "AS") == 0.5
