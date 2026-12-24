import numpy as np
import pandas as pd
import pytest

from travel_recsys.config import ACTIVITY_LABELS
from travel_recsys.models.content_based import (
    activity_score,
    budget_adjustment,
    city_positions,
    diversify,
    explain,
    feedback_weight,
    general_level,
    load_continents,
    match_scale,
    popularity_bonus,
    recommend,
)


def make_cities(rows):
    """A small city table: every percentile column defaults to 0.5 unless the row sets it."""
    cities = pd.DataFrame(rows)
    for label in ACTIVITY_LABELS:
        if f"{label}_pct" not in cities:
            cities[f"{label}_pct"] = 0.5
    return cities


def test_no_feedback_gives_no_weight():
    assert feedback_weight({"beaches": 1.0}, 0) == 0


def test_feedback_only_gets_full_weight():
    assert feedback_weight({}, 1) == 1.0


def test_feedback_reaches_half_at_the_prior():
    assert feedback_weight({"beaches": 1.0}, 12, prior=12) == 0.5


def test_match_scale_copies_mean_and_spread():
    values = pd.Series([1.0, 2.0, 3.0, 4.0])
    reference = pd.Series([0.2, 0.4, 0.6, 0.8])
    scaled = match_scale(values, reference)
    assert scaled.mean() == pytest.approx(reference.mean())
    assert scaled.std() == pytest.approx(reference.std())


def test_match_scale_falls_back_to_ranks_without_spread():
    values = pd.Series([0.0, 0.0, 0.0])
    scaled = match_scale(values, pd.Series([0.1, 0.5, 0.9]))
    assert scaled.nunique() == 1


def test_activity_score_is_a_weighted_average():
    cities = make_cities([{"beaches_pct": 1.0, "museums_pct": 0.0}])
    score = activity_score(cities, {"beaches": 1.0, "museums": 3.0}, generality_weight=0.0)
    assert score.iloc[0] == pytest.approx(0.25)


def test_activity_score_subtracts_general_level():
    cities = make_cities([{"beaches_pct": 1.0}])
    plain = activity_score(cities, {"beaches": 1.0}, generality_weight=0.0)
    penalised = activity_score(cities, {"beaches": 1.0}, generality_weight=0.5)
    assert penalised.iloc[0] == pytest.approx(plain.iloc[0] - 0.5 * general_level(cities).iloc[0])


def test_activity_score_rejects_unknown_labels():
    with pytest.raises(ValueError):
        activity_score(make_cities([{}]), {"skiing": 1.0})


def test_general_level_is_the_mean_percentile():
    cities = make_cities([{label + "_pct": 1.0 for label in ACTIVITY_LABELS}])
    assert general_level(cities).iloc[0] == pytest.approx(1.0)


def test_diversify_caps_cities_per_country_and_keeps_order():
    ranked = pd.DataFrame({
        "title": ["A", "B", "C", "D", "E"],
        "country_code": ["ES", "ES", "ES", "PT", "FR"],
    })
    top = diversify(ranked, k=3, max_per_country=2)
    assert top["title"].tolist() == ["A", "B", "D"]


def test_budget_any_changes_nothing():
    cities = make_cities([{"prices_confident_mean": 0.1, "prices_n_confident": 5}])
    assert (budget_adjustment(cities, "any") == 0).all()


def test_budget_rewards_only_reliable_cheap_cities():
    cities = make_cities([
        {"prices_confident_mean": 0.1, "prices_n_confident": 5},
        {"prices_confident_mean": 0.9, "prices_n_confident": 5},
        {"prices_confident_mean": 0.1, "prices_n_confident": 1},
    ])
    bonus = budget_adjustment(cities, "affordable")
    assert bonus.iloc[0] > 0
    assert bonus.iloc[1] < 0
    assert bonus.iloc[2] == 0


def test_budget_rejects_unknown_values():
    with pytest.raises(ValueError):
        budget_adjustment(make_cities([{}]), "luxury")


def test_popularity_bonus_is_zero_when_switched_off():
    assert (popularity_bonus(make_cities([{}, {}]), popularity_weight=0.0) == 0).all()


def test_explain_lists_strongest_matches_first_and_at_most_three():
    row = pd.Series({
        "beaches_pct": 0.9, "museums_pct": 0.95, "hiking_pct": 0.8,
        "nature_pct": 0.85, "food_pct": 0.1,
        "similarity_pct": 0.0, "budget_bonus": 0.05,
    })
    weights = {"beaches": 0.4, "museums": 0.1, "hiking": 0.2, "nature": 0.2, "food": 0.1}
    reasons = explain(row, weights, liked=[], budget="affordable").split(", ")
    assert reasons == ["beaches", "nature", "hiking", "affordable"]


def test_city_positions_rejects_unknown_cities():
    with pytest.raises(ValueError):
        city_positions(pd.DataFrame({"title": ["Lisbon"]}), ["Atlantis"])


def test_turkey_is_in_europe(tmp_path):
    path = tmp_path / "countryInfo.txt"
    rows = [
        "#ISO\tISO3\tISO-Numeric\tfips\tCountry\tCapital\tArea\tPopulation\tContinent",
        "TR\tTUR\t792\tTU\tTurkey\tAnkara\t780580\t82319724\tAS",
        "JP\tJPN\t392\tJA\tJapan\tTokyo\t377835\t126529100\tAS",
        "US\tUSA\t840\tUS\tUnited States\tWashington\t9629091\t327167434\tNA",
    ]
    path.write_text("\n".join(rows) + "\n", encoding="utf-8")
    continents = load_continents(path)
    assert continents["TR"] == "EU"
    assert continents["JP"] == "AS"
    assert continents["US"] == "NA"


def continent_cities():
    cities = pd.DataFrame({
        "title": ["Lisbon", "Istanbul", "Kyoto"],
        "country_code": ["PT", "TR", "JP"],
        "continent": ["EU", "EU", "AS"],
        "popularity": [0.5, 0.5, 0.5],
    })
    for label in ACTIVITY_LABELS:
        cities[f"{label}_pct"] = 0.5
    cities["history_pct"] = [0.9, 0.8, 1.0]
    return cities


def test_recommend_keeps_only_the_chosen_continent():
    top = recommend(continent_cities(), np.eye(3), activity_weights={"history": 1.0}, continent="EU")
    assert set(top["title"]) == {"Lisbon", "Istanbul"}


def test_recommend_without_continent_keeps_every_city():
    top = recommend(continent_cities(), np.eye(3), activity_weights={"history": 1.0})
    assert top["title"].iloc[0] == "Kyoto"
    assert len(top) == 3


def test_recommend_rejects_unknown_continents():
    with pytest.raises(ValueError, match="no cities on continent"):
        recommend(continent_cities(), np.eye(3), activity_weights={"history": 1.0}, continent="AN")


def test_popularity_breaks_a_tie_towards_the_better_known_city():
    cities = continent_cities()
    cities["history_pct"] = [0.9, 0.9, 0.5]
    cities["popularity"] = [0.2, 0.9, 0.5]
    top = recommend(cities, np.eye(3), activity_weights={"history": 1.0}, popularity_weight=0.1)
    assert top["title"].iloc[0] == "Istanbul"
