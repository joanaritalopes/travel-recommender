import pytest

from travel_recsys.models.quizz import continent_from_answer, validate_quiz


def make_quiz(continents):
    return {
        "region_question": {"options": [{"text": str(c), "continent": c} for c in continents]},
        "questions": [{"options": [{"labels": ["beaches"]}, {"labels": ["hiking"]}]}],
        "personas": [{"name": "Trail Seeker", "labels": ["hiking"]}],
    }


def test_anywhere_means_no_continent():
    quiz = make_quiz(["EU", None])
    assert continent_from_answer(quiz, 0) == "EU"
    assert continent_from_answer(quiz, 1) is None


def test_validate_quiz_accepts_known_continents_and_anywhere():
    validate_quiz(make_quiz(["EU", "AS", "AF", "NA", "SA", "OC", None]))


def test_validate_quiz_rejects_unknown_continents():
    with pytest.raises(ValueError, match="unknown continents"):
        validate_quiz(make_quiz(["EU", "Europe"]))
