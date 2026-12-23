import json
from pathlib import Path

from travel_recsys.config import ACTIVITY_LABELS

QUIZ_PATH = Path(__file__).with_name("quizz.json")
CONTINENT_CODES = {"AF", "AS", "EU", "NA", "OC", "SA"}


def validate_quiz(quiz) -> None:
    """Raise an error if the quiz refers to labels or continents the model doesn't know."""
    used = {label for q in quiz["questions"] for option in q["options"] for label in option["labels"]}
    used |= {label for persona in quiz["personas"] for label in persona["labels"]}
    unknown = used - set(ACTIVITY_LABELS)
    if unknown:
        raise ValueError(f"quiz uses unknown labels: {sorted(unknown)}")
    continents = {option["continent"] for option in quiz["region_question"]["options"]} - {None}
    if continents - CONTINENT_CODES:
        raise ValueError(f"quiz uses unknown continents: {sorted(continents - CONTINENT_CODES)}")


def load_quiz() -> dict:
    """Read and validate the quiz definition."""
    with open(QUIZ_PATH, encoding="utf-8") as f:
        quiz = json.load(f)
    validate_quiz(quiz)
    return quiz


def answers_to_weights(quiz, answers) -> dict[str, float]:
    """Turn the chosen option of each question into activity weights that sum to 1."""
    questions = quiz["questions"]
    if len(answers) != len(questions):
        raise ValueError(f"expected {len(questions)} answers, got {len(answers)}")

    points = {}
    for question, answer in zip(questions, answers):
        for label in question["options"][answer]["labels"]:
            points[label] = points.get(label, 0) + 1

    total = sum(points.values())
    return {label: count / total for label, count in sorted(points.items(), key=lambda item: -item[1])}


def budget_from_answer(quiz, answer) -> str:
    """The budget setting behind the chosen answer to the wallet question."""
    return quiz["budget_question"]["options"][answer]["budget"]


def continent_from_answer(quiz, answer) -> str | None:
    """The continent behind the chosen answer to the region question; None means anywhere."""
    return quiz["region_question"]["options"][answer]["continent"]


def persona_for(quiz, weights) -> str:
    """The persona whose labels carry the most weight in the user's answers."""
    totals = {
        persona["name"]: sum(weights.get(label, 0) for label in persona["labels"])
        for persona in quiz["personas"]
    }
    return max(totals, key=lambda name: totals[name])