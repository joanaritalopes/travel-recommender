import json
from itertools import product

from travel_recsys.config import ROOT
from travel_recsys.models.content_based import load_city_data, recommend
from travel_recsys.models.quizz import answers_to_weights, budget_from_answer, load_quiz, persona_for

OUTPUT = ROOT / "docs" / "data" / "recommendations.json"
FIRST_LIST_SIZE = 30
MORE_LIKE_THIS_SIZE = 10


def encode(top, positions) -> list[list]:
    """Each recommended city as [its number in the city list, its reason]."""
    return [[positions[title], reason] for title, reason in zip(top["title"], top["reason"])]


def all_answers(quiz) -> list[tuple]:
    """Every combination of quiz answers, followed by every budget answer."""
    choices = [range(len(question["options"])) for question in quiz["questions"]]
    choices.append(range(len(quiz["budget_question"]["options"])))
    return list(product(*choices))


def export(cities, embeddings, quiz) -> dict:
    """The quiz, the cities and the recommendations for every possible set of answers."""
    positions = {title: i for i, title in enumerate(cities["title"])}
    results = {}
    for answers in all_answers(quiz):
        weights = answers_to_weights(quiz, list(answers[:-1]))
        budget = budget_from_answer(quiz, answers[-1])
        top = recommend(cities, embeddings, activity_weights=weights, budget=budget, k=FIRST_LIST_SIZE)
        more = {
            str(positions[title]): encode(
                recommend(
                    cities, embeddings,
                    activity_weights=weights, liked=[title], budget=budget, k=MORE_LIKE_THIS_SIZE,
                ),
                positions,
            )
            for title in top["title"]
        }
        results["".join(map(str, answers))] = {
            "persona": persona_for(quiz, weights),
            "cities": encode(top, positions),
            "more": more,
        }
    return {
        "quiz": quiz,
        "cities": [[title, country] for title, country in zip(cities["title"], cities["country_code"])],
        "results": results,
    }


def main():
    cities, embeddings = load_city_data()
    data = export(cities, embeddings, load_quiz())
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    with open(OUTPUT, "w", encoding="utf-8") as file:
        json.dump(data, file, ensure_ascii=False, separators=(",", ":"))
    print(f"{len(data['results'])} result sets, {OUTPUT.stat().st_size / 1e6:.1f} MB, saved to {OUTPUT}")


if __name__ == "__main__":
    main()
