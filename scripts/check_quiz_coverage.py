from collections import Counter
from itertools import product

from travel_recsys.models.content_based import load_city_data, recommend
from travel_recsys.models.quizz import answers_to_weights, load_quiz

cities, embeddings = load_city_data()
quiz = load_quiz()
n_questions = len(quiz["questions"])

counts = Counter()
weight_sets = set()
for answers in product([0, 1], repeat=n_questions):
    weights = answers_to_weights(quiz, list(answers))
    weight_sets.add(tuple(sorted(weights.items())))
    for budget in ["any", "affordable"]:
        counts.update(recommend(cities, embeddings, activity_weights=weights, budget=budget)["title"])

print(f"answer combinations: {2 ** n_questions}, distinct weight sets: {len(weight_sets)}")
print(f"distinct cities recommended: {len(counts)} of {len(cities)}")
print(counts.most_common(10))
