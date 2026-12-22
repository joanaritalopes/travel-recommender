from travel_recsys.evaluation.personas import PERSONAS, persona_weights
from travel_recsys.features.f050tags import ACTIVITY_LABELS
from travel_recsys.models.content_based import general_level, load_city_data, recommend

cities, embeddings = load_city_data()
cities["general_level"] = general_level(cities)

columns = ["title", "general_level"] + [f"{label}_pct" for label in ACTIVITY_LABELS]
profiles = cities.loc[cities["title"].isin(["Kolding", "Sheki", "Málaga"]), columns].set_index("title")
print(profiles.round(2).T.to_string())

weights = persona_weights(PERSONAS["Trail Seeker"])
tenerife = recommend(
    cities, embeddings,
    activity_weights=weights, liked=["Santa Cruz de Tenerife"], feedback_prior=6, generality_weight=0.0,
)
print(f"\n{tenerife.to_string(index=False)}")
