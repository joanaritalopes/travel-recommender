# Travel Recommender

[![CI](https://github.com/joanaritalopes/travel-recommender/actions/workflows/ci.yml/badge.svg)](https://github.com/joanaritalopes/travel-recommender/actions/workflows/ci.yml)

A city recommender that suggests travel destinations based on what a person enjoys, using NLP on travel-guide text. Users answer a short quiz, get ten cities with a reason for each, and can refine the list by liking or disliking cities. Every city's profile is built from its Wikivoyage article, with no labelled training data.

## How it works

```mermaid
flowchart TD
    A["GeoNames cities<br/>d01cities.py"] --> B["Wikivoyage pages<br/>d02wikivoyage.py"]
    B --> C["Clean text<br/>d03clean_text.py"]
    C --> D["City embeddings<br/>f04embeddings.py"]
    C --> E["Zero-shot tags<br/>f050tags.py"]
    D --> F["Embedding-similarity tags<br/>f051tags_embedding.py"]
    E --> G["Tagging comparison<br/>compare_tagging.py"]
    F --> G
    E --> R["Relative tags<br/>f052relative_tags.py"]
    C --> S["Budget scores<br/>f053budget.py"]
    Q["Quiz<br/>quiz.json"] --> H["Content-based recommender<br/>content_based.py"]
    D --> H
    R --> H
    S --> H
    H --> I["Persona evaluation<br/>personas.py"]
    H --> T["Tuning<br/>tuning.py"]
    H --> U["Baselines and hand labels<br/>baseline.py, gold_eval.py"]
    J["Booking.com trips"] --> K["Collaborative filtering"]
    K --> I

    classDef planned stroke-dasharray: 5 5
    class J,K planned
```

1. **Collect cities and guides.** Candidate cities come from GeoNames, and their travel guides from Wikivoyage through the MediaWiki API. Matching by name alone produced errors (a Bulgarian town matched to the US state of Montana), so every match is verified by comparing coordinates, leaving 1,950 cities.
2. **Clean the text.** Only sections that describe a city's character (See, Do, Eat, Drink and similar) are kept, since logistics like airports and hotels make every city look alike. Cities with under 300 words are dropped, leaving 1,608.
3. **Embed each city.** Each guide is split into chunks, embedded with a sentence-transformer, and averaged per section and then per city, so long restaurant lists don't dominate the profile. These embeddings are used to measure how similar two cities are.
4. **Tag activities with zero-shot classification.** A natural language inference model scores twelve activities (beaches, museums, hiking, nightlife and more) from the text, without any labelled data. It beat a cheaper embedding-based baseline, which favoured single-theme towns and ranked inland cities high for beaches.
5. **Make tags relative.** With fixed thresholds, 86% of cities were tagged "food", because every guide has an Eat section. A city now gets a tag only when it's in the top 30% of cities for that activity.
6. **Estimate budget.** The same model reads price mentions. It recognises cheap cities well but can't rank expensive ones, since guides describe prices relative to their region, so budget is only used as a small tie-breaker.
7. **Turn a quiz into preferences.** Six "this or that" questions and a budget question produce a weight for every activity.
8. **Recommend.** Each city is scored by how well it matches the user's activities, how similar it is to cities they liked, and the budget. A correction stops all-round cities from winning every list, and a cap of two cities per country keeps the list varied.
9. **Evaluate and tune.** The recommender is checked with test personas and every possible quiz answer, compared with two simple baselines, and scored against a hand-labelled set of 36 cities. The main constants were chosen with sweeps and decision rules fixed in advance.

## Example

A user whose quiz answers lean towards culture and nature, on a budget, gets:

```
      title country_code                                     reason
João Pessoa           BR  architecture, history, nature, affordable
      Sheki           AZ  history, architecture, nature, affordable
       Cali           CO  architecture, history, nature, affordable
  Charleroi           BE architecture, history, museums, affordable
     Brașov           RO  nature, history, architecture, affordable
```

After liking Da Nang and disliking Sydney, Huế, Vietnam's historic imperial city 100 km from Da Nang, moves up to second place:

```
      title country_code                                                         reason
      Sheki           AZ  history, architecture, nature, similar to Da Nang, affordable
        Hue           VN history, architecture, museums, similar to Da Nang, affordable
       Cali           CO                      architecture, history, nature, affordable
João Pessoa           BR                      architecture, history, nature, affordable
     Brașov           RO                      nature, history, architecture, affordable
```

## Key results

- **Against simple baselines:** recommending the largest cities gives everyone the same list, and its matches are no better than random cities. Ranking cities by how many of the user's tags they have is a strong baseline, but on hand-labelled cities, the recommender's own picks fit users better (0.59 vs 0.50), on a small sample of about 16 cities each.
- **Tag accuracy:** against hand labels, tags are right 68% of the time, against 53% by guessing. They work well for concrete features (beaches, hiking, nature, festivals) and are close to random for food, shopping, history and relaxation, which every Wikivoyage guide covers by template.
- **Coverage:** across all quiz answers, the recommender can suggest 236 different cities, twice as many as before the all-rounder correction, for a 3% loss in relevance. The most common city now appears in 42% of lists instead of 78%.
- **Feedback:** one like keeps 83% of the list and changes the rest, so a single click refines the list without replacing it.
- **Similarity:** text embeddings capture something the quiz can't, but they group cities by language. Liking Santa Cruz de Tenerife, in Spain, returned only Latin American cities.

![AUC of each activity label against hand labels](docs/figures/tag_auc.png)

## Limitations

- Four of the twelve activity labels (food, shopping, history, relaxation) barely rank cities better than chance.
- Budget estimates have no global scale: Sydney scores as cheaper than most cities.
- One enthusiastic paragraph can max out a tag: Kolding, in flat Denmark, ranks first for hiking.
- Wikivoyage moves the content of its biggest cities to district pages, so Rome ranks low for history.

The full list, along with every design decision and the evaluation tables, is in [docs/design.md](docs/design.md).

## Setup

```bash
python3 -m venv travenv
source travenv/bin/activate
pip install -r requirements.txt
pip install -e .
```

Download the GeoNames city and country files into `data/raw/`:

```bash
curl -L -o data/raw/cities15000.zip https://download.geonames.org/export/dump/cities15000.zip
unzip data/raw/cities15000.zip -d data/raw
curl -o data/raw/countryInfo.txt https://download.geonames.org/export/dump/countryInfo.txt
```

## Running the pipeline

Run from the repository root, in order:

```bash
python -m travel_recsys.data.d01cities
python -m travel_recsys.data.d02wikivoyage
python -m travel_recsys.data.d03clean_text
python -m travel_recsys.features.f04embeddings
caffeinate -i python -m travel_recsys.features.f050tags
python -m travel_recsys.features.f052relative_tags
python -m travel_recsys.features.f053budget
python -m travel_recsys.models.content_based
```

The tagging step is by far the slowest: about 7 hours with the large model on a MacBook. It saves progress in blocks, so an interrupted run resumes where it stopped. `caffeinate -i` keeps the Mac awake while it runs. The evaluation scripts are listed in the [design document](docs/design.md#reproducing-the-evaluation).

## Tests

```bash
pip install -r requirements-dev.txt
python -m pytest
ruff check .
```

23 tests cover the scoring, the diversity cap, the explanations and the evaluation maths. Each one uses a small hand-made table, so they run in seconds without the data. The tests and the ruff linter also run automatically on every push through GitHub Actions.

## Project structure

```
src/travel_recsys/
├── data/         collecting and cleaning data
├── features/     embeddings and tags
├── models/       quiz, content-based and collaborative recommenders
└── evaluation/   metrics, test personas, tuning, baselines, hand labels and figures
data/gold/        hand-labelled cities
docs/             design decisions, evaluation and figures
scripts/          checks for individual steps
tests/            unit tests
```

## Next steps

- Better tags for the labels every guide covers by template, measured against the hand labels
- A web version of the quiz
- Phase 2: collaborative filtering on real multi-destination trips from Booking.com, to measure accuracy against what travellers actually chose

## Data sources and licenses

- City and country data from [GeoNames](https://www.geonames.org/), licensed under CC BY 4.0.
- Destination text from [Wikivoyage](https://en.wikivoyage.org/), licensed under CC BY-SA.
- Trip sequences (phase 2) from the [Booking.com Multi-Destination Trips dataset](https://huggingface.co/datasets/Booking-com/multi-destination-trip-dataset).
