# Travel Recommender

[![CI](https://github.com/joanaritalopes/travel-recommender/actions/workflows/ci.yml/badge.svg)](https://github.com/joanaritalopes/travel-recommender/actions/workflows/ci.yml)

**[Try the quiz](https://joanaritalopes.github.io/travel-recommender/)**

A city recommender that suggests travel destinations based on what a person enjoys, using NLP on travel-guide text. Users pick a continent, answer a short quiz about a day of travel, and get ten cities with a reason for each, then refine the list by liking or disliking cities. The catalogue is the 1,000 most-read destinations on Wikivoyage, and every city's profile is built from its guide, with no labelled training data.

## Try it

The [web demo](https://joanaritalopes.github.io/travel-recommender/) runs the whole recommender in the browser: eight questions, ten cities with the reasons behind them, and up to 30 cities as you like and dislike them. It's a static page on GitHub Pages, with no server. The Python model exports its city data and constants, a JavaScript copy of the scoring runs on them, and an automated test checks that both give the same recommendations.

## How it works

```mermaid
flowchart TD
    A["GeoNames cities<br/>d01cities.py"] --> B["Match to Wikivoyage<br/>d02wikivoyage.py"]
    B --> C["Page views<br/>d03pageviews.py"]
    C --> D["Catalogue of 1,000<br/>d04catalogue.py"]
    D --> E["Guide text<br/>d05fetch_text.py"]
    E --> F["Clean text<br/>d06clean_text.py"]
    F --> G["City embeddings<br/>f04embeddings.py"]
    F --> H["Zero-shot tags<br/>f050tags.py"]
    G --> I["Embedding-similarity tags<br/>f051tags_embedding.py"]
    H --> J["Relative tags<br/>f052relative_tags.py"]
    F --> K["Budget scores<br/>f053budget.py"]
    Q["Quiz<br/>quizz.json"] --> L["Content-based recommender<br/>content_based.py"]
    G --> L
    J --> L
    K --> L
    L --> M["Personas, tuning, baselines, hand labels<br/>evaluation/"]
    L --> N["Web demo<br/>export_demo.py, docs/"]
```

1. **Find cities and their guides.** Every GeoNames city with at least 15,000 people is matched to its Wikivoyage guide through the MediaWiki API. Matching by name alone produced errors (a Bulgarian town matched to the US state of Montana), so every match is verified by comparing coordinates, leaving 7,997 cities.
2. **Keep the cities travellers know.** Population turned out to pick the wrong cities: the first version, built on it, recommended towns few travellers have heard of and left out Venice and Dubrovnik. Cities are now ranked by how often their guide was read over 24 months, and the top 1,000 are kept, with at most 40 per country so the English-speaking countries that dominate the readership don't take over.
3. **Clean the text.** Only sections that describe a city's character (See, Do, Eat, Drink and similar) are kept, since logistics like airports and hotels make every city look alike. The median guide has 3,230 words.
4. **Embed each city.** Each guide is split into chunks, embedded with a sentence-transformer, and averaged per section and then per city, so long restaurant lists don't dominate the profile. These embeddings measure how similar two cities are.
5. **Tag activities with zero-shot classification.** A natural language inference model scores twelve activities (beaches, museums, hiking, nightlife and more) on every chunk of the text, without any labelled data, and each city's score is the average of its three strongest chunks. Taking only the strongest chunk saturated on famous cities, since almost every guide has one strong paragraph about food or history, and averaging three raised accuracy against hand labels from 0.67 to 0.75 AUC. It also beat a cheaper embedding-based baseline, which favoured single-theme towns and ranked inland cities high for beaches.
6. **Make tags relative.** With fixed thresholds, 86% of cities were tagged "food", because every guide has an Eat section. A city now gets a tag only when it's in the top 30% of cities for that activity, and at least one paragraph clearly suggests it.
7. **Estimate budget.** The same model reads price mentions. It recognises cheap cities well but can't rank expensive ones, since guides describe prices relative to their region, so budget is only used as a small tie-breaker.
8. **Turn a quiz into preferences.** A continent question, six questions about one day of a trip with four options each, and a budget question produce a weight for every activity.
9. **Recommend.** Each city is scored by how well it matches the user's activities, how similar it is to cities they liked, and the budget. A correction stops all-round cities from winning every list, a cap of two cities per country keeps the list varied, and cities outside the chosen continent are removed after scoring.
10. **Evaluate and tune.** The recommender is checked with test personas and a sample of 512 quiz answers, compared with two simple baselines, and scored against a hand-labelled set of 39 cities. The main constants, and the way chunk scores are combined, were chosen with comparisons and decision rules fixed in advance.

## Example

A user whose quiz answers lean towards outdoors and nightlife, on a budget, gets:

```
          title country_code  score                                   reason
Puerto Vallarta           MX  0.553    festivals, nature, hiking, affordable
 Belo Horizonte           BR  0.552 nature, nightlife, festivals, affordable
  Alice Springs           AU  0.538    hiking, festivals, nature, affordable
        Morelia           MX  0.536    festivals, nature, hiking, affordable
           Cali           CO  0.525    nightlife, nature, hiking, affordable
```

With the same answers and Europe as the continent, the scores stay the same and only the cities outside Europe drop out:

```
       title country_code  score                                   reason
      Zagreb           HR  0.518 hiking, festivals, nightlife, affordable
     Maribor           SI  0.518    festivals, hiking, nature, affordable
        Kiel           DE  0.513 festivals, nature, nightlife, affordable
Kristiansand           NO  0.503    nature, hiking, nightlife, affordable
    Novi Sad           RS  0.494    festivals, hiking, nature, affordable
```

After liking Da Nang and disliking Sydney, cities similar to Da Nang move up, such as Gangtok in India, and further down the list Taichung and Hualien in Taiwan:

```
          title country_code  score                                                       reason
 Belo Horizonte           BR  0.529 nature, nightlife, festivals, similar to Da Nang, affordable
Puerto Vallarta           MX  0.515                        festivals, nature, hiking, affordable
           Cali           CO  0.497                        nightlife, nature, hiking, affordable
        Morelia           MX  0.497                        festivals, nature, hiking, affordable
        Gangtok           IN  0.491         nature, hiking, food, similar to Da Nang, affordable
```

## Key results

- **Tag accuracy:** against hand labels, tags are right 81% of the time, against 55% by guessing, with an AUC of 0.75. They work best for concrete features (beaches, hiking, nature) and, after averaging the three strongest paragraphs instead of taking one, for history and art too. Shopping is still close to chance.
- **Against simple baselines:** recommending the largest cities gives everyone the same list, and its matches are no better than random cities. Ranking cities by how many of the user's tags they have is a strong baseline: on hand-labelled cities, its own picks fit users better than the recommender's (0.66 vs 0.61, on about 25 to 30 cities each). The recommender's correction for all-round cities improves its picks on this measure, but doesn't close the gap.
- **Coverage:** across the sampled quiz answers, the recommender suggests 394 different cities, and the most common city appears in 36% of lists.
- **Feedback:** one like keeps 81% of the list and changes the rest, so a single click refines the list without replacing it.
- **Similarity:** text embeddings capture something the quiz can't, but they group cities by language: in the first version, liking Santa Cruz de Tenerife, in Spain, returned only Latin American cities.

![AUC of each activity label against hand labels](docs/figures/tag_auc.png)

## Limitations

- Shopping barely ranks cities better than chance, and food and nightlife only moderately, since every guide covers them by template.
- Budget estimates have no global scale, since guides describe prices relative to their own region.
- One enthusiastic guide can score high on everything: Gwangju ranks near the top for art, shopping, nightlife and festivals.
- Only the first chunks of each section are scored, so content further down a long guide can be missed: none of Kyoto's scored chunks mention its museums.
- The catalogue reflects what English-language readers look up. The cap of 40 per country limits this, but doesn't remove it.
- With a continent filter and two cities per country, smaller continents run out before 30 cities.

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

The JavaScript parity test needs [Node.js](https://nodejs.org/) (on macOS: `brew install node`).

## Running the pipeline

Run from the repository root, in order:

```bash
python -m travel_recsys.data.d01cities
python -m travel_recsys.data.d02wikivoyage
python -m travel_recsys.data.d03pageviews
python -m travel_recsys.data.d04catalogue
python -m travel_recsys.data.d05fetch_text
python -m travel_recsys.data.d06clean_text
python -m travel_recsys.features.f04embeddings
caffeinate -i python -m travel_recsys.features.f050tags
python -m travel_recsys.features.f052relative_tags
caffeinate -i python -m travel_recsys.features.f053budget
python -m travel_recsys.models.content_based
```

Most steps take minutes. Page views take about 40 minutes, since the API is called once per city. Tagging is the slowest, at about 7.5 hours with the large model on a MacBook, followed by budget scoring at just under 2 hours. Both save their progress in blocks, so an interrupted run resumes where it stopped, and `caffeinate -i` keeps the Mac awake while they run. Tagging saves the score of every chunk, so changing how chunks are combined takes minutes, not another run. The evaluation scripts are listed in the [design document](docs/design.md#reproducing-the-evaluation).

## Web demo

To rebuild and check the demo after a change to the model:

```bash
python -m travel_recsys.models.export_demo
node --test tests/js/parity.test.mjs
python -m http.server 8000 -d docs
```

The export writes the city data and embeddings to `docs/data/`, plus 30 random test users with the Python recommender's answers. The parity test runs the same users through the JavaScript and checks that every city, its rank, its score and its reason match. The last command serves the quiz at `localhost:8000`.

## Tests

```bash
pip install -r requirements-dev.txt
python -m pytest
ruff check .
node --test tests/js/parity.test.mjs
```

30 Python tests cover the scoring, the continent filter, the diversity cap, the explanations, the quiz and the evaluation maths. Each one uses a small hand-made table, so they run in under a second without the data. The parity test checks the browser version against the Python one. All of them, plus the ruff linter, run automatically on every push through GitHub Actions.

## Project structure

```
src/travel_recsys/
├── data/         collecting cities, page views and guide text
├── features/     embeddings, tags and budget
├── models/       quiz, recommender and demo export
└── evaluation/   test personas, tuning, baselines, hand labels and figures
data/gold/        hand-labelled cities
docs/             web demo, design document and figures
scripts/          checks for individual steps
tests/            unit tests and the JavaScript parity test
```

## Next steps

- A small popularity bonus from page views in the recommender's score, to test whether it closes the gap with the tag-count baseline on hand labels
- Better shopping tags, and fetching Wikivoyage district pages or more chunks for the longest guides

## Data sources and licenses

- City and country data from [GeoNames](https://www.geonames.org/), licensed under CC BY 4.0.
- Destination text from [Wikivoyage](https://en.wikivoyage.org/), licensed under CC BY-SA.
- Page views from the [Wikimedia Analytics API](https://doc.wikimedia.org/analytics-api), released under CC0.