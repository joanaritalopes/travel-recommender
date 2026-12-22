# Travel Recommender

A city recommender that suggests travel destinations based on what a person enjoys, using NLP on travel-guide text. Each city gets a profile built from its Wikivoyage article: a sentence embedding that captures what the place is like, and activity and budget tags that explain why it was recommended.

## Pipeline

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
    J["Booking.com trips"] --> K["Collaborative filtering"]
    K --> I

    classDef planned stroke-dasharray: 5 5
    class J,K planned
```

| Step | Script | Input | Output |
|---|---|---|---|
| 1 | `data/d01cities.py` | GeoNames `cities15000.txt` | `data/interim/selected_cities.csv` |
| 2 | `data/d02wikivoyage.py` | `selected_cities.csv` | `data/interim/matched_cities.csv`, `data/raw/wikivoyage_pages.jsonl` |
| 3 | `data/d03clean_text.py` | `wikivoyage_pages.jsonl` | `data/processed/city_texts.jsonl` |
| 4 | `features/f04embeddings.py` | `city_texts.jsonl` | `artifacts/city_embeddings.npy`, `artifacts/city_index.csv` |
| 5a | `features/f050tags.py` | `city_texts.jsonl` | `artifacts/city_tags_<model>.csv` |
| 5b | `features/f051tags_embedding.py` | `city_embeddings.npy`, `city_index.csv` | `artifacts/city_tags_embedding.csv` |
| 5c | `evaluation/label_correlation.py` | `city_tags_<model>.csv` | `reports/label_correlations_<model>.csv` |
| 5d | `features/f052relative_tags.py` | `city_tags_<model>.csv` | `artifacts/city_tags_relative_<model>.csv` |
| 5e | `features/f053budget.py` | `city_texts.jsonl` | `artifacts/city_budget_<model>.csv`, `artifacts/budget_chunks_<hypothesis>_<model>.csv` |
| 5f | `evaluation/budget_quality.py` | `city_budget_<model>.csv` | printed checks |
| 6 | `evaluation/compare_tagging.py` | `city_tags_<model>.csv`, `city_tags_embedding.csv` | `reports/tagging_comparison_<model>.csv` |
| 7 | `models/content_based.py` | embeddings, relative tags, budget scores, `models/quiz.json` | printed recommendations |
| 8 | `evaluation/personas.py` | recommender, `data/raw/countryInfo.txt` | `reports/persona_evaluation.csv` |
| 9 | `evaluation/tuning.py` | recommender, quiz, `selected_cities.csv`, `countryInfo.txt` | `reports/tuning_generality.csv`, `reports/tuning_feedback.csv` |

Scripts are numbered in the order they run, and the letter shows what kind of step it is: `d` for data, `f` for features.

### Checks

Small scripts used to validate each step before running it on all cities:

| Script | Purpose |
|---|---|
| `scripts/check_tags.py` | Zero-shot activity and budget scores for a few well-known cities |
| `scripts/check_label_correlation.py` | Rank correlation between activity labels on a random sample of 100 cities |
| `scripts/check_tags_embedding.py` | Top cities per label for the embedding-similarity baseline |
| `scripts/check_recommender_quirks.py` | Activity profiles of cities that stood out in the evaluation, and the recommendations after liking Santa Cruz de Tenerife |

## Design decisions

### Candidate selection: population is a starting point, not a filter
The largest cities by population are not necessarily the most visited destinations. GeoNames provides a broad candidate list, and the quality of each city's Wikivoyage article then decides whether it has enough content to describe. Districts of larger cities (GeoNames feature code `PPLX`) are excluded so they don't compete with the city they belong to.

### Collecting data through an API, not scraping
Article text comes from the MediaWiki API as structured JSON. Page metadata is requested in batches of 50 titles, while full text is fetched per page. Requests identify the project with a `User-Agent` header and pause between calls, following Wikimedia's API guidelines.

Matching by name alone produced wrong matches, such as a Bulgarian town matched to the Wikivoyage page for the US state of Montana, and city names redirecting to regional articles. Each match is therefore verified by comparing the Wikivoyage page's coordinates with the GeoNames city's coordinates using the haversine distance. Of 2,057 name matches, 7 pages had no coordinates and 84 were more than 55 km from their city; both were rejected. When several cities share a page name, the closest one is kept, leaving 1,950 verified cities across 188 countries.

### Section selection as feature selection on text
Wikivoyage city articles mix two kinds of content: sections describing a city's character (Understand, See, Do, Buy, Eat, Drink) and sections about logistics (Get in, Get around, Sleep, Stay safe, Connect). Every city has an airport, hotels and safety advice, so logistics text makes cities look more similar to each other in embedding space, which is the opposite of what a recommender needs. Only the character sections and the introduction are kept. Sections are stored separately, so later steps can use them individually, for example tagging activities from See and Do. Articles with fewer than 300 words after cleaning are dropped, since that is too little text to describe a city.

The Sleep section is kept as a separate column, used only to estimate how affordable a city is, since hotel price ranges are a strong cost signal. It is excluded from embeddings and activity tags.

### Section-balanced embeddings for long texts
City profiles are embedded with `all-MiniLM-L6-v2`, a compact sentence-transformer that runs on a laptop. The model reads at most 256 tokens, while the median city text is about 1,500 words, so embedding the full text directly would only capture its opening. Each section is split into 150-word chunks, every chunk is embedded, chunks are averaged into section vectors, and section vectors are averaged into one city vector. Averaging per section first gives every section an equal say: otherwise long sections, such as Eat pages listing dozens of restaurants, would dominate a city's profile. City vectors are normalized to unit length, so cosine similarity reduces to a dot product.

### Activity and budget tags with zero-shot classification
Tags are assigned with a zero-shot natural language inference model, which scores how strongly a text implies a hypothesis such as "This place is good for beaches." This needs no labeled training data. Activity labels are scored independently, since a city can suit several activities, and each label takes its highest score across a city's text chunks: one clear paragraph about beaches is enough evidence. Budget is read from the Understand, Eat, Drink and Sleep sections, where guides discuss prices, and averaged across chunks, so a single mention of cheap street food doesn't make an expensive city look affordable. To keep run time manageable on a laptop, at most two chunks per section are scored. All raw scores are saved, so tag thresholds can be tuned without rerunning the model.

To check that the labels capture distinct information, activity scores were compared with Spearman rank correlation, first on a random sample of 100 cities and then on all 1,608. No pair of labels exceeded 0.51 (hiking and nature), so all twelve labels were kept. The strongest correlations form sensible groups: culture (museums and history 0.49, history and architecture 0.48), outdoors (hiking and nature) and lively cities (nightlife and shopping 0.40, nightlife and food 0.37). The full matrix is in [`reports/label_correlations_deberta-v3-large-zeroshot-v2.0.csv`](reports/label_correlations_deberta-v3-large-zeroshot-v2.0.csv).

### Baseline: embedding similarity for tagging
As a baseline, the same labels are scored by cosine similarity between each label sentence and each city's embedding, using the same template and embedding model, so only the method differs. It is far cheaper, since city embeddings already exist. An early observation: because a city's embedding averages all its sections, cities focused on one theme score higher on it than multi-faceted cities, so small beach towns outrank major cities that also have excellent beaches. The zero-shot method takes the strongest chunk instead of the average and should not have this weakness. The two methods were compared across all 1,608 cities. Their scores correlate only moderately (Spearman 0.25 to 0.54 per label), and at the top they almost never agree: for most labels, none of the 20 highest-ranked cities is shared. Reviewing the largest disagreements shows why. Zero-shot ranks multi-faceted cities highly where they genuinely suit an activity, such as Chicago and Ohrid for beaches or Edinburgh for art, which the embedding method dilutes by averaging. The embedding method, in turn, ranks some cities near the top for almost every label, including inland cities for beaches, a sign of hubness: generic guides produce vectors close to every label prompt. Zero-shot classification is therefore used for tags, while embeddings are used for what they do well, measuring similarity between cities.

### Relative activity tags
With a fixed threshold of 0.75, three labels were assigned to most cities: food (86%), shopping (73%) and history (66%). The cause is Wikivoyage's structure rather than the cities: every guide has an Eat section, a Buy section and usually a History subsection, and since each label takes its strongest chunk, those sections almost always produce a high score. A tag that nearly every city has cannot help a user choose.

Tags are therefore assigned relative to other cities: a city gets a label when it is in the top 30% of cities for that label and its score is at least 0.75. Percentile ranks make every label comparable regardless of how its scores are distributed, and the absolute floor prevents labels that are already rare, such as beaches, from being filled up with weak matches. Each label now covers at most 30% of cities. A share of 30% was chosen over 25% because it left fewer cities without tags while keeping tags distinctive.

### Budget estimation: what worked and what didn't
Estimating how expensive a city is turned out to be the hardest part of tagging. The first version, averaging "affordable" vs "expensive" scores over all chunks, squeezed most large cities around 0.5, because most chunks say nothing about prices. Four variants were then compared: two hypotheses ("Visiting this place is affordable / expensive" and "Prices here are low / high"), each aggregated either over all chunks or over confident chunks only (scores below 0.3 or above 0.7). Hotel information from the Sleep section was added as a cost signal.

Averaging confident chunks fixed the squeeze, and both hypotheses recognise cheap destinations: Hanoi scores 0.04 with either. They differ on expensive cities. The "visiting" hypothesis places Oslo, Geneva, Zurich and Lisbon all between 0.44 and 0.53, so it cannot tell expensive cities apart at all. The "prices" hypothesis is the only variant that moves on them (Oslo 0.69, Zurich 0.67), which is why the recommender uses it, but it still rates Lisbon (0.67) as expensive as Zurich. The ranking extremes show the same problem at scale: the cities with the highest confident "prices" scores include Basra and Haiphong, while Naples and Nijmegen appear among the cheapest. The underlying reason is that travel guides describe prices relative to the local context ("cheaper than Amsterdam", "pricier than the rest of the country"), so the text supports comparisons within a region but not a single global scale. Budget is therefore used only as a soft signal in recommendations, for cities with at least three confident chunks, and never as a filter. 11% of cities have no confident price chunks at all. A country-level price index could provide the missing global scale in a later version.

### A short quiz instead of a form
Users describe their taste through six "this or that" questions, each mapping to a few activity labels, plus one budget question ("How does your wallet feel about this trip?"). Picking between two concrete options is quicker and more fun than rating twelve activities on a scale, and it still produces a weight for every label: all 64 answer combinations give different weights. The answers also assign one of four personas (Slow Explorer, Culture Hunter, Trail Seeker, City Buzz Seeker), based on which group of labels gets the most weight. The persona is only a label shown to the user: recommendations always use the full weights. The quiz lives in `models/quiz.json`, so the planned web interface can use the same file.

### Content-based recommender
Each city's score combines three parts:

- **Activity match:** the weighted average of the city's percentiles for the user's activities, minus half of the city's average percentile over all twelve labels (see below). Percentiles are used rather than raw scores for the same reason as in relative tags: they make labels comparable.
- **Similarity to feedback:** similarity to the cities the user liked, minus half the similarity to the cities they disliked. Dislikes count less because they are ambiguous (a user may reject a city for one reason only) and because similarity is broad: at full weight, one dislike would push down a whole region. This follows the Rocchio method from information retrieval, where negative feedback is traditionally weighted lower.
- **Budget:** when the user asks for an affordable trip, a small bonus or penalty of at most ±0.1, applied only where the budget estimate is reliable. It works as a tie-breaker between similar cities, in line with budget being a soft signal.

The share of the score given to feedback grows with the number of cities judged, as `n / (n + 12)`: 0.08 after one city, 0.33 after six and 0.5 after twelve. A fixed weight would either ignore early feedback or let a single click override the quiz. The value 12 was chosen by measurement (see Tuning).

Activity scores and similarities live on different scales: among the top candidates, activity scores fall in a narrow band, while raw similarities have their own spread. Similarities are therefore rescaled to the mean and spread of the activity scores before blending, so a weight means the same for both parts.

Without a correction, the weighted average rewards all-rounders: cities in the top 30% for almost every label score well for almost any mix of activities. Across all quiz answers, Málaga appeared in 78% of first lists, ranking above the 82nd percentile on 10 of the 12 labels. Subtracting a share of each city's general level rewards cities that stand out on what this user chose, rather than on everything. This is the same idea as TF-IDF, where terms that appear everywhere count less.

The final list is diversified with at most two cities per country, since cities in the same country often have similar guides and score alike. Each recommendation is explained by up to three activities where the city stands out for this user, ranked by their contribution to the score, plus similarity and budget when they apply. Scores are only meaningful for ranking within one list, not as probabilities. Everything after tagging is deterministic, so the same inputs always give the same recommendations.

### What "similar" means: text embeddings vs tag profiles
Two ways of measuring similarity between cities were compared on the same users: cosine similarity between text embeddings, and cosine similarity between activity profiles (each city's twelve percentiles, centred on 0.5 so the comparison looks at the shape of the profile rather than its overall level).

Before tuning, the two behaved very differently. After liking Cali, text similarity filled 8 of the 10 recommendations with Latin American cities and the other 2 with Spanish ones, and rescaling the scores did not change this, so the effect comes from the embeddings themselves. The clearest case is Santa Cruz de Tenerife: a Spanish city off the coast of Africa, whose 10 most similar recommendations were all in Latin America, including Santa Cruz in Bolivia. Guides to cities that share a language share vocabulary (plazas, colonial churches, local dishes, place names), and the embedding picks that up more than geography or activities. Liking Da Nang showed the same pull towards East and Southeast Asia, but also the strength of text similarity: the top pick was Huế, the historic city 100 km away, a strong suggestion for a culture-leaning traveller.

Tag similarity, by contrast, mostly repeated the quiz. After liking Da Nang, the strongest beach city in the data, no beach cities appeared. Since tag profiles come from the same percentiles as the activity score, they add little information the quiz doesn't already have. Text similarity is therefore used in the recommender, as the only source that adds information beyond the quiz, with its language-based pull documented as a known behaviour.

### Evaluation with test personas
Without real users, recommendation quality cannot be measured directly, so the evaluation checks whether the recommender behaves as designed. Four test personas, one per persona group with equal weights on its labels, are each run through three scenarios: no feedback, liking their top recommendation, and liking the top city for a contrasting activity (for example, beaches for the Culture Hunter). Each feedback scenario runs with both similarity sources. Budget is left open so that the known budget noise does not mix into the results.

For every list, the evaluation records the overlap with the quiz-only list, the number of countries and continents, and the share of cities on the liked city's continent before and after the feedback. The difference between those two shares measures the regional pull. It also counts how many different personas each city is recommended to, since a city that appears for opposite tastes is either a genuine all-rounder or a sign of hubness. Continents come from the GeoNames country file.

The first run, before tuning, confirmed the manual tests and exposed a problem:

| Similarity source | Overlap with quiz list after one like | Regional pull |
|---|---|---|
| Text | 0.44 | +0.23 |
| Tags | 0.63 | −0.04 |

Text similarity pulled lists towards the liked city's continent, while tag similarity did not. But one like replaced more than half the list, even though feedback had only 14% of the weight. The cause was the scale problem: the top candidates were all-rounders with nearly identical activity scores, so a small nudge reordered them. This led to the tuning below. With the final settings, text similarity keeps 83% of the list after one like and the regional pull falls to +0.05, while feedback stays visible: after liking Da Nang, Huế still rises to second place. No city is recommended to more than one persona.

### Tuning: choosing constants by measurement
The generality weight and the feedback prior were chosen with sweeps, each with a decision rule fixed before looking at the results, so the values are measured rather than adjusted until the output looks right.

**Generality weight.** Five values from 0 to 1 were run for every quiz answer combination and budget (128 lists) and for the four personas. Relevance is measured as the average activity match of the recommended cities, computed without the penalty so it isn't circular. The median population of recommended cities is a rough proxy for how well known they are, to catch a drift towards obscure towns. The rule: the largest value where relevance drops by less than 5% and the median population stays above half its starting value, for both groups.

| Weight | Distinct cities (quiz) | Most common city | Relevance change (quiz / personas) | Median population (quiz / personas) |
|---|---|---|---|---|
| 0 | 116 | Málaga, 78% of lists | 0 / 0 | 536k / 404k |
| 0.25 | 157 | Málaga, 58% | −0.8% / −1.2% | 403k / 235k |
| **0.5** | **236** | **Sheki, 42%** | **−3.2% / −3.5%** | **343k / 227k** |
| 0.75 | 315 | Sheki, 28% | −9.3% / −7.9% | 253k / 198k |
| 1 | 347 | Koh Kong, 27% | −20.3% / −12.6% | 226k / 135k |

A weight of 0.5 doubles the number of cities the quiz can recommend for a 3% loss in relevance. At 1, a small Cambodian town becomes the most common recommendation: cities that are average at everything start winning on small differences. Coverage figures for the personas are left out, since with four lists they barely change.

**Feedback prior.** Four values, doubling each time, were run on the persona scenarios. The rule: the smallest value where at least 75% of the quiz list survives one like on average, so feedback stays as responsive as possible without one click replacing the list.

| Prior | Weight after one like | Mean overlap | Worst overlap | Regional pull |
|---|---|---|---|---|
| 6 | 0.14 | 0.64 | 0.4 | +0.15 |
| **12** | **0.08** | **0.83** | **0.7** | **+0.05** |
| 24 | 0.04 | 0.89 | 0.8 | +0.03 |
| 48 | 0.02 | 0.91 | 0.8 | 0.00 |

The order mattered: before the generality weight was set, the same rule chose 24, because the packed all-rounders at the top made feedback oversensitive. Spreading out the top of the ranking fixed both problems at once. Results are in [`reports/tuning_generality.csv`](reports/tuning_generality.csv) and [`reports/tuning_feedback.csv`](reports/tuning_feedback.csv).

## Limitations

- **Large cities with district articles.** Wikivoyage splits its biggest cities into district pages, leaving the main article mostly about logistics. Rome, for example, ranks in the bottom half of cities for history. Fetching district pages would fix this.
- **Budget has no global scale.** Sydney (0.13) and Denver (0.09) score as cheaper than most cities, while Kyoto scores 0.99, because guides describe prices relative to their own region. The small budget weight limits the damage, but these cities are still labelled affordable.
- **One strong paragraph is enough for a tag.** Each label takes the strongest chunk, which helps multi-faceted cities but also means a single enthusiastic paragraph can max out a score. Kolding in Denmark ranks first of all cities for both hiking and nature, and Moss in Norway ranks among the top cities for beaches.
- **Text similarity follows language.** Liking a city mostly pulls in cities that share its language and culture, as the Tenerife example shows. The small feedback weight keeps this effect modest after one like, but it grows with more feedback.
- **Pure tastes favour smaller specialist towns.** The generality penalty helps mixed quiz users, but for single-focus users it promotes towns with short, focused guides: Humenné in Slovakia became the Culture Hunter's first recommendation. The shift appears as soon as the penalty is switched on, so a smaller weight would not avoid it, and real users come out of the quiz with mixed weights.
- **The evaluation checks behaviour, not quality.** Whether the suggestions are good trips can only be measured against real choices, which is the goal of the collaborative-filtering phase.

## Project structure

```
src/travel_recsys/
├── data/         collecting and cleaning data
├── features/     embeddings and tags
├── models/       quiz, content-based and collaborative recommenders
└── evaluation/   metrics, test personas and tuning
scripts/          checks for individual steps
notebooks/        exploration only
```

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

Run the steps in order from the repository root. Each step reads the previous step's output, so after changing one step, rerun it and every step after it.

```bash
python -m travel_recsys.data.d01cities
python -m travel_recsys.data.d02wikivoyage
python -m travel_recsys.data.d03clean_text
python -m travel_recsys.features.f04embeddings
caffeinate -i python -m travel_recsys.features.f050tags
python -m travel_recsys.features.f051tags_embedding
python -m travel_recsys.evaluation.label_correlation
python -m travel_recsys.features.f052relative_tags
python -m travel_recsys.features.f053budget
python -m travel_recsys.evaluation.budget_quality
python -m travel_recsys.evaluation.compare_tagging
python -m travel_recsys.models.content_based
python -m travel_recsys.evaluation.personas
python -m travel_recsys.evaluation.tuning
```

Steps 5a and 5b are independent of each other. The zero-shot tagging step is by far the slowest: with the large model it took about 7 hours on a MacBook. It saves its progress in blocks, so an interrupted run resumes where it stopped. `caffeinate -i` keeps the Mac awake while it runs.

## Results

- Candidate cities from GeoNames: 3,680 across 195 countries
- Wikivoyage name matches: 2,057, of which 1,950 verified by coordinates (188 countries)
- Cities with usable text after cleaning: 1,608 (342 dropped for having under 300 words)
- Median article length after cleaning: 1,560 words
- City embeddings: 1,608 vectors of 384 dimensions, built from about 32,000 text chunks
- Cities the quiz can recommend: 236 across all answer combinations, up from 116 before the generality correction, with the most common city in 42% of lists instead of 78%
- Feedback: one like keeps 83% of the list on average, with a regional pull of +0.05

## Planned experiments

- A simple baseline recommender (ranking cities by how many of the user's tags they have) to check that each part of the full recommender earns its place
- A small hand-labelled set of well-known cities to measure the precision and recall of the activity tags
- `deberta-v3-base-zeroshot-v2.0` vs `deberta-v3-large-zeroshot-v2.0` for tagging
- Including the Buy section as a budget signal
- An improved embedding baseline that takes the maximum similarity over chunks instead of the city average
- A country-level price index combined with text-based budget scores
- Fetching Wikivoyage district pages for the largest cities
- Removing the language and regional component from embeddings, by subtracting each continent's average embedding before measuring similarity
- Diversifying by content with maximal marginal relevance instead of a cap per country
- Dislike scenarios in the persona evaluation

## Data sources and licenses

- City and country data from [GeoNames](https://www.geonames.org/), licensed under CC BY 4.0.
- Destination text from [Wikivoyage](https://en.wikivoyage.org/), licensed under CC BY-SA.
- Trip sequences (phase 2) from the [Booking.com Multi-Destination Trips dataset](https://huggingface.co/datasets/Booking-com/multi-destination-trip-dataset).
