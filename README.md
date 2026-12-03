# Travel Recommender

A city recommender that suggests travel destinations based on what a person enjoys, using NLP on travel-guide text. Each city gets a profile built from its Wikivoyage article: a sentence embedding that captures what the place is like, and activity and budget tags that explain why it was recommended.

## Pipeline

```mermaid
flowchart TD
    A["GeoNames cities<br/>cities.py"] --> B["Wikivoyage pages<br/>wikivoyage.py"]
    B --> C["Clean text<br/>clean_text.py"]
    C --> D["City embeddings<br/>embeddings.py"]
    C --> E["Zero-shot tags<br/>tags.py"]
    D --> F["Embedding-similarity tags<br/>tags_embedding.py"]
    E --> G["Tagging comparison"]
    F --> G
    D --> H["Content-based recommender"]
    E --> H
    H --> I["Evaluation"]
    J["Booking.com trips"] --> K["Collaborative filtering"]
    K --> I

    classDef planned stroke-dasharray: 5 5
    class G,H,I,J,K planned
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
| 7 | Content-based recommender | embeddings and tags |
| 8 | Evaluation | recommender output |
| 9 | Collaborative filtering | Booking.com trips |

### Checks

Small scripts used to validate each step before running it on all cities:

| Script | Purpose |
|---|---|
| `scripts/check_tags.py` | Zero-shot activity and budget scores for a few well-known cities |
| `scripts/check_label_correlation.py` | Rank correlation between activity labels on a random sample of 100 cities |
| `scripts/check_tags_embedding.py` | Top cities per label for the embedding-similarity baseline |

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
Tags are assigned with a zero-shot natural language inference model, which scores how strongly a text implies a hypothesis such as "This place is good for beaches." This needs no labeled training data. Activity labels are scored independently, since a city can suit several activities, and each label takes its highest score across a city's text chunks: one clear paragraph about beaches is enough evidence. Budget is a choice between "affordable" and "expensive", read from the Understand, Eat, Drink and Sleep sections, where guides discuss prices, and averaged across chunks, so a single mention of cheap street food doesn't make an expensive city look affordable. To keep run time manageable on a laptop, at most two chunks per section are scored. All raw scores are saved, so tag thresholds can be tuned without rerunning the model.

To check that the labels capture distinct information, activity scores were computed for a random sample of 100 cities and compared with Spearman rank correlation. No pair of labels exceeded 0.56 (hiking and nature), so all twelve labels were kept. The correlations form sensible groups, culture (museums, history, architecture, art), outdoors (hiking, nature) and lively cities (nightlife, food, festivals, shopping), and beaches correlate negatively with museums and art, suggesting the scores reflect real differences between destinations.

### Baseline: embedding similarity for tagging
As a baseline, the same labels are scored by cosine similarity between each label sentence and each city's embedding, using the same template and embedding model, so only the method differs. It is far cheaper, since city embeddings already exist. An early observation: because a city's embedding averages all its sections, cities focused on one theme score higher on it than multi-faceted cities, so small beach towns outrank major cities that also have excellent beaches. The zero-shot method takes the strongest chunk instead of the average and should not have this weakness. The two methods were compared across all 1,608 cities. Their scores correlate only moderately (Spearman 0.25 to 0.54 per label), and at the top they almost never agree: for most labels, none of the 20 highest-ranked cities is shared. Reviewing the largest disagreements shows why. Zero-shot ranks multi-faceted cities highly where they genuinely suit an activity, such as Chicago and Ohrid for beaches or Edinburgh for art, which the embedding method dilutes by averaging. The embedding method, in turn, ranks some cities near the top for almost every label, including inland cities for beaches, a sign of hubness: generic guides produce vectors close to every label prompt. Zero-shot classification is therefore used for tags, while embeddings are used for what they do well, measuring similarity between cities.

### Relative activity tags
With a fixed threshold of 0.75, three labels were assigned to most cities: food (86%), shopping (73%) and history (66%). The cause is Wikivoyage's structure rather than the cities: every guide has an Eat section, a Buy section and usually a History subsection, and since each label takes its strongest chunk, those sections almost always produce a high score. A tag that nearly every city has cannot help a user choose.

Tags are therefore assigned relative to other cities: a city gets a label when it is in the top 30% of cities for that label and its score is at least 0.75. Percentile ranks make every label comparable regardless of how its scores are distributed, and the absolute floor prevents labels that are already rare, such as beaches, from being filled up with weak matches. Each label now covers at most 30% of cities. A share of 30% was chosen over 25% because it left fewer cities without tags while keeping tags distinctive.

### Budget estimation: what worked and what didn't
Estimating how expensive a city is turned out to be the hardest part of tagging. The first version, averaging "affordable" vs "expensive" scores over all chunks, squeezed most large cities around 0.5, because most chunks say nothing about prices. Four variants were then compared: two hypotheses ("Visiting this place is affordable / expensive" and "Prices here are low / high"), each aggregated either over all chunks or over confident chunks only (scores below 0.3 or above 0.7). Hotel information from the Sleep section was added as a cost signal.

Averaging confident chunks fixed the squeeze and identified affordable destinations well, for example Hanoi at 0.04 and Bangkok at 0.21. None of the variants, however, could separate expensive cities from mid-range ones: Zurich and Lisbon received the same score. The underlying reason is that travel guides describe prices relative to the local context ("cheaper than Amsterdam", "pricier than the rest of the country"), so the text supports comparisons within a region but not a single global scale. Budget is therefore used only as a soft signal in recommendations, for cities with at least three confident chunks, and never as a filter. A country-level price index could provide the missing global scale in a later version.

## Project structure

```
src/travel_recsys/
├── data/         collecting and cleaning data
├── features/     embeddings and tags
├── models/       content-based and collaborative recommenders
└── evaluation/   metrics and test personas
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

Download the GeoNames city file into `data/raw/`:

```bash
curl -L -o data/raw/cities15000.zip https://download.geonames.org/export/dump/cities15000.zip
unzip data/raw/cities15000.zip -d data/raw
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
python -m travel_recsys.features.f052relative_tags
python -m travel_recsys.features.f053budget
```

Steps 5a and 5b are independent of each other. The zero-shot tagging step is the slowest, taking up to an hour or more depending on the model.

## Results

- Candidate cities from GeoNames: 3680 across 195 countries
- Wikivoyage name matches: 2057, of which 1950 verified by coordinates (188 countries)
- Cities with usable text after cleaning: 1608 (342 dropped for having under 300 words)
- Median article length after cleaning: 1560 words
- City embeddings: 1608 vectors of 384 dimensions, built from about 32000 text chunks

## Planned experiments

- Zero-shot tagging vs embedding-similarity baseline
- `deberta-v3-base-zeroshot-v2.0` vs `deberta-v3-large-zeroshot-v2.0` for tagging
- Including the Buy section as a budget signal
- An improved embedding baseline that takes the maximum similarity over chunks instead of the city average
- A country-level price index combined with text-based budget scores

## Data sources and licenses

- City data from [GeoNames](https://www.geonames.org/), licensed under CC BY 4.0.
- Destination text from [Wikivoyage](https://en.wikivoyage.org/), licensed under CC BY-SA.
- Trip sequences (phase 2) from the [Booking.com Multi-Destination Trips dataset](https://huggingface.co/datasets/Booking-com/multi-destination-trip-dataset).
