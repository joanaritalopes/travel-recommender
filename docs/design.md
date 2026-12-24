# Design and evaluation

This document explains the decisions behind each step of the [travel recommender](../README.md), what was tried, what didn't work, and how the recommender was evaluated and tuned.

The project went through two versions. The first chose 1,608 cities by population. The second, described here, chooses the 1,000 most-read destinations on Wikivoyage. Several decisions were made on the first version and carried over. Where a number comes from that version, the text says so.

## Pipeline

| Step | Script | Input | Output |
|---|---|---|---|
| 1 | `data/d01cities.py` | GeoNames `cities15000.txt` | `data/interim/selected_cities.csv` |
| 2 | `data/d02wikivoyage.py` | `selected_cities.csv` | `data/interim/matched_cities.csv` |
| 3 | `data/d03pageviews.py` | `matched_cities.csv` | `data/interim/pageviews.csv` |
| 4 | `data/d04catalogue.py` | `matched_cities.csv`, `pageviews.csv` | `data/processed/catalogue.csv` |
| 5 | `data/d05fetch_text.py` | `catalogue.csv` | `data/raw/wikivoyage_pages.jsonl` |
| 6 | `data/d06clean_text.py` | `wikivoyage_pages.jsonl` | `data/processed/city_texts.jsonl` |
| 7 | `features/f04embeddings.py` | `city_texts.jsonl` | `artifacts/city_embeddings.npy`, `artifacts/city_index.csv` |
| 8a | `features/f050tags.py` | `city_texts.jsonl` | `artifacts/chunk_scores_<model>.csv`, `artifacts/city_tags_<model>.csv` |
| 8b | `features/f051tags_embedding.py` | `city_embeddings.npy`, `city_index.csv` | `artifacts/city_tags_embedding.csv` |
| 8c | `evaluation/label_correlation.py` | `city_tags_<model>.csv` | `reports/label_correlations_<model>.csv` |
| 8d | `features/f052relative_tags.py` | `city_tags_<model>.csv`, `chunk_scores_<model>.csv` | `artifacts/city_tags_relative_<model>.csv` |
| 8e | `features/f053budget.py` | `city_texts.jsonl` | `artifacts/city_budget_<model>.csv`, `artifacts/budget_chunks_<hypothesis>_<model>.csv` |
| 8f | `evaluation/budget_quality.py` | `city_budget_<model>.csv` | printed checks |
| 9 | `evaluation/compare_tagging.py` | `city_tags_<model>.csv`, `city_tags_embedding.csv` | `reports/tagging_comparison_<model>.csv` |
| 10 | `models/content_based.py` | embeddings, relative tags, budget scores, `models/quizz.json`, `countryInfo.txt` | printed recommendations |
| 11 | `evaluation/personas.py` | recommender | `reports/persona_evaluation.csv` |
| 12 | `evaluation/tuning.py` | recommender, quiz, `selected_cities.csv` | `reports/tuning_generality.csv`, `reports/tuning_feedback.csv` |
| 13 | `evaluation/baseline.py` | recommender, `selected_cities.csv` | `reports/baseline_comparison.csv` |
| 14 | `evaluation/gold_sample.py` | recommender, baselines | `data/gold/gold_labels.csv`, `data/gold/gold_groups.csv` |
| 15a | `evaluation/gold_eval.py` | `gold_labels.csv`, relative tags, recommender | `reports/gold_tag_accuracy.csv`, `reports/gold_method_comparison.csv` |
| 15b | `evaluation/compare_aggregation.py` | `chunk_scores_<model>.csv`, `gold_labels.csv` | `reports/aggregation_comparison.csv` |
| 16 | `evaluation/figures.py` | `tuning_generality.csv`, `gold_tag_accuracy.csv`, embeddings | `docs/figures/*.png` |
| 17 | `models/export_demo.py` | recommender, quiz | `docs/data/cities.json`, `docs/data/embeddings.bin`, `tests/js/reference_cases.json` |

Scripts are numbered in the order they run, and the letter shows what kind of step it is: `d` for data, `f` for features. Each step reads the previous step's output, so after changing one step, rerun it and every step after it. Everything after tagging is deterministic, so the same inputs always give the same recommendations.

## Data

### Choosing the catalogue: fame first, then text
The first version started from population: cities over 30,000 people, with a cap per country, and Wikivoyage articles to describe them. That gave a catalogue full of places few travellers know. Recommendations included Humenné in Slovakia, Koh Kong in Cambodia, Dordrecht and Charleroi, while Venice (51,298 people, cut by the cap for Italy), Dubrovnik (26,922, below the floor) and Hội An (cut by the cap for Vietnam) were missing. Population measures where people live, not where people travel.

The second version lets fame decide. Every GeoNames city with at least 15,000 people is a candidate, with no cap, so that small famous towns like Dubrovnik can enter. Each candidate is matched to its Wikivoyage guide, and fame is measured by how often that guide was read on English Wikivoyage over 24 months (December 2024 to November 2026), from the Wikimedia Pageviews API, counting human readers only. Two years smooth out one-off spikes, such as a city in the news for a month. Of the 7,997 matched cities, the 1,000 most-read are kept, with at most 40 per country.

Three ways of choosing were compared:

- **The top 1,000 by views, with no cap.** The simplest, but English Wikivoyage readers are mostly from English-speaking countries, so the United Kingdom, the United States and India filled a large share of the list with their own towns.
- **A fixed number per country** (for example five). Every country is represented, but small countries fill their quota with towns whose guides get as few as 85 views in two years.
- **The top 1,000 with a cap per country** (chosen). Fame decides within each country, and the cap stops the English-language bias from taking over. A cap of 40 was chosen over 50 after comparing both: at 40, the countries that hit the cap are the United Kingdom, the United States, India, Germany and China, the countries with the most famous cities still get many (Japan 38, Italy 31, Spain 28), and the smallest views in the catalogue stay above 10,000.

The result has 1,000 cities across 167 countries, with a median of 18,330 views and a minimum of 10,216. Venice, Florence, Kyoto, Dubrovnik, Bruges, Porto, Seville, Edinburgh and Hội An are all in. The cities at the edge, such as Pilsen, Nagano, Esztergom and Visby, are recognisable destinations, which suggests 1,000 is about where the well-known cities run out. Page views from every language edition were considered, to reduce the English-language bias further, but the cap already handles the worst of it, and the extra API calls would multiply the run time for little change at the top of the list.

Page views measure attention, not tourism. A city's guide can be read by people passing through its airport, or after it's in the news. The cap and the two-year window limit this, but the catalogue is best described as "the destinations English-speaking travellers read about most".

### Collecting data through an API, not scraping
Article text comes from the MediaWiki API as structured JSON, and page views from the Wikimedia Pageviews REST API. Page metadata is requested in batches of 50 titles, while full text and page views are fetched per page. Requests identify the project with a `User-Agent` header and pause between calls, following Wikimedia's API guidelines. A rate-limited request is retried once, and a page with no recorded views counts as zero.

Matching by name alone produced wrong matches, such as a Bulgarian town matched to the Wikivoyage page for the US state of Montana, and city names redirecting to regional articles. Each match is therefore verified by comparing the Wikivoyage page's coordinates with the GeoNames city's coordinates using the haversine distance. Pages with no coordinates, or more than 55 km from their city, are rejected. When several cities share a page name, the closest one is kept, leaving 7,997 verified cities. Guide text is only downloaded for the 1,000 cities in the catalogue, which keeps that step to about ten minutes. Page titles follow Wikivoyage, not GeoNames, so Cusco appears as "Cuzco".

### Section selection as feature selection on text
Wikivoyage city articles mix two kinds of content: sections describing a city's character (Understand, See, Do, Buy, Eat, Drink) and sections about logistics (Get in, Get around, Sleep, Stay safe, Connect). Every city has an airport, hotels and safety advice, so logistics text makes cities look more similar to each other in embedding space, which is the opposite of what a recommender needs. Only the character sections and the introduction are kept. Sections are stored separately, so later steps can use them individually, for example tagging activities from See and Do. Articles with fewer than 300 words after cleaning are dropped, since that is too little text to describe a city. In the first version this removed many small towns. In the catalogue, no city falls below it: famous cities have long guides, with a median of 3,230 words, twice the first version's 1,560.

The Sleep section is kept as a separate column, used only to estimate how affordable a city is, since hotel price ranges are a strong cost signal. It is excluded from embeddings and activity tags.

## Features

### Section-balanced embeddings for long texts
City profiles are embedded with `all-MiniLM-L6-v2`, a compact sentence-transformer that runs on a laptop. The model reads at most 256 tokens, while the median city text is over 3,000 words, so embedding the full text directly would only capture its opening. Each section is split into 150-word chunks, every chunk is embedded, chunks are averaged into section vectors, and section vectors are averaged into one city vector. Averaging per section first gives every section an equal say: otherwise long sections, such as Eat pages listing dozens of restaurants, would dominate a city's profile. City vectors are normalized to unit length, so cosine similarity reduces to a dot product. The result is 1,000 vectors of 384 dimensions, built from about 30,000 chunks.

### Activity tags with zero-shot classification
Tags are assigned with a zero-shot natural language inference model (`deberta-v3-large-zeroshot-v2.0`), which scores how strongly a text implies a hypothesis such as "This place is good for beaches." This needs no labelled training data. Activity labels are scored independently, since a city can suit several activities. Each label's city score is the average of its three highest scores across the city's chunks, so a city needs several strong paragraphs about an activity, not one (see [Combining chunk scores](#combining-chunk-scores-measured-against-hand-labels)). To keep run time manageable on a laptop, only the first chunks of each section are read: the model scores three per section, about 15,600 chunks in 7.5 hours, and the recommender uses the first two, which the comparison found to be as good as three. The score of every chunk is saved, so thresholds and the way chunks are combined can change without rerunning the model. The model name, the labels and the shared settings live in `config.py`, so the recommender, the tests and the web export never need to load PyTorch.

To check that the labels capture distinct information, activity scores are compared with Spearman rank correlation. No pair of labels exceeded 0.54 (history and architecture), so all twelve labels were kept. The strongest correlations form sensible groups: culture (history and architecture 0.54, museums and history 0.47, architecture and art 0.39), outdoors (hiking and nature 0.52, beaches and nature 0.37), and nature and relaxation (0.40), since a lake or a park suits both. Lively cities form a weaker group than in the first version (nightlife and shopping 0.31, down from 0.40), probably because almost every famous city has a full Drink and Buy section. The full matrix is in [`reports/label_correlations_deberta-v3-large-zeroshot-v2.0.csv`](../reports/label_correlations_deberta-v3-large-zeroshot-v2.0.csv).

### Baseline: embedding similarity for tagging
As a baseline, the same labels are scored by cosine similarity between each label sentence and each city's embedding, using the same template and embedding model, so only the method differs. It is far cheaper, since city embeddings already exist. Because a city's embedding averages all its sections, cities focused on one theme score higher on it than multi-faceted cities, so small beach towns outrank major cities that also have excellent beaches. The zero-shot method combines a city's strongest chunks rather than averaging all of them, and should not have this weakness.

In the first version, the two methods were compared across all 1,608 cities. Their scores correlated only moderately (Spearman 0.25 to 0.54 per label), and at the top they almost never agreed: for most labels, none of the 20 highest-ranked cities was shared. Reviewing the largest disagreements showed why. Zero-shot ranked multi-faceted cities highly where they genuinely suit an activity, such as Chicago and Ohrid for beaches or Edinburgh for art, which the embedding method dilutes by averaging. The embedding method, in turn, ranked some cities near the top for almost every label, including inland cities for beaches, a sign of hubness: generic guides produce vectors close to every label prompt. On the 1,000 cities, the comparison confirms this: Spearman correlations of 0.24 to 0.59 per label, and at most 3 of the 20 top cities shared. Zero-shot finds lake beaches (Chicago, Toronto, Ohrid), Prague for art and Sukhothai and Gyeongju for history, while the embedding method ranks cities without beaches, such as Hanoi and Bamako, near the top for beaches, and Timbuktu near the top for hiking, nature and food. Zero-shot classification is therefore used for tags, while embeddings are used for what they do well, measuring similarity between cities.

### Relative activity tags
In the first version, a fixed threshold of 0.75 assigned three labels to most cities: food (86%), shopping (73%) and history (66%). The cause is Wikivoyage's structure rather than the cities: every guide has an Eat section, a Buy section and usually a History subsection, and since each label took its strongest chunk, those sections almost always produced a high score. A tag that nearly every city has cannot help a user choose.

Tags are therefore assigned relative to other cities: a city gets a label when it is in the top 30% of cities for that label by its combined score, and its single strongest chunk scores at least 0.75. The percentile decides how much a city stands out, and the floor keeps its original meaning: at least one paragraph clearly suggests the activity, which prevents labels that are already rare, such as beaches, from being filled up with weak matches. Applying the floor to the combined score instead cut hiking to 1% of cities and left 301 without any tag, since an average of three paragraphs is almost always lower than the best one. Each label covers at most 30% of cities, the rare ones less (hiking 16%, nature 14%), and 82 cities have no tag. A share of 30% was chosen over 25% because it left fewer cities without tags while keeping tags distinctive.

### Combining chunk scores: measured against hand labels
Each label first took a city's strongest chunk: one clear paragraph was enough evidence. On a catalogue of famous cities, this saturated. 80% of cities scored at least 0.95 on food and 36% on history, because almost every guide has one strong paragraph about them, so the percentiles for those labels came down to differences of 0.01, and against the [hand labels](#accuracy-against-hand-labels) they ranked cities no better than chance (food 0.44, history 0.52). Kyoto, for example, fell outside the top 30% for history.

Six versions were compared on the 39 gold cities: three ways of combining a city's chunk scores (the strongest chunk, the average of the three strongest, and the share of chunks scoring at least 0.9), each on the first two and the first three chunks of every section. All six come from one run of the model, since every chunk's score and position are saved, and combining the first two chunks with the strongest-chunk method reproduced the original scores to within 0.014. The decision rule was fixed before seeing the results: adopt the version with the best average AUC only if it beats the strongest chunk by at least 0.03, and prefer the simpler version when two are within 0.01.

| Version | All | History | Food | Nightlife | Art | Beaches |
|---|---|---|---|---|---|---|
| Strongest chunk, 2 per section (before) | 0.67 | 0.52 | 0.44 | 0.58 | 0.68 | 0.96 |
| **Average of the best 3, 2 per section** | **0.75** | **0.80** | **0.66** | **0.66** | **0.82** | **0.96** |
| Average of the best 3, 3 per section | 0.75 | 0.86 | 0.56 | 0.67 | 0.77 | 0.95 |
| Share of chunks at least 0.9, 2 per section | 0.64 | 0.77 | 0.61 | 0.59 | 0.69 | 0.78 |

The average of the three strongest chunks raised the overall AUC from 0.67 to 0.75, fixing most of the template labels without hurting the concrete ones: a city now needs several strong paragraphs about an activity, not one. Kyoto rose to the 81st percentile for history and the 91st for architecture. A third chunk per section gave the same overall result, better for history but worse for food and art, so the cheaper version was kept. The share of strong chunks did worse than the baseline, since a share out of at most 14 chunks is too coarse, and it even weakened beaches, where one paragraph is genuine evidence. The 20 disagreement cities in the gold set were drawn using the strongest-chunk tags, so the gold set is not entirely neutral between versions, but the 19 famous cities are. The full table is in [`reports/aggregation_comparison.csv`](../reports/aggregation_comparison.csv).

### Budget estimation: what worked and what didn't
Estimating how expensive a city is turned out to be the hardest part of tagging. The first attempt, averaging "affordable" vs "expensive" scores over all chunks, squeezed most large cities around 0.5, because most chunks say nothing about prices. Four variants were then compared on the first version: two hypotheses ("Visiting this place is affordable / expensive" and "Prices here are low / high"), each aggregated either over all chunks or over confident chunks only (scores below 0.3 or above 0.7). Hotel information from the Sleep section was added as a cost signal. Budget scoring now runs as its own step (`f053budget.py`), on the first two chunks of the Understand, Eat, Drink and Sleep sections, and the first attempt was removed from the tagging step.

Averaging confident chunks fixed the squeeze, and both hypotheses recognised cheap destinations: Hanoi scored 0.04 with either. They differed on expensive cities. The "visiting" hypothesis placed Oslo, Geneva, Zurich and Lisbon all between 0.44 and 0.53, so it could not tell expensive cities apart at all. The "prices" hypothesis was the only variant that moved on them (Oslo 0.69, Zurich 0.67), which is why the recommender uses it, but it still rated Lisbon (0.67) as expensive as Zurich. On the 1,000 cities, the known cities score the same as before, since their guides haven't changed, and the extremes show the same regional problem: Basra, Nashik and Qom are among the most expensive cities by confident "prices" scores, while Naples and Nijmegen are among the cheapest.

The underlying reason is that travel guides describe prices relative to the local context ("cheaper than Amsterdam", "pricier than the rest of the country"), so the text supports comparisons within a region but not a single global scale. Budget is therefore used only as a soft signal in recommendations, for cities with at least three confident chunks, and never as a filter. 2% of cities have no confident price chunks at all, down from 11% in the first version, since famous cities have longer guides.

## Recommender

### A short quiz instead of a form
The quiz starts with where the user wants to go: Europe, Asia, Africa, North America, South America, Oceania, or "Anywhere, surprise me". Then six questions walk through one day of a trip, from a 6am alarm to 11pm and a last free day, each with four options that map to one or two activity labels, plus one budget question ("How does your wallet feel about this trip?"). Picking between concrete options is quicker and more fun than rating twelve activities on a scale, and it still produces a weight for every label. Every label appears in three or four options, so no activity is easier to reach than another. Four options per question give 4,096 answer combinations, against 64 for the first version's "this or that" questions, so users can express more mixed tastes.

The answers also assign one of four personas (Slow Explorer, Culture Hunter, Trail Seeker, City Buzz Seeker), based on which group of labels gets the most weight. The persona is only a label shown to the user: recommendations always use the full weights. The quiz lives in `models/quizz.json`, which both the Python recommender and the web demo read, and it is validated on loading, so an unknown label or continent code fails immediately.

### Scoring
Each city's score combines three parts:

- **Activity match:** the weighted average of the city's percentiles for the user's activities, minus half of the city's average percentile over all twelve labels (see below). Percentiles are used rather than raw scores for the same reason as in relative tags: they make labels comparable.
- **Similarity to feedback:** similarity to the cities the user liked, minus half the similarity to the cities they disliked. Dislikes count less because they are ambiguous (a user may reject a city for one reason only) and because similarity is broad: at full weight, one dislike would push down a whole region. This follows the Rocchio method from information retrieval, where negative feedback is traditionally weighted lower.
- **Budget:** when the user asks for an affordable trip, a small bonus or penalty of at most ±0.1, applied only where the budget estimate is reliable. It works as a tie-breaker between similar cities, in line with budget being a soft signal.

The share of the score given to feedback grows with the number of cities judged, as `n / (n + 12)`: 0.08 after one city, 0.33 after six and 0.5 after twelve. A fixed weight would either ignore early feedback or let a single click override the quiz. The value 12 was chosen by measurement (see [Tuning](#tuning-choosing-constants-by-measurement)).

Activity scores and similarities live on different scales: among the top candidates, activity scores fall in a narrow band, while raw similarities have their own spread. Similarities are therefore rescaled to the mean and spread of the activity scores before blending, so a weight means the same for both parts.

Without a correction, the weighted average rewards all-rounders: cities in the top 30% for almost every label score well for almost any mix of activities. In the first version, Málaga appeared in 78% of first lists, ranking above the 82nd percentile on 10 of the 12 labels. On the 1,000 cities, Morelia appeared in 89%. Subtracting a share of each city's general level rewards cities that stand out on what this user chose, rather than on everything. This is the same idea as TF-IDF, where terms that appear everywhere count less.

The final list is diversified with at most two cities per country, since cities in the same country often have similar guides and score alike. Each recommendation is explained by up to three activities where the city stands out for this user, ranked by their contribution to the score, plus similarity and budget when they apply. Scores are only meaningful for ranking within one list, not as probabilities.

### The continent filter
The continent comes from the GeoNames country file, with one correction: Turkey is listed under Asia there, but is moved to Europe, since that's where most travellers would look for Istanbul. Other countries on the border (Georgia, Armenia, Azerbaijan and Cyprus) keep the GeoNames continent.

The continent is a filter, not a weight: a user who asks for Europe should get only European cities, however good a city elsewhere matches. The filter is applied after scoring and before ranking. Scores are still computed against all 1,000 cities, so a city gets the same score whether the user picks Europe or Anywhere, and the percentiles, the generality correction and the rescaled similarity keep the meaning they were tuned with. Only which cities can be shown changes. With two cities per country, a continent with few countries in the catalogue can run out before 30 cities, and the demo says so instead of silently showing a shorter list.

### What "similar" means: text embeddings vs tag profiles
Two ways of measuring similarity between cities were compared on the same users, in the first version: cosine similarity between text embeddings, and cosine similarity between activity profiles (each city's twelve percentiles, centred on 0.5 so the comparison looks at the shape of the profile rather than its overall level).

Before tuning, the two behaved very differently. After liking Cali, text similarity filled 8 of the 10 recommendations with Latin American cities and the other 2 with Spanish ones, and rescaling the scores did not change this, so the effect comes from the embeddings themselves. The clearest case was Santa Cruz de Tenerife: a Spanish city off the coast of Africa, whose 10 most similar recommendations were all in Latin America, including Santa Cruz in Bolivia. Guides to cities that share a language share vocabulary (plazas, colonial churches, local dishes, place names), and the embedding picks that up more than geography or activities. Liking Da Nang showed the same pull towards East and Southeast Asia, but also the strength of text similarity: the top pick was Huế, the historic city 100 km away, a strong suggestion for a culture-leaning traveller.

The map below shows how cities group in embedding space. [TBD: describe the clusters on the 1,000 cities; in the first version, all 193 Latin American cities formed a single cluster, with the Spanish and Portuguese cities at its edges rather than among the other European cities.] In a t-SNE map, distances between groups are not meaningful, but neighbourhoods are.

![t-SNE map of city embeddings](figures/embedding_map.png)

Tag similarity, by contrast, mostly repeated the quiz. After liking Da Nang, the strongest beach city in the data, no beach cities appeared. Since tag profiles come from the same percentiles as the activity score, they add little information the quiz doesn't already have. Text similarity is therefore used in the recommender, as the only source that adds information beyond the quiz, with its language-based pull documented as a known behaviour. With a continent chosen, this pull matters less, since the list already stays in one region.

## Web demo

The demo is a static page in `docs/`, published with GitHub Pages: `index.html`, `quiz.css`, `quiz.js` for the screens and `recommender.js` for the scoring. There is no server: the browser downloads the city data once (`docs/data/cities.json`, 0.13 MB, with the percentiles, general levels, budget bonuses, countries, continents, quiz and constants) and the embeddings as raw 32-bit floats (`docs/data/embeddings.bin`, 1.54 MB), then scores every city locally on each click, in a few milliseconds.

Running the scoring in the browser was chosen over two alternatives. A Python server would have kept a single implementation, but needs hosting that stays up and costs money for a portfolio demo. Precomputing every list would have worked for the quiz alone, but not for likes and dislikes, which can come in any combination. The price of scoring in the browser is a second implementation that could drift from the first. It's controlled in two ways: every constant is exported from Python rather than written again in JavaScript, and a parity test (`tests/js/parity.test.mjs`) runs 30 random users, with random continents, answers, likes and dislikes, through both versions and checks that every city, its rank, its reason and its score (to within rounding) match. The test runs in CI, so a change to one side that isn't made on the other fails the build.

The demo shows ten cities at a time, up to 30, and the user can like or dislike any number of them, undo a choice, or clear them all. Country names and flags come from the browser (`Intl.DisplayNames` and regional indicator emoji), so the data file stays small.

## Evaluation

### Test personas
Without real users, recommendation quality cannot be measured directly, so the evaluation checks whether the recommender behaves as designed. Four test personas, one per persona group with equal weights on its labels, are each run through three scenarios: no feedback, liking their top recommendation, and liking the top city for a contrasting activity (for example, beaches for the Culture Hunter). Each feedback scenario runs with both similarity sources. Budget is left open so that the known budget noise does not mix into the results, and no continent is chosen, so the regional pull of feedback can be measured.

For every list, the evaluation records the overlap with the quiz-only list, the number of countries and continents, and the share of cities on the liked city's continent before and after the feedback. The difference between those two shares measures the regional pull. It also counts how many different personas each city is recommended to, since a city that appears for opposite tastes is either a genuine all-rounder or a sign of hubness. Continents come from the same function as the recommender's filter, so Istanbul counts as European in both.

In the first version, the run before tuning confirmed the manual tests and exposed a problem:

| Similarity source | Overlap with quiz list after one like | Regional pull |
|---|---|---|
| Text | 0.44 | +0.23 |
| Tags | 0.63 | −0.04 |

Text similarity pulled lists towards the liked city's continent, while tag similarity did not. But one like replaced more than half the list, even though feedback had only 14% of the weight. The cause was the scale problem: the top candidates were all-rounders with nearly identical activity scores, so a small nudge reordered them. This led to the tuning below. With the final settings on the 1,000 cities, text similarity keeps 81% of the list after one like and the regional pull is 0.00. Only El Nido is recommended to two personas, the Slow Explorer and the Trail Seeker, which is reasonable for a beach and nature town.

### Tuning: choosing constants by measurement
The generality weight and the feedback prior were chosen with sweeps, each with a decision rule fixed before looking at the results, so the values are measured rather than adjusted until the output looks right. They were first chosen on the 1,608 cities and checked again on the 1,000, with the same rules.

The quiz now has 4,096 answer combinations. Running every sweep setting on all of them would take about eight times as long as on the first version's 64, so the sweeps use a fixed random sample of 512 combinations (seed 42), each with both budget answers. The fixed seed means every setting is compared on the same users. Because the population of users changed, counts of distinct cities can't be compared with the first version's.

**Generality weight.** Five values from 0 to 1 were run for the sampled quiz answers and for the four personas. Relevance is measured as the average activity match of the recommended cities, computed without the penalty so it isn't circular. The median population of recommended cities is a rough proxy for how well known they are, to catch a drift towards obscure towns. The rule: the largest value where relevance drops by less than 5% and the median population stays above half its starting value, for both groups.

| Weight | Distinct cities (quiz) | Most common city | Relevance change (quiz / personas) | Median population (quiz / personas) |
|---|---|---|---|---|
| 0 | 205 | Morelia, 89% of lists | 0 / 0 | 592k / 281k |
| 0.25 | 285 | Morelia, 69% | −0.7% / −1.0% | 497k / 220k |
| **0.5** | **394** | **Morelia, 36%** | **−3.0% / −2.1%** | **363k / 227k** |
| 0.75 | 542 | Sheki, 21% | −8.6% / −3.9% | 287k / 204k |
| 1 | 598 | Fez, 14% | −17.8% / −7.9% | 273k / 177k |

![Coverage against relevance for each generality weight](figures/tuning_tradeoff.png)

A weight of 0.5 nearly doubles the number of cities the quiz can recommend, from 205 to 394, for a 3% loss in relevance, and brings Morelia down from 89% of lists to 36%. At 0.75, relevance for quiz users falls by more than the 5% limit. The median population of recommended cities barely changes: every city in the catalogue is well known by construction, so the drift towards obscure towns that this check was designed to catch no longer happens. Coverage figures for the personas are left out, since with four lists they barely change.

**Feedback prior.** Four values, doubling each time, were run on the persona scenarios. The rule: the smallest value where at least 75% of the quiz list survives one like on average, so feedback stays as responsive as possible without one click replacing the list.

| Prior | Weight after one like | Mean overlap | Worst overlap | Regional pull |
|---|---|---|---|---|
| 6 | 0.14 | 0.63 | 0.5 | +0.06 |
| **12** | **0.08** | **0.81** | **0.7** | **0.00** |
| 24 | 0.04 | 0.89 | 0.8 | 0.00 |
| 48 | 0.02 | 0.91 | 0.8 | 0.00 |

The order mattered in the first version: before the generality weight was set, the same rule chose 24, because the packed all-rounders at the top made feedback oversensitive. Spreading out the top of the ranking fixed both problems at once. Results are in [`reports/tuning_generality.csv`](../reports/tuning_generality.csv) and [`reports/tuning_feedback.csv`](../reports/tuning_feedback.csv).

### Comparison with simple baselines
Two baselines show whether the recommender's extra parts are worth having. **Popularity** recommends the ten largest cities to everyone and ignores the quiz: any recommender has to beat it. **Tag count** ranks cities by the weighted share of the user's activities they are tagged with, breaking ties by population: it is the simplest recommender that still uses the quiz, with no percentiles, feedback or correction for all-rounders. All three methods run on the same sampled quiz answers with the same cap per country. Budget and continent are left out, since the baselines have neither.

Two relevance measures are reported, one favouring each side, so that neither method wins by construction: the average activity percentile of the recommended cities (favours the recommender, which ranks by percentiles) and the share of the user's activities they are tagged with (favours tag count, which ranks by exactly that).

| Method | Distinct cities | Most common city | Percentile match | Tag share | Median population |
|---|---|---|---|---|---|
| Popularity | 10 | Shanghai, 100% | 0.52 | 0.33 | 14.7M |
| Tag count | 304 | Caracas, 17% | 0.76 | 0.71 | 654k |
| Recommender | 356 | Morelia, 38% | 0.82 | 0.64 | 474k |

Popularity matches users no better than random cities would: an average city sits at the 50th percentile, and each tag covers about 30% of cities. Tag count is a strong baseline. Each method wins on the measure that favours it, so these numbers alone cannot say which one picks better cities. The median population of tag count is inflated by its tie-break, and isn't comparable. The hand labels below settle the comparison. Without the budget question, the recommender covers 356 cities rather than the 394 reported in tuning. Results are in [`reports/baseline_comparison.csv`](../reports/baseline_comparison.csv).

### Accuracy against hand labels
Without labelled data, every check above measures how the system behaves, not whether its tags and picks are right. A small gold set gives an independent reference: 39 cities labelled for all twelve activities, with 1 meaning the activity is a real reason to visit, 0 meaning it isn't, and an empty cell where the answer was unclear (4 of 468 cells).

The cities come from two groups. 19 are famous cities that can be judged with confidence, used to measure tag accuracy. 20 are the cities on which the two personalised methods disagree most often across the sampled quiz answers: the 10 most frequent picks made only by the recommender and the 10 made only by tag count. 24 cities kept their labels from the first version and 15 were labelled for this one, since a city's labels don't depend on which catalogue it's in. The labels were drafted with an LLM from general knowledge of each city and reviewed and corrected by hand. Labelling was blind: the table showed only city and country, in shuffled order, with no tags, scores or group. Since famous cities have long, rich guides, tag accuracy on them is probably an upper bound. The labels are in [`data/gold/gold_labels.csv`](../data/gold/gold_labels.csv).

**Tag accuracy.** Precision is the share of a label's tags that the hand labels confirm. Recall is the share of hand-labelled positives that carry the tag. The base rate is the share of cities labelled 1, the precision a random guess would reach. AUC measures the percentiles underneath the tags without any cut: the probability that a city labelled 1 has a higher percentile than one labelled 0, where 0.5 is random.

| Label | Base rate | Precision | Recall | AUC |
|---|---|---|---|---|
| Beaches | 0.26 | 0.88 | 0.70 | 0.96 |
| Hiking | 0.45 | 0.82 | 0.53 | 0.88 |
| Art | 0.51 | 0.71 | 0.75 | 0.82 |
| History | 0.72 | 0.95 | 0.68 | 0.80 |
| Nature | 0.44 | 0.75 | 0.35 | 0.80 |
| Architecture | 0.82 | 0.96 | 0.69 | 0.75 |
| Festivals | 0.57 | 0.79 | 0.52 | 0.71 |
| Museums | 0.67 | 0.86 | 0.46 | 0.70 |
| Relaxation | 0.37 | 0.64 | 0.64 | 0.68 |
| Nightlife | 0.64 | 0.76 | 0.64 | 0.66 |
| Food | 0.64 | 0.82 | 0.36 | 0.66 |
| Shopping | 0.54 | 0.67 | 0.29 | 0.53 |
| **All** | **0.55** | **0.81** | **0.55** | **0.75** |

![AUC of each activity label against hand labels](figures/tag_auc.png)

Concrete, physical features (beaches, hiking, nature) are ranked best, since a guide only describes a beach or a trail when the city has one. History, art and architecture now rank well too, after the change from the strongest chunk to the average of the three strongest. Food and nightlife rank moderately (0.66), and shopping is still close to chance (0.53): almost every guide has a Buy section full of markets and malls, so even several strong paragraphs don't separate a shopping capital from an average city. With 39 cities per label, single AUC values can be off by about 0.1, so the groups are more reliable than the order within them.

**Methods.** For every sampled quiz answer, each city recommended by only one of the two methods is scored by the weighted share of the user's activities that the hand labels say it offers. As a reference, the same score is computed for every gold city and every user.

| Method | Judged picks | Distinct cities | Relevance |
|---|---|---|---|
| Tag count, exclusive picks | 533 | 31 | 0.656 |
| Recommender, exclusive picks | 576 | 25 | 0.605 |
| Any gold city | 19,968 | 39 | 0.559 |

This reverses the first version, where the recommender's picks scored 0.585 against 0.496 for tag count: on the 1,000 cities, tag count's exclusive picks fit users better, and both beat a random gold city. To test whether the generality correction caused this, the comparison was rerun at weights of 0, 0.25 and 0.5, with the reading fixed in advance.

| Generality weight | Recommender | Tag count | Any gold city |
|---|---|---|---|
| 0 | 0.570 | 0.659 | 0.559 |
| 0.25 | 0.578 | 0.655 | 0.559 |
| **0.5** | **0.605** | **0.656** | **0.559** |

The correction is not the cause: the recommender's picks improve steadily with it, while tag count stays at about 0.66. This supports the weight chosen in tuning with independent data, which tuning alone could not do, since it measures relevance with the same tags. Why tag count's picks fit better is not settled. One candidate is its tie-break by population, since the hand labels say large famous cities offer almost every activity. With 25 and 31 cities behind the averages, the gap of 0.05 is suggestive rather than proven. Results are in [`reports/gold_tag_accuracy.csv`](../reports/gold_tag_accuracy.csv) and [`reports/gold_method_comparison.csv`](../reports/gold_method_comparison.csv).

## Limitations

- **Some labels barely rank cities.** Shopping is ranked about as well as chance against hand labels, and food and nightlife only moderately, because every Wikivoyage guide covers them by template. Recommendations driven by these labels rely mostly on the other parts of the score.
- **The recommender's picks fit hand labels less well than the tag-count baseline's.** The gap is 0.05 on about 25 to 30 cities each, and the generality correction is not its cause. A popularity prior is the next thing to test.
- **The catalogue reflects English-language readers.** Page views come from English Wikivoyage, so cities popular with English-speaking travellers rank higher. The cap of 40 per country limits this, but a city famous mainly among, for example, Chinese or German travellers can still be missing.
- **Content further down a guide can be missed.** Only the first two chunks of each section are used, so a long See section can hide what a city is known for: none of Kyoto's scored chunks mention its museums. Wikivoyage also splits its biggest cities into district pages, leaving the main article mostly about logistics, which made Rome rank in the bottom half for history in the first version. On the 1,000 cities, most of the biggest cities still have long main articles (Paris has 8,158 words), so coverage within an article matters more than district pages.
- **Budget has no global scale.** Guides describe prices relative to their own region, so Basra and Qom rank among the most expensive cities, Naples and Nijmegen among the cheapest, and Denver is labelled affordable. The small budget weight limits the damage, but these cities are still labelled affordable or not.
- **One guide can score high on everything.** A guide written enthusiastically throughout scores high on most labels: Gwangju ranks near the top for art, shopping, nightlife, festivals and food. The average of three chunks needs more than one enthusiastic paragraph, but not more than one enthusiastic writer. The generality correction limits how often such a city is recommended.
- **Text similarity follows language.** Liking a city mostly pulls in cities that share its language and culture, as the Tenerife example and the embedding map show. The small feedback weight keeps this effect modest after one like, but it grows with more feedback. Choosing a continent reduces it.
- **Small continents run out.** With at most two cities per country, a continent with few countries in the catalogue can't fill 30 recommendations. The demo says so, and suggests "Anywhere".
- **Pure tastes used to favour small specialist towns.** The generality penalty helps mixed quiz users, but for single-focus users it promotes cities with focused guides. In the first version, Humenné in Slovakia became the Culture Hunter's first recommendation. With a catalogue of famous cities this has mostly gone: the personas' top cities are now Punta Cana, Prague, El Nido and Fukuoka.
- **The evaluation checks behaviour more than quality.** The hand labels measure whether tags and picks match what a city offers, but not whether the suggestions are trips people would actually choose. That would need data on real trips or real users' feedback on these cities.
- **The gold set is small and LLM-assisted.** 39 cities are enough to separate labels that work from labels that don't, but not to rank labels precisely. The labels were drafted with an LLM and reviewed by one person, so a second, independent annotator would make them stronger.

## Tests

Unit tests in `tests/` cover the parts of the code with a clear, checkable rule: the activity score and the generality correction, the feedback weight, the rescaling of similarities, the budget adjustment, the cap per country, the continent filter and Turkey's place in Europe, the explanations, the quiz validation, and the evaluation maths (AUC, relevance against hand labels, persona weights and continent shares). There are 30 tests, run with:

```bash
python -m pytest
```

Each test builds a table of a few made-up cities with exactly the numbers it needs, so the expected answer can be worked out by hand and the tests run in under a second without the real data. Edge cases that the code guards against, such as unknown labels, unknown continents, scores with no spread or a single class in the AUC, have a test each. Data collection, zero-shot tagging and plotting are not unit-tested: they depend on the network, take hours of compute, or produce images, and are checked instead with the validation scripts below and by inspecting their output.

The JavaScript scoring is checked against the Python one by the parity test (see [Web demo](#web-demo)):

```bash
node --test tests/js/parity.test.mjs
```

On every push, a GitHub Actions workflow (`.github/workflows/ci.yml`) installs the pinned dependencies on a clean Linux machine, checks the code with the ruff linter, runs the unit tests and runs the parity test. Running on a fresh machine catches what local runs can miss, such as a file that was never committed or a package missing from `requirements.txt`. The settings the recommender needs live in `config.py`, which imports nothing heavy, so CI installs a CPU-only PyTorch and never loads it.

## Validation checks

Small scripts used to validate steps on a few cities before running them on all of them:

| Script | Purpose |
|---|---|
| `scripts/check_tags.py` | Zero-shot activity scores for a few well-known cities |
| `scripts/check_label_correlation.py` | Rank correlation between activity labels on a random sample of 100 cities |
| `scripts/check_tags_embedding.py` | Top cities per label for the embedding-similarity baseline |
| `scripts/check_recommender_quirks.py` | Activity profiles of cities that stood out in the evaluation, and the recommendations after liking Santa Cruz de Tenerife |

## Reproducing the evaluation

After the pipeline in the [README](../README.md#running-the-pipeline), run from the repository root:

```bash
python -m travel_recsys.features.f051tags_embedding
python -m travel_recsys.evaluation.label_correlation
python -m travel_recsys.evaluation.budget_quality
python -m travel_recsys.evaluation.compare_tagging
python -m travel_recsys.evaluation.personas
python -m travel_recsys.evaluation.tuning
python -m travel_recsys.evaluation.baseline
python -m travel_recsys.evaluation.gold_eval
python -m travel_recsys.evaluation.compare_aggregation
python -m travel_recsys.evaluation.figures
python -m travel_recsys.models.export_demo
node --test tests/js/parity.test.mjs
```

`gold_sample.py` draws the cities for the hand labels. It reuses every label already in `data/gold/gold_labels.csv`, including cells left empty as unclear, and leaves only new cities empty, so rerunning it never loses work. The first time it runs over existing labels, it saves a copy as `gold_labels_1608.csv`. It is not rerun after a change to the tags, so that every version is compared on the same cities.

How chunk scores are combined is set by `AGGREGATION` and `CHUNKS_USED` in `f050tags.py`. Changing them and rerunning `f050tags` takes minutes, since every chunk's score is already saved.

## Planned experiments

- A small popularity bonus from page views in the recommender's score, to test whether it closes the gap with the tag-count baseline on hand labels
- Scoring more chunks of the longest sections, or all of them (about 30,000 chunks, 2.5 times the current run), to recover content further down a guide, such as Kyoto's museums
- Leaving out the Buy section for shopping, which every guide fills by template, measured against the hand labels
- Scoring the embedding-similarity baseline against the hand labels, to confirm the zero-shot choice on independent data
- A larger gold set with a second, independent annotator
- `deberta-v3-base-zeroshot-v2.0` vs `deberta-v3-large-zeroshot-v2.0` for tagging, with the winning aggregation, at about a third of the run time
- Including the Buy section as a budget signal
- A country-level price index combined with text-based budget scores
- Fetching Wikivoyage district pages for the largest cities
- Page views from every language edition of Wikivoyage, to measure fame beyond English-speaking readers
- Removing the language and regional component from embeddings, by subtracting each continent's average embedding before measuring similarity
- Diversifying by content with maximal marginal relevance instead of a cap per country
- Dislike scenarios in the persona evaluation