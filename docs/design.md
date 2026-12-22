# Design and evaluation

This document explains the decisions behind each step of the [travel recommender](../README.md), what was tried, what didn't work, and how the recommender was evaluated and tuned.

## Pipeline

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
| 10 | `evaluation/baseline.py` | recommender, `selected_cities.csv` | `reports/baseline_comparison.csv` |
| 11 | `evaluation/gold_sample.py` | recommender, baselines | `data/gold/gold_labels.csv`, `data/gold/gold_groups.csv` |
| 12 | `evaluation/gold_eval.py` | `gold_labels.csv`, relative tags, recommender | `reports/gold_tag_accuracy.csv`, `reports/gold_method_comparison.csv` |
| 13 | `evaluation/figures.py` | `tuning_generality.csv`, `gold_tag_accuracy.csv`, embeddings | `docs/figures/*.png` |

Scripts are numbered in the order they run, and the letter shows what kind of step it is: `d` for data, `f` for features. Each step reads the previous step's output, so after changing one step, rerun it and every step after it. Everything after tagging is deterministic, so the same inputs always give the same recommendations.

## Data

### Candidate selection: population is a starting point, not a filter
The largest cities by population are not necessarily the most visited destinations. GeoNames provides a broad candidate list of 3,680 cities across 195 countries, and the quality of each city's Wikivoyage article then decides whether it has enough content to describe. Districts of larger cities (GeoNames feature code `PPLX`) are excluded so they don't compete with the city they belong to.

### Collecting data through an API, not scraping
Article text comes from the MediaWiki API as structured JSON. Page metadata is requested in batches of 50 titles, while full text is fetched per page. Requests identify the project with a `User-Agent` header and pause between calls, following Wikimedia's API guidelines.

Matching by name alone produced wrong matches, such as a Bulgarian town matched to the Wikivoyage page for the US state of Montana, and city names redirecting to regional articles. Each match is therefore verified by comparing the Wikivoyage page's coordinates with the GeoNames city's coordinates using the haversine distance. Of 2,057 name matches, 7 pages had no coordinates and 84 were more than 55 km from their city; both were rejected. When several cities share a page name, the closest one is kept, leaving 1,950 verified cities across 188 countries.

### Section selection as feature selection on text
Wikivoyage city articles mix two kinds of content: sections describing a city's character (Understand, See, Do, Buy, Eat, Drink) and sections about logistics (Get in, Get around, Sleep, Stay safe, Connect). Every city has an airport, hotels and safety advice, so logistics text makes cities look more similar to each other in embedding space, which is the opposite of what a recommender needs. Only the character sections and the introduction are kept. Sections are stored separately, so later steps can use them individually, for example tagging activities from See and Do. Articles with fewer than 300 words after cleaning are dropped, since that is too little text to describe a city. This leaves 1,608 cities, with a median of 1,560 words each.

The Sleep section is kept as a separate column, used only to estimate how affordable a city is, since hotel price ranges are a strong cost signal. It is excluded from embeddings and activity tags.

## Features

### Section-balanced embeddings for long texts
City profiles are embedded with `all-MiniLM-L6-v2`, a compact sentence-transformer that runs on a laptop. The model reads at most 256 tokens, while the median city text is about 1,500 words, so embedding the full text directly would only capture its opening. Each section is split into 150-word chunks, every chunk is embedded, chunks are averaged into section vectors, and section vectors are averaged into one city vector. Averaging per section first gives every section an equal say: otherwise long sections, such as Eat pages listing dozens of restaurants, would dominate a city's profile. City vectors are normalized to unit length, so cosine similarity reduces to a dot product. The result is 1,608 vectors of 384 dimensions, built from about 32,000 chunks.

### Activity and budget tags with zero-shot classification
Tags are assigned with a zero-shot natural language inference model (`deberta-v3-large-zeroshot-v2.0`), which scores how strongly a text implies a hypothesis such as "This place is good for beaches." This needs no labeled training data. Activity labels are scored independently, since a city can suit several activities, and each label takes its highest score across a city's text chunks: one clear paragraph about beaches is enough evidence. Budget is read from the Understand, Eat, Drink and Sleep sections, where guides discuss prices. To keep run time manageable on a laptop, at most two chunks per section are scored. All raw scores are saved, so tag thresholds can be tuned without rerunning the model.

To check that the labels capture distinct information, activity scores were compared with Spearman rank correlation, first on a random sample of 100 cities and then on all 1,608. No pair of labels exceeded 0.51 (hiking and nature), so all twelve labels were kept. The strongest correlations form sensible groups: culture (museums and history 0.49, history and architecture 0.48), outdoors (hiking and nature) and lively cities (nightlife and shopping 0.40, nightlife and food 0.37). The full matrix is in [`reports/label_correlations_deberta-v3-large-zeroshot-v2.0.csv`](../reports/label_correlations_deberta-v3-large-zeroshot-v2.0.csv).

### Baseline: embedding similarity for tagging
As a baseline, the same labels are scored by cosine similarity between each label sentence and each city's embedding, using the same template and embedding model, so only the method differs. It is far cheaper, since city embeddings already exist. An early observation: because a city's embedding averages all its sections, cities focused on one theme score higher on it than multi-faceted cities, so small beach towns outrank major cities that also have excellent beaches. The zero-shot method takes the strongest chunk instead of the average and should not have this weakness.

The two methods were compared across all 1,608 cities. Their scores correlate only moderately (Spearman 0.25 to 0.54 per label), and at the top they almost never agree: for most labels, none of the 20 highest-ranked cities is shared. Reviewing the largest disagreements shows why. Zero-shot ranks multi-faceted cities highly where they genuinely suit an activity, such as Chicago and Ohrid for beaches or Edinburgh for art, which the embedding method dilutes by averaging. The embedding method, in turn, ranks some cities near the top for almost every label, including inland cities for beaches, a sign of hubness: generic guides produce vectors close to every label prompt. Zero-shot classification is therefore used for tags, while embeddings are used for what they do well, measuring similarity between cities.

### Relative activity tags
With a fixed threshold of 0.75, three labels were assigned to most cities: food (86%), shopping (73%) and history (66%). The cause is Wikivoyage's structure rather than the cities: every guide has an Eat section, a Buy section and usually a History subsection, and since each label takes its strongest chunk, those sections almost always produce a high score. A tag that nearly every city has cannot help a user choose.

Tags are therefore assigned relative to other cities: a city gets a label when it is in the top 30% of cities for that label and its score is at least 0.75. Percentile ranks make every label comparable regardless of how its scores are distributed, and the absolute floor prevents labels that are already rare, such as beaches, from being filled up with weak matches. Each label now covers at most 30% of cities. A share of 30% was chosen over 25% because it left fewer cities without tags while keeping tags distinctive.

### Budget estimation: what worked and what didn't
Estimating how expensive a city is turned out to be the hardest part of tagging. The first version, averaging "affordable" vs "expensive" scores over all chunks, squeezed most large cities around 0.5, because most chunks say nothing about prices. Four variants were then compared: two hypotheses ("Visiting this place is affordable / expensive" and "Prices here are low / high"), each aggregated either over all chunks or over confident chunks only (scores below 0.3 or above 0.7). Hotel information from the Sleep section was added as a cost signal.

Averaging confident chunks fixed the squeeze, and both hypotheses recognise cheap destinations: Hanoi scores 0.04 with either. They differ on expensive cities. The "visiting" hypothesis places Oslo, Geneva, Zurich and Lisbon all between 0.44 and 0.53, so it cannot tell expensive cities apart at all. The "prices" hypothesis is the only variant that moves on them (Oslo 0.69, Zurich 0.67), which is why the recommender uses it, but it still rates Lisbon (0.67) as expensive as Zurich. The ranking extremes show the same problem at scale: the cities with the highest confident "prices" scores include Basra and Haiphong, while Naples and Nijmegen appear among the cheapest.

The underlying reason is that travel guides describe prices relative to the local context ("cheaper than Amsterdam", "pricier than the rest of the country"), so the text supports comparisons within a region but not a single global scale. Budget is therefore used only as a soft signal in recommendations, for cities with at least three confident chunks, and never as a filter. 11% of cities have no confident price chunks at all.

## Recommender

### A short quiz instead of a form
Users describe their taste through six "this or that" questions, each mapping to a few activity labels, plus one budget question ("How does your wallet feel about this trip?"). Picking between two concrete options is quicker and more fun than rating twelve activities on a scale, and it still produces a weight for every label: all 64 answer combinations give different weights. The answers also assign one of four personas (Slow Explorer, Culture Hunter, Trail Seeker, City Buzz Seeker), based on which group of labels gets the most weight. The persona is only a label shown to the user: recommendations always use the full weights. The quiz lives in `models/quiz.json`, so the planned web interface can use the same file.

### Scoring
Each city's score combines three parts:

- **Activity match:** the weighted average of the city's percentiles for the user's activities, minus half of the city's average percentile over all twelve labels (see below). Percentiles are used rather than raw scores for the same reason as in relative tags: they make labels comparable.
- **Similarity to feedback:** similarity to the cities the user liked, minus half the similarity to the cities they disliked. Dislikes count less because they are ambiguous (a user may reject a city for one reason only) and because similarity is broad: at full weight, one dislike would push down a whole region. This follows the Rocchio method from information retrieval, where negative feedback is traditionally weighted lower.
- **Budget:** when the user asks for an affordable trip, a small bonus or penalty of at most ±0.1, applied only where the budget estimate is reliable. It works as a tie-breaker between similar cities, in line with budget being a soft signal.

The share of the score given to feedback grows with the number of cities judged, as `n / (n + 12)`: 0.08 after one city, 0.33 after six and 0.5 after twelve. A fixed weight would either ignore early feedback or let a single click override the quiz. The value 12 was chosen by measurement (see [Tuning](#tuning-choosing-constants-by-measurement)).

Activity scores and similarities live on different scales: among the top candidates, activity scores fall in a narrow band, while raw similarities have their own spread. Similarities are therefore rescaled to the mean and spread of the activity scores before blending, so a weight means the same for both parts.

Without a correction, the weighted average rewards all-rounders: cities in the top 30% for almost every label score well for almost any mix of activities. Across all quiz answers, Málaga appeared in 78% of first lists, ranking above the 82nd percentile on 10 of the 12 labels. Subtracting a share of each city's general level rewards cities that stand out on what this user chose, rather than on everything. This is the same idea as TF-IDF, where terms that appear everywhere count less.

The final list is diversified with at most two cities per country, since cities in the same country often have similar guides and score alike. Each recommendation is explained by up to three activities where the city stands out for this user, ranked by their contribution to the score, plus similarity and budget when they apply. Scores are only meaningful for ranking within one list, not as probabilities.

### What "similar" means: text embeddings vs tag profiles
Two ways of measuring similarity between cities were compared on the same users: cosine similarity between text embeddings, and cosine similarity between activity profiles (each city's twelve percentiles, centred on 0.5 so the comparison looks at the shape of the profile rather than its overall level).

Before tuning, the two behaved very differently. After liking Cali, text similarity filled 8 of the 10 recommendations with Latin American cities and the other 2 with Spanish ones, and rescaling the scores did not change this, so the effect comes from the embeddings themselves. The clearest case is Santa Cruz de Tenerife: a Spanish city off the coast of Africa, whose 10 most similar recommendations were all in Latin America, including Santa Cruz in Bolivia. Guides to cities that share a language share vocabulary (plazas, colonial churches, local dishes, place names), and the embedding picks that up more than geography or activities. Liking Da Nang showed the same pull towards East and Southeast Asia, but also the strength of text similarity: the top pick was Huế, the historic city 100 km away, a strong suggestion for a culture-leaning traveller.

The map below shows the same effect for every city at once. All 193 Latin American cities form a single cluster, and the 39 Spanish and Portuguese cities sit at its edges rather than among the other European cities. In a t-SNE map, distances between groups are not meaningful, but neighbourhoods are: the nearest neighbours of Spanish and Portuguese cities are Latin American.

![t-SNE map of city embeddings](figures/embedding_map.png)

Tag similarity, by contrast, mostly repeated the quiz. After liking Da Nang, the strongest beach city in the data, no beach cities appeared. Since tag profiles come from the same percentiles as the activity score, they add little information the quiz doesn't already have. Text similarity is therefore used in the recommender, as the only source that adds information beyond the quiz, with its language-based pull documented as a known behaviour.

## Evaluation

### Test personas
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

![Coverage against relevance for each generality weight](figures/tuning_tradeoff.png)

A weight of 0.5 doubles the number of cities the quiz can recommend for a 3% loss in relevance. At 1, a small Cambodian town becomes the most common recommendation: cities that are average at everything start winning on small differences. Coverage figures for the personas are left out, since with four lists they barely change. Sheki stays the most common city at 0.5, but for a good reason: it's strong on exactly the mix quiz users most often choose (history, architecture, hiking and nature), while being weak on beaches and nightlife, so the penalty affects it less than true all-rounders.

**Feedback prior.** Four values, doubling each time, were run on the persona scenarios. The rule: the smallest value where at least 75% of the quiz list survives one like on average, so feedback stays as responsive as possible without one click replacing the list.

| Prior | Weight after one like | Mean overlap | Worst overlap | Regional pull |
|---|---|---|---|---|
| 6 | 0.14 | 0.64 | 0.4 | +0.15 |
| **12** | **0.08** | **0.83** | **0.7** | **+0.05** |
| 24 | 0.04 | 0.89 | 0.8 | +0.03 |
| 48 | 0.02 | 0.91 | 0.8 | 0.00 |

The order mattered: before the generality weight was set, the same rule chose 24, because the packed all-rounders at the top made feedback oversensitive. Spreading out the top of the ranking fixed both problems at once. Results are in [`reports/tuning_generality.csv`](../reports/tuning_generality.csv) and [`reports/tuning_feedback.csv`](../reports/tuning_feedback.csv).

### Comparison with simple baselines
Two baselines show whether the recommender's extra parts are worth having. **Popularity** recommends the ten largest cities to everyone and ignores the quiz: any recommender has to beat it. **Tag count** ranks cities by the weighted share of the user's activities they are tagged with, breaking ties by population: it is the simplest recommender that still uses the quiz, with no percentiles, feedback or correction for all-rounders. All three methods run on the same 64 quiz answers with the same cap per country. Budget is left out, since the baselines have no budget logic, which is why the recommender covers 193 cities here rather than the 236 reported with both budget answers.

Two relevance measures are reported, one favouring each side, so that neither method wins by construction: the average activity percentile of the recommended cities (favours the recommender, which ranks by percentiles) and the share of the user's activities they are tagged with (favours tag count, which ranks by exactly that).

| Method | Distinct cities | Most common city | Percentile match | Tag share | Median population |
|---|---|---|---|---|---|
| Popularity | 10 | Shanghai, 100% | 0.53 | 0.30 | 14.7M |
| Tag count | 184 | Dordrecht, 22% | 0.78 | 0.71 | 1.27M |
| Recommender | 193 | Sheki, 30% | 0.84 | 0.64 | 343k |

Popularity matches users no better than random cities would: an average city sits at the 50th percentile, and each tag covers about 30% of cities. Tag count is a strong baseline. Each method wins on the measure that favours it, so these numbers alone cannot say which one picks better cities. The median population of tag count is inflated by its tie-break, and isn't comparable. The hand labels below settle the comparison. Results are in [`reports/baseline_comparison.csv`](../reports/baseline_comparison.csv).

### Accuracy against hand labels
Without labelled data, every check above measures how the system behaves, not whether its tags and picks are right. A small gold set gives an independent reference: 36 cities labelled for all twelve activities, with 1 meaning the activity is a real reason to visit, 0 meaning it isn't, and an empty cell where the answer was unclear (5 of 432 cells).

The cities come from two groups. 16 are famous cities that can be judged with confidence (19 were chosen, 3 were missing from the data), used to measure tag accuracy. 20 are the cities on which the two personalised methods disagree most often across quiz answers: the 10 most frequent picks made only by the recommender and the 10 made only by tag count. The labels were drafted with an LLM from general knowledge of each city and reviewed and corrected by hand. Labelling was blind: the table showed only city and country, in shuffled order, with no tags, scores or group. Since famous cities have long, rich guides, tag accuracy on them is probably an upper bound. The labels are in [`data/gold/gold_labels.csv`](../data/gold/gold_labels.csv).

**Tag accuracy.** Precision is the share of a label's tags that the hand labels confirm. Recall is the share of hand-labelled positives that carry the tag. The base rate is the share of cities labelled 1, the precision a random guess would reach. AUC measures the percentiles underneath the tags without any cut: the probability that a city labelled 1 has a higher percentile than one labelled 0, where 0.5 is random.

| Label | Base rate | Precision | Recall | AUC |
|---|---|---|---|---|
| Beaches | 0.28 | 0.88 | 0.70 | 0.98 |
| Hiking | 0.39 | 0.75 | 0.43 | 0.82 |
| Nature | 0.43 | 0.50 | 0.33 | 0.75 |
| Festivals | 0.52 | 0.75 | 0.35 | 0.75 |
| Architecture | 0.81 | 0.96 | 0.76 | 0.68 |
| Art | 0.56 | 0.67 | 0.50 | 0.64 |
| Museums | 0.64 | 0.72 | 0.57 | 0.63 |
| Nightlife | 0.53 | 0.55 | 0.58 | 0.61 |
| History | 0.66 | 0.68 | 0.57 | 0.55 |
| Relaxation | 0.42 | 0.44 | 0.53 | 0.49 |
| Food | 0.64 | 0.65 | 0.48 | 0.47 |
| Shopping | 0.56 | 0.56 | 0.25 | 0.44 |
| **All** | **0.53** | **0.68** | **0.51** | **0.65** |

![AUC of each activity label against hand labels](figures/tag_auc.png)

The labels split into clear groups. Concrete, physical features (beaches, hiking, nature, festivals) are ranked well, since a guide only describes a beach or a named festival when the city has one. Food, shopping, history and relaxation are ranked about as well as chance. These are the topics the Wikivoyage template guarantees text for: every guide has an Eat section, a Buy section and usually a History subsection, so every city has a strong paragraph about them and the strongest-chunk score cannot tell a food capital from an average town. This is the same cause as the 86% food tags with a fixed threshold: relative tags fixed how many cities get the label, but not the order within it. Hiking still ranks well overall despite Kolding at the top: one visible error doesn't make the ranking wrong. With 36 cities per label, single AUC values can be off by about 0.1, so the groups are more reliable than the order within them.

**Methods.** For every quiz answer, each city recommended by only one of the two methods is scored by the weighted share of the user's activities that the hand labels say it offers. As a reference, the same score is computed for every gold city and every user.

| Method | Judged picks | Distinct cities | Relevance |
|---|---|---|---|
| Recommender, exclusive picks | 117 | 17 | 0.585 |
| Any gold city | 2,304 | 36 | 0.538 |
| Tag count, exclusive picks | 118 | 15 | 0.496 |

Where the methods disagree, the recommender's picks fit users better than the baseline's, and the baseline's picks are slightly worse than a random city from the gold set: its population tie-break favours large cities that carry the user's tags, often for the unreliable labels. With 17 and 15 cities behind the averages, the gap of 0.09 is suggestive rather than proven, but it points the same way as the percentile match and the coverage. The reference level is demanding, since half the gold set is famous cities that offer almost everything. Results are in [`reports/gold_tag_accuracy.csv`](../reports/gold_tag_accuracy.csv) and [`reports/gold_method_comparison.csv`](../reports/gold_method_comparison.csv).

## Limitations

- **Some labels barely rank cities.** Food, shopping, history and relaxation are ranked about as well as chance against hand labels, because every Wikivoyage guide covers them by template. Recommendations driven by these labels rely mostly on the other parts of the score.
- **Large cities with district articles.** Wikivoyage splits its biggest cities into district pages, leaving the main article mostly about logistics. Rome, for example, ranks in the bottom half of cities for history. Fetching district pages would fix this.
- **Budget has no global scale.** Sydney (0.13) and Denver (0.09) score as cheaper than most cities, while Kyoto scores 0.99, because guides describe prices relative to their own region. The small budget weight limits the damage, but these cities are still labelled affordable.
- **One strong paragraph is enough for a tag.** Each label takes the strongest chunk, which helps multi-faceted cities but also means a single enthusiastic paragraph can max out a score. Kolding in Denmark ranks first of all cities for both hiking and nature, and Moss in Norway ranks among the top cities for beaches.
- **Text similarity follows language.** Liking a city mostly pulls in cities that share its language and culture, as the Tenerife example and the embedding map show. The small feedback weight keeps this effect modest after one like, but it grows with more feedback.
- **Pure tastes favour smaller specialist towns.** The generality penalty helps mixed quiz users, but for single-focus users it promotes towns with short, focused guides: Humenné in Slovakia became the Culture Hunter's first recommendation. The shift appears as soon as the penalty is switched on, so a smaller weight would not avoid it, and real users come out of the quiz with mixed weights.
- **The evaluation checks behaviour more than quality.** The hand labels measure whether tags and picks match what a city offers, but not whether the suggestions are trips people would actually choose. That can only be measured against real choices, which is the goal of the collaborative-filtering phase.
- **The gold set is small and LLM-assisted.** 36 cities are enough to separate labels that work from labels that don't, but not to rank labels precisely. The labels were drafted with an LLM and reviewed by one person, so a second, independent annotator would make them stronger.

## Tests

Unit tests in `tests/` cover the parts of the code with a clear, checkable rule: the activity score and the generality correction, the feedback weight, the rescaling of similarities, the budget adjustment, the cap per country, the explanations, and the evaluation maths (AUC, relevance against hand labels, persona weights and continent shares). There are 23 tests, run with:

```bash
python -m pytest
```

Each test builds a table of a few made-up cities with exactly the numbers it needs, so the expected answer can be worked out by hand and the tests run in seconds without the real data. Edge cases that the code guards against, such as unknown labels, scores with no spread or a single class in the AUC, have a test each. Data collection, zero-shot tagging and plotting are not unit-tested: they depend on the network, take hours of compute, or produce images, and are checked instead with the validation scripts below and by inspecting their output.

On every push, a GitHub Actions workflow (`.github/workflows/ci.yml`) installs the pinned dependencies on a clean Linux machine, checks the code with the ruff linter and runs the tests. Running on a fresh machine catches what local runs can miss, such as a file that was never committed or a package missing from `requirements.txt`. Three files have a documented exception for long lines in `pyproject.toml`, to be shortened later.

## Validation checks

Small scripts used to validate steps on a few cities before running them on all of them:

| Script | Purpose |
|---|---|
| `scripts/check_tags.py` | Zero-shot activity and budget scores for a few well-known cities |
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
python -m travel_recsys.evaluation.figures
```

`gold_sample.py` drew the cities for the hand labels once. It refuses to run while `data/gold/gold_labels.csv` exists, so the labels can't be overwritten by accident.

## Planned experiments

- Averaging over chunks instead of taking the strongest one for food, shopping and history, or leaving out the section that always mentions them, measured against the hand labels
- Scoring the embedding-similarity baseline against the hand labels, to confirm the zero-shot choice on independent data
- A larger gold set with a second, independent annotator
- `deberta-v3-base-zeroshot-v2.0` vs `deberta-v3-large-zeroshot-v2.0` for tagging
- Including the Buy section as a budget signal
- An improved embedding baseline that takes the maximum similarity over chunks instead of the city average
- A country-level price index combined with text-based budget scores
- Fetching Wikivoyage district pages for the largest cities
- Removing the language and regional component from embeddings, by subtracting each continent's average embedding before measuring similarity
- Diversifying by content with maximal marginal relevance instead of a cap per country
- Dislike scenarios in the persona evaluation
