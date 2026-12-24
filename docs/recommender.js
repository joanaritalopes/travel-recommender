export function buildModel(json, buffer) {
  const embeddings = new Float32Array(buffer);
  const n = json.cities.title.length;
  const dim = json.embedding_dim;
  if (embeddings.length !== n * dim) {
    throw new Error(`expected ${n * dim} embedding values, got ${embeddings.length}`);
  }
  return {
    ...json,
    n,
    dim,
    embeddings,
    labelIndex: Object.fromEntries(json.labels.map((label, i) => [label, i])),
  };
}

export function answersToWeights(quiz, answers) {
  const points = new Map();
  quiz.questions.forEach((question, i) => {
    for (const label of question.options[answers[i]].labels) {
      points.set(label, (points.get(label) ?? 0) + 1);
    }
  });
  const total = [...points.values()].reduce((a, b) => a + b, 0);
  return [...points.entries()]
    .sort((a, b) => b[1] - a[1])
    .map(([label, count]) => [label, count / total]);
}

export function budgetFromAnswer(quiz, answer) {
  return quiz.budget_question.options[answer].budget;
}

export function continentFromAnswer(quiz, answer) {
  return quiz.region_question.options[answer].continent;
}

export function personaFor(quiz, weights) {
  const weightOf = Object.fromEntries(weights);
  let best = null;
  let bestTotal = -Infinity;
  for (const persona of quiz.personas) {
    const total = persona.labels.reduce((sum, label) => sum + (weightOf[label] ?? 0), 0);
    if (total > bestTotal) {
      best = persona.name;
      bestTotal = total;
    }
  }
  return best;
}

function mean(values) {
  return values.reduce((a, b) => a + b, 0) / values.length;
}

function std(values) {
  const m = mean(values);
  return Math.sqrt(values.reduce((sum, v) => sum + (v - m) ** 2, 0) / (values.length - 1));
}

function rankPct(values) {
  const order = values.map((_, i) => i).sort((a, b) => values[a] - values[b]);
  const ranks = new Array(values.length);
  let start = 0;
  while (start < order.length) {
    let end = start;
    while (end + 1 < order.length && values[order[end + 1]] === values[order[start]]) end++;
    const averageRank = (start + end) / 2 + 1;
    for (let j = start; j <= end; j++) ranks[order[j]] = averageRank / values.length;
    start = end + 1;
  }
  return ranks;
}

function matchScale(values, reference) {
  const spread = std(values);
  const referenceSpread = std(reference);
  if (spread === 0 || referenceSpread === 0) return rankPct(values);
  const m = mean(values);
  const referenceMean = mean(reference);
  return values.map((v) => ((v - m) / spread) * referenceSpread + referenceMean);
}

function activityScores(model, weights) {
  const { percentiles, general } = model.cities;
  const totalWeight = weights.reduce((sum, [, w]) => sum + w, 0);
  const columns = weights.map(([label, w]) => [model.labelIndex[label], w]);
  return percentiles.map((row, i) => {
    const match = columns.reduce((sum, [column, w]) => sum + row[column] * w, 0) / totalWeight;
    return match - model.settings.generality_weight * general[i];
  });
}

function meanSimilarity(model, positions) {
  const { embeddings, dim, n } = model;
  const result = new Array(n).fill(0);
  for (const p of positions) {
    const offset = p * dim;
    for (let i = 0; i < n; i++) {
      let dot = 0;
      const rowOffset = i * dim;
      for (let d = 0; d < dim; d++) dot += embeddings[rowOffset + d] * embeddings[offset + d];
      result[i] += dot;
    }
  }
  return result.map((v) => v / positions.length);
}

function rawSimilarity(model, liked, disliked) {
  const raw = new Array(model.n).fill(0);
  if (liked.length) meanSimilarity(model, liked).forEach((v, i) => { raw[i] += v; });
  if (disliked.length) {
    meanSimilarity(model, disliked).forEach((v, i) => { raw[i] -= model.settings.dislike_weight * v; });
  }
  return raw;
}

function explain(model, i, weights, liked, budget, similarityPct, bonus) {
  const { match_percentile: threshold, max_reasons: maxReasons } = model.settings;
  const row = model.cities.percentiles[i];
  const labels = weights
    .filter(([label]) => row[model.labelIndex[label]] >= threshold)
    .map(([label, w]) => [label, w * row[model.labelIndex[label]]])
    .sort((a, b) => b[1] - a[1])
    .slice(0, maxReasons)
    .map(([label]) => label);
  const similar = liked.length > 0 && similarityPct[i] >= threshold;
  const affordable = budget === "affordable" && bonus > 0;
  const parts = [...labels];
  if (similar) parts.push(`similar to ${liked.map((p) => model.cities.title[p]).join(", ")}`);
  if (affordable) parts.push("affordable");
  return { labels, similar, affordable, reason: parts.join(", ") };
}

export function recommend(model, { weights, liked = [], disliked = [], budget = "any", k = 10, continent = null }) {
  if (continent && !model.cities.continent.includes(continent)) {
    throw new Error(`no cities on continent: ${continent}`);
  }
  const judged = new Set([...liked, ...disliked]);
  const nJudged = liked.length + disliked.length;
  const similarityWeight = weights.length ? nJudged / (nJudged + model.settings.feedback_prior) : 1;

  const activity = activityScores(model, weights);
  const raw = rawSimilarity(model, liked, disliked);
  const similarityPct = rankPct(raw);
  const similarity = matchScale(raw, activity);
  const bonus = model.cities.budget_bonus.map((b) => (budget === "affordable" ? b : 0));
  const popularity = model.cities.popularity.map((p) => model.settings.popularity_weight * p);
  const factor = 10 ** model.settings.score_decimals;
  const score = activity.map(
    (a, i) => Math.round(((1 - similarityWeight) * a + similarityWeight * similarity[i] + bonus[i] + popularity[i]) * factor) / factor,
  );

  const ranked = score
    .map((_, i) => i)
    .filter((i) => !judged.has(i))
    .filter((i) => !continent || model.cities.continent[i] === continent)
    .sort((a, b) => score[b] - score[a] || a - b);
  const perCountry = new Map();
  const chosen = [];
  for (const i of ranked) {
    const country = model.cities.country[i];
    if ((perCountry.get(country) ?? 0) < model.settings.max_per_country) {
      perCountry.set(country, (perCountry.get(country) ?? 0) + 1);
      chosen.push({ position: i, score: score[i], ...explain(model, i, weights, liked, budget, similarityPct, bonus[i]) });
    }
    if (chosen.length === k) break;
  }
  return chosen;
}