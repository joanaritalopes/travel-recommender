import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import { test } from "node:test";

import {
  answersToWeights,
  budgetFromAnswer,
  buildModel,
  continentFromAnswer,
  personaFor,
  recommend,
} from "../../docs/recommender.js";

const read = (path) => readFileSync(new URL(path, import.meta.url));
const json = JSON.parse(read("../../docs/data/cities.json"));
const buffer = read("../../docs/data/embeddings.bin");
const model = buildModel(json, buffer.buffer.slice(buffer.byteOffset, buffer.byteOffset + buffer.byteLength));
const cases = JSON.parse(read("./reference_cases.json"));

cases.forEach((reference, index) => {
  test(`case ${index} matches the Python recommender`, () => {
    const weights = answersToWeights(model.quiz, reference.answers);
    assert.equal(personaFor(model.quiz, weights), reference.persona);

    const result = recommend(model, {
      weights,
      liked: reference.liked,
      disliked: reference.disliked,
      budget: budgetFromAnswer(model.quiz, reference.budget_answer),
      continent: continentFromAnswer(model.quiz, reference.region_answer),
      k: reference.expected.length,
    });

    assert.deepEqual(result.map((city) => city.position), reference.expected.map(([position]) => position));
    result.forEach((city, i) => {
      const [, score, reason] = reference.expected[i];
      assert.ok(Math.abs(city.score - score) < 0.0015, `score ${city.score} vs ${score}`);
      assert.equal(city.reason, reason);
    });
  });
});