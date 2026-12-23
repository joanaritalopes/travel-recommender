import {
  answersToWeights,
  budgetFromAnswer,
  buildModel,
  continentFromAnswer,
  personaFor,
  recommend,
} from "./recommender.js";

const PAGE_SIZE = 10;
const MAX_CITIES = 30;
const app = document.getElementById("app");
const countryNames = new Intl.DisplayNames(["en"], { type: "region" });

let model;
let answers = [];
let liked = [];
let disliked = [];
let shown = PAGE_SIZE;

function escape(text) {
  const div = document.createElement("div");
  div.textContent = text;
  return div.innerHTML;
}

function flag(code) {
  if (!/^[A-Z]{2}$/.test(code)) return "";
  return String.fromCodePoint(...[...code].map((letter) => 0x1f1a5 + letter.charCodeAt(0)));
}

function countryName(code) {
  try {
    return countryNames.of(code);
  } catch {
    return code;
  }
}

function cityName(position) {
  return model.cities.title[position].replace(/\s*\(.*\)$/, "");
}

function guideUrl(position) {
  return "https://en.wikivoyage.org/wiki/" + encodeURIComponent(model.cities.title[position].replaceAll(" ", "_"));
}

function allQuestions() {
  return [model.quiz.region_question, ...model.quiz.questions, model.quiz.budget_question];
}

function render(html) {
  app.innerHTML = `<section class="screen">${html}</section>`;
  const heading = app.querySelector("h1, h2");
  if (heading) {
    heading.setAttribute("tabindex", "-1");
    heading.focus({ preventScroll: true });
  }
}

function showStart() {
  answers = [];
  liked = [];
  disliked = [];
  shown = PAGE_SIZE;
  render(`
    <div class="start">
      <div class="big-emoji" aria-hidden="true">🧭</div>
      <h1>Where should you go next?</h1>
      <p class="muted">${allQuestions().length} quick questions, then ten cities picked for you from ${model.n.toLocaleString("en")} travel guides.</p>
      <button class="primary" data-action="begin">Start</button>
    </div>
  `);
  window.scrollTo({ top: 0 });
}

function showQuestion() {
  const questions = allQuestions();
  const index = answers.length;
  const question = questions[index];
  render(`
    <div class="progress" aria-hidden="true"><span style="width: ${(index / questions.length) * 100}%"></span></div>
    <p class="step">Question ${index + 1} of ${questions.length}</p>
    <h2>${escape(question.text)}</h2>
    <div class="options">
      ${question.options.map((option, i) => `
        <button class="option" data-action="answer" data-value="${i}">
          <span class="emoji" aria-hidden="true">${option.emoji ?? ""}</span>
          <span>${escape(option.text)}</span>
        </button>
      `).join("")}
    </div>
    ${index > 0 ? `<button class="link-button" data-action="back">Back</button>` : ""}
  `);
  window.scrollTo({ top: 0 });
}

function reasonChips(city) {
  const chips = city.labels.map((label) => `<span>${escape(label)}</span>`);
  if (city.similar) chips.push(`<span class="similar">like the cities you liked</span>`);
  if (city.affordable) chips.push(`<span>affordable</span>`);
  return chips.join("");
}

function cityItems(cities) {
  return cities.map((city) => {
    const country = model.cities.country[city.position];
    return `
      <li class="city">
        <h3>${escape(cityName(city.position))}</h3>
        <span class="country">${flag(country)} ${escape(countryName(country))}</span>
        <div>
          <div class="reasons">${reasonChips(city)}</div>
          <div class="city-actions">
            <button class="vote" data-action="like" data-value="${city.position}">👍 More like this</button>
            <button class="vote" data-action="dislike" data-value="${city.position}">👎 Not for me</button>
            <a href="${guideUrl(city.position)}" target="_blank" rel="noopener">Read the guide</a>
          </div>
        </div>
      </li>
    `;
  }).join("");
}

function feedbackSummary() {
  if (!liked.length && !disliked.length) return "";
  const chip = (position, list) => `
    <span class="chip">${list === "liked" ? "👍" : "👎"} ${escape(cityName(position))}
      <button data-action="undo" data-list="${list}" data-value="${position}" aria-label="Remove ${escape(cityName(position))}">×</button>
    </span>`;
  return `
    <div class="feedback">
      ${liked.map((p) => chip(p, "liked")).join("")}
      ${disliked.map((p) => chip(p, "disliked")).join("")}
      <button class="link-button" data-action="clear">Clear</button>
    </div>
  `;
}

function listEnd(cities, regionName) {
  if (cities.length < shown) {
    return `<span class="muted">That's every match we have in ${escape(regionName)}, with at most two cities per country. Take the quiz again and pick "Anywhere" for more.</span>`;
  }
  if (shown >= MAX_CITIES) return `<span class="muted">That's your top ${MAX_CITIES}.</span>`;
  return `<button class="primary" data-action="next-page">Show me ${PAGE_SIZE} more</button>`;
}

function showResults({ scroll = true } = {}) {
  const continent = continentFromAnswer(model.quiz, answers[0]);
  const regionName = model.quiz.region_question.options[answers[0]].text;
  const weights = answersToWeights(model.quiz, answers.slice(1, -1));
  const persona = model.quiz.personas.find((p) => p.name === personaFor(model.quiz, weights));
  const cities = recommend(model, {
    weights,
    liked,
    disliked,
    budget: budgetFromAnswer(model.quiz, answers.at(-1)),
    continent,
    k: shown,
  });
  render(`
    <div class="persona">
      <div class="big-emoji" aria-hidden="true">${persona.emoji ?? ""}</div>
      <h2>You're a ${escape(persona.name)}</h2>
      <p>${escape(persona.description ?? "")}</p>
      ${continent ? `<p class="muted">Cities in ${escape(regionName)}</p>` : ""}
    </div>
    ${feedbackSummary()}
    <ol class="cities">${cityItems(cities)}</ol>
    <div class="list-actions">
      ${listEnd(cities, regionName)}
      <button class="link-button" data-action="restart">Take the quiz again</button>
    </div>
  `);
  if (scroll) window.scrollTo({ top: 0 });
}

function vote(list, position) {
  liked = liked.filter((p) => p !== position);
  disliked = disliked.filter((p) => p !== position);
  (list === "liked" ? liked : disliked).push(position);
  showResults();
}

app.addEventListener("click", (event) => {
  const button = event.target.closest("[data-action]");
  if (!button) return;
  const { action, value, list } = button.dataset;
  const position = Number(value);
  if (action === "begin") showQuestion();
  if (action === "answer") {
    answers.push(position);
    answers.length < allQuestions().length ? showQuestion() : showResults();
  }
  if (action === "back") {
    answers.pop();
    showQuestion();
  }
  if (action === "like") vote("liked", position);
  if (action === "dislike") vote("disliked", position);
  if (action === "undo") {
    if (list === "liked") liked = liked.filter((p) => p !== position);
    else disliked = disliked.filter((p) => p !== position);
    showResults();
  }
  if (action === "clear") {
    liked = [];
    disliked = [];
    showResults();
  }
  if (action === "next-page") {
    shown += PAGE_SIZE;
    showResults({ scroll: false });
  }
  if (action === "restart") showStart();
});

Promise.all([
  fetch("data/cities.json").then((response) => response.json()),
  fetch("data/embeddings.bin").then((response) => response.arrayBuffer()),
])
  .then(([json, buffer]) => {
    model = buildModel(json, buffer);
    showStart();
  })
  .catch(() => {
    app.innerHTML = `<p class="loading">The recommendations couldn't be loaded. Please try again later.</p>`;
  });
