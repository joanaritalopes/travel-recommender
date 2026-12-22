const PAGE_SIZE = 10;
const app = document.getElementById("app");
const countryNames = new Intl.DisplayNames(["en"], { type: "region" });

let data;
let answers = [];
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

function displayTitle(title) {
  return title.replace(/\s*\(.*\)$/, "");
}

function guideUrl(title) {
  return "https://en.wikivoyage.org/wiki/" + encodeURIComponent(title.replaceAll(" ", "_"));
}

function allQuestions() {
  return [...data.quiz.questions, data.quiz.budget_question];
}

function render(html) {
  app.innerHTML = `<section class="screen">${html}</section>`;
  const heading = app.querySelector("h1, h2");
  if (heading) {
    heading.setAttribute("tabindex", "-1");
    heading.focus({ preventScroll: true });
  }
  window.scrollTo({ top: 0 });
}

function showStart() {
  answers = [];
  shown = PAGE_SIZE;
  render(`
    <div class="start">
      <div class="big-emoji" aria-hidden="true">🧭</div>
      <h1>Where should you go next?</h1>
      <p class="muted">Seven quick questions, then ten cities picked for you from ${data.cities.length.toLocaleString("en")} travel guides.</p>
      <button class="primary" data-action="begin">Start</button>
    </div>
  `);
}

function showQuestion() {
  const questions = allQuestions();
  const index = answers.length;
  const question = questions[index];
  const percent = (index / questions.length) * 100;
  render(`
    <div class="progress" aria-hidden="true"><span style="width: ${percent}%"></span></div>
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
}

function cityItems(entries) {
  return entries.map(([position, reason]) => {
    const [title, country] = data.cities[position];
    const reasons = reason ? reason.split(", ") : [];
    return `
      <li class="city">
        <h3>${escape(displayTitle(title))}</h3>
        <span class="country">${flag(country)} ${escape(countryName(country))}</span>
        <div>
          <div class="reasons">${reasons.map((r) => `<span>${escape(r)}</span>`).join("")}</div>
          <div class="city-actions">
            <button class="link-button" data-action="more" data-value="${position}">More like this</button>
            <a href="${guideUrl(title)}" target="_blank" rel="noopener">Read the guide</a>
          </div>
        </div>
      </li>
    `;
  }).join("");
}

function currentResult() {
  return data.results[answers.join("")];
}

function showResults() {
  const result = currentResult();
  const persona = data.quiz.personas.find((p) => p.name === result.persona);
  const visible = result.cities.slice(0, shown);
  render(`
    <div class="persona">
      <div class="big-emoji" aria-hidden="true">${persona.emoji ?? ""}</div>
      <h2>You're a ${escape(persona.name)}</h2>
      <p>${escape(persona.description ?? "")}</p>
    </div>
    <ol class="cities">${cityItems(visible)}</ol>
    <div class="list-actions">
      ${shown < result.cities.length
        ? `<button class="primary" data-action="next-page">Show me ${PAGE_SIZE} more</button>`
        : `<span class="muted">That's all ${result.cities.length} of your best matches.</span>`}
      <button class="link-button" data-action="restart">Take the quiz again</button>
    </div>
  `);
}

function showMoreLike(position) {
  const result = currentResult();
  const [title] = data.cities[position];
  render(`
    <p class="step">Because you liked</p>
    <h2>${escape(displayTitle(title))}</h2>
    <p class="muted">The same quiz answers, now also leaning towards cities with guides like this one.</p>
    <ol class="cities">${cityItems(result.more[position])}</ol>
    <div class="list-actions">
      <button class="primary" data-action="results">Back to my list</button>
      <button class="link-button" data-action="restart">Take the quiz again</button>
    </div>
  `);
}

app.addEventListener("click", (event) => {
  const button = event.target.closest("[data-action]");
  if (!button) return;
  const { action, value } = button.dataset;
  if (action === "begin") showQuestion();
  if (action === "answer") {
    answers.push(Number(value));
    answers.length < allQuestions().length ? showQuestion() : showResults();
  }
  if (action === "back") {
    answers.pop();
    showQuestion();
  }
  if (action === "next-page") {
    shown += PAGE_SIZE;
    showResults();
  }
  if (action === "more") showMoreLike(value);
  if (action === "results") showResults();
  if (action === "restart") showStart();
});

fetch("data/recommendations.json")
  .then((response) => response.json())
  .then((json) => {
    data = json;
    showStart();
  })
  .catch(() => {
    app.innerHTML = `<p class="loading">The recommendations couldn't be loaded. Please try again later.</p>`;
  });
