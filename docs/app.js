const form = document.getElementById("car-form");
const priceOut = document.getElementById("price");
const bandOut = document.getElementById("band");
const noteOut = document.getElementById("note");
let model = null;

function money(value) {
  return "$" + Math.round(value).toLocaleString("en-US");
}

function readForm() {
  const car = {};
  for (const input of form.querySelectorAll("input[data-numeric]")) {
    car[input.dataset.numeric] = input.value === "" ? null : Number(input.value);
  }
  for (const select of form.querySelectorAll("select[data-categorical]")) {
    car[select.dataset.categorical] = select.value;
  }
  return car;
}

function render() {
  if (!model) return;
  const price = predict(model, readForm());
  const mae = model.metrics.linear_mae;
  priceOut.textContent = money(price);
  bandOut.textContent =
    "Typical miss on data it never saw: " + money(mae) +
    ", so the honest range is " + money(Math.max(0, price - mae)) + " to " + money(price + mae) + ".";
}

function fillDefaults() {
  for (const input of form.querySelectorAll("input[data-numeric]")) {
    const value = model.defaults.numeric[input.dataset.numeric];
    input.value = value;
    input.placeholder = value;
  }
  for (const select of form.querySelectorAll("select[data-categorical]")) {
    const name = select.dataset.categorical;
    const options = model.categorical.find((entry) => entry.name === name).coefs;
    select.innerHTML = "";
    for (const category of Object.keys(options)) {
      const option = document.createElement("option");
      option.value = category;
      option.textContent = category;
      select.appendChild(option);
    }
    select.value = model.defaults.categorical[name];
  }
}

async function start() {
  try {
    const response = await fetch("model.json");
    model = await response.json();
    fillDefaults();
    noteOut.textContent =
      "Trained on " + model.metrics.n_train + " cars, tested on " + model.metrics.n_test +
      " it never saw. Linear model: MAE " + money(model.metrics.linear_mae) +
      " against " + money(model.metrics.baseline_mae) + " for always guessing the median price. " +
      "The random forest in the repo does better (" + money(model.metrics.forest_mae) + "), but this page runs the arithmetic itself, so it ships the model you can read.";
    render();
  } catch (error) {
    noteOut.textContent = "Could not load model.json: " + error.message;
  }
}

form.addEventListener("input", render);
form.addEventListener("submit", (event) => event.preventDefault());
start();
