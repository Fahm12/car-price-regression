// The scoring arithmetic, in one place so the page and the tests use the same code.
function predict(model, car) {
  let total = model.intercept;
  for (const feature of model.numeric) {
    let value = car[feature.name];
    if (value === null || value === undefined || Number.isNaN(value)) {
      value = feature.mean;
    }
    total += ((value - feature.mean) / feature.scale) * feature.coef;
  }
  for (const feature of model.categorical) {
    const value = car[feature.name];
    if (Object.prototype.hasOwnProperty.call(feature.coefs, value)) {
      total += feature.coefs[value];
    }
  }
  return total;
}

if (typeof module !== "undefined" && module.exports) {
  module.exports = { predict };
}
