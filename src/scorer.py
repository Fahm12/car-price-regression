"""The exported model, scored in plain Python.

Same arithmetic as docs/app.js, so a test can hold the two against each other.
"""

import json

MODEL_PATH = "docs/model.json"


def load(path=MODEL_PATH):
    with open(path) as handle:
        return json.load(handle)


def predict(model, car):
    """A price estimate from a dict of features. Missing numbers use the mean."""
    total = model["intercept"]
    for feature in model["numeric"]:
        value = car.get(feature["name"])
        if value is None:
            value = feature["mean"]
        total += ((value - feature["mean"]) / feature["scale"]) * feature["coef"]
    for feature in model["categorical"]:
        value = car.get(feature["name"])
        if value in feature["coefs"]:
            total += feature["coefs"][value]
    return total
