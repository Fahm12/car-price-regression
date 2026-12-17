"""Load the UCI Automobile data and build a design matrix by hand.

The matrix is built here, not by a sklearn transformer, because the browser demo
has to repeat exactly the same arithmetic. Every number the demo uses is in
docs/model.json.
"""

import csv

DATA_PATH = "data/imports-85.data"

COLUMNS = [
    "symboling", "normalized-losses", "make", "fuel-type", "aspiration",
    "num-of-doors", "body-style", "drive-wheels", "engine-location",
    "wheel-base", "length", "width", "height", "curb-weight", "engine-type",
    "num-of-cylinders", "engine-size", "fuel-system", "bore", "stroke",
    "compression-ratio", "horsepower", "peak-rpm", "city-mpg", "highway-mpg",
    "price",
]

NUMERIC = [
    "wheel-base", "length", "width", "height", "curb-weight", "engine-size",
    "horsepower", "city-mpg", "highway-mpg",
]

CATEGORICAL = [
    "fuel-type", "aspiration", "num-of-doors", "body-style", "drive-wheels",
    "engine-type", "num-of-cylinders", "fuel-system",
]

TARGET = "price"


def parse_row(raw):
    """One CSV row as a dict. '?' and blanks become None."""
    if len(raw) != len(COLUMNS):
        raise ValueError(f"expected {len(COLUMNS)} columns, got {len(raw)}")
    row = {}
    for name, value in zip(COLUMNS, raw):
        value = value.strip()
        if value == "" or value == "?":
            row[name] = None
        elif name in NUMERIC or name in ("price", "symboling", "normalized-losses"):
            row[name] = float(value)
        else:
            row[name] = value
    return row


def load(path=DATA_PATH):
    """Rows with a price. A row without a price cannot teach or test anything."""
    with open(path, newline="") as handle:
        rows = [parse_row(raw) for raw in csv.reader(handle) if raw]
    return [row for row in rows if row[TARGET] is not None]


def fit_stats(rows):
    """Means, scales and categories, all learned from the training rows only."""
    stats = {"numeric": {}, "categorical": {}}
    for name in NUMERIC:
        values = [row[name] for row in rows if row[name] is not None]
        mean = sum(values) / len(values)
        var = sum((v - mean) ** 2 for v in values) / len(values)
        stats["numeric"][name] = {"mean": mean, "scale": var ** 0.5 or 1.0}
    for name in CATEGORICAL:
        seen = sorted({row[name] for row in rows if row[name] is not None})
        stats["categorical"][name] = seen
    return stats


def features(row, stats):
    """Standardised numbers then one-hot categories, in a fixed order."""
    out = []
    for name in NUMERIC:
        value = row[name]
        if value is None:
            value = stats["numeric"][name]["mean"]
        mean = stats["numeric"][name]["mean"]
        scale = stats["numeric"][name]["scale"]
        out.append((value - mean) / scale)
    for name in CATEGORICAL:
        value = row[name]
        for category in stats["categorical"][name]:
            out.append(1.0 if value == category else 0.0)
    return out


def design_matrix(rows, stats):
    return [features(row, stats) for row in rows]


def feature_names(stats):
    names = list(NUMERIC)
    for name in CATEGORICAL:
        names.extend(f"{name}={category}" for category in stats["categorical"][name])
    return names


def target(rows):
    return [row[TARGET] for row in rows]
