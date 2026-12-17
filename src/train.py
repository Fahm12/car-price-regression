"""Train and compare: median baseline, linear regression, random forest.

Prints the numbers that go in the README and writes docs/model.json, the model
the browser demo scores with.
"""

import json
import random
import sys

from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import KFold

sys.path.insert(0, "src")
import prepare

MODEL_PATH = "docs/model.json"


def split(rows, test_fraction=0.2, seed=7):
    shuffled = list(rows)
    random.Random(seed).shuffle(shuffled)
    cut = int(len(shuffled) * (1 - test_fraction))
    return shuffled[:cut], shuffled[cut:]


def mae(truth, guess):
    return sum(abs(t - g) for t, g in zip(truth, guess)) / len(truth)


def rmse(truth, guess):
    total = sum((t - g) ** 2 for t, g in zip(truth, guess))
    return (total / len(truth)) ** 0.5


def r2(truth, guess):
    mean = sum(truth) / len(truth)
    ss_tot = sum((t - mean) ** 2 for t in truth)
    ss_res = sum((t - g) ** 2 for t, g in zip(truth, guess))
    return 1 - ss_res / ss_tot


def cross_validate(rows, build_model, folds=5, seed=7):
    """Cross-validated MAE, rebuilding the encoders inside every fold."""
    kfold = KFold(n_splits=folds, shuffle=True, random_state=seed)
    scores = []
    for train_idx, test_idx in kfold.split(rows):
        train_rows = [rows[i] for i in train_idx]
        test_rows = [rows[i] for i in test_idx]
        stats = prepare.fit_stats(train_rows)
        model = build_model()
        model.fit(prepare.design_matrix(train_rows, stats), prepare.target(train_rows))
        guesses = model.predict(prepare.design_matrix(test_rows, stats))
        scores.append(mae(prepare.target(test_rows), list(guesses)))
    return sum(scores) / len(scores)


def defaults_from(rows):
    """What the demo starts at: a real car, the one nearest the median price.

    Medians of each column separately are not a car that exists, and the model
    answers an impossible point with a number that looks wrong.
    """
    prices = sorted(row[prepare.TARGET] for row in rows)
    median = prices[len(prices) // 2]
    closest = min(rows, key=lambda row: abs(row[prepare.TARGET] - median))
    numeric = {}
    for name in prepare.NUMERIC:
        value = closest[name]
        if value is None:
            values = sorted(row[name] for row in rows if row[name] is not None)
            value = values[len(values) // 2]
        numeric[name] = value
    categorical = {}
    for name in prepare.CATEGORICAL:
        value = closest[name]
        if value is None:
            counts = {}
            for row in rows:
                if row[name] is not None:
                    counts[row[name]] = counts.get(row[name], 0) + 1
            value = max(counts, key=lambda key: (counts[key], key))
        categorical[name] = value
    return {"numeric": numeric, "categorical": categorical}


def export(linear, stats, metrics, defaults):
    """The JSON the browser demo scores with: numbers, categories, coefficients."""
    numeric_block = [
        {
            "name": name,
            "mean": stats["numeric"][name]["mean"],
            "scale": stats["numeric"][name]["scale"],
            "coef": float(linear.coef_[i]),
        }
        for i, name in enumerate(prepare.NUMERIC)
    ]
    categorical_block = []
    offset = len(prepare.NUMERIC)
    for name in prepare.CATEGORICAL:
        categories = stats["categorical"][name]
        categorical_block.append({
            "name": name,
            "coefs": {
                category: float(linear.coef_[offset + j])
                for j, category in enumerate(categories)
            },
        })
        offset += len(categories)
    return {
        "target": "price in USD, 1985 US market",
        "defaults": defaults,
        "numeric": numeric_block,
        "categorical": categorical_block,
        "intercept": float(linear.intercept_),
        "metrics": metrics,
        "features": prepare.feature_names(stats),
    }


def main():
    rows = prepare.load()
    train_rows, test_rows = split(rows)
    stats = prepare.fit_stats(train_rows)
    x_train = prepare.design_matrix(train_rows, stats)
    y_train = prepare.target(train_rows)
    x_test = prepare.design_matrix(test_rows, stats)
    y_test = prepare.target(test_rows)

    median = sorted(y_train)[len(y_train) // 2]
    baseline = [median] * len(y_test)

    linear = LinearRegression().fit(x_train, y_train)
    linear_guess = list(linear.predict(x_test))

    forest = RandomForestRegressor(n_estimators=300, random_state=7)
    forest.fit(x_train, y_train)
    forest_guess = list(forest.predict(x_test))

    print(f"rows {len(rows)}  train {len(train_rows)}  test {len(test_rows)}  features {len(x_train[0])}")
    print(f"median price of the training rows: ${median:,.0f}")
    for label, guess in (
        ("median baseline", baseline),
        ("linear regression", linear_guess),
        ("random forest", forest_guess),
    ):
        print(
            f"{label:18s} MAE ${mae(y_test, guess):>8,.0f}  "
            f"RMSE ${rmse(y_test, guess):>8,.0f}  R2 {r2(y_test, guess):.3f}"
        )

    cv_linear = cross_validate(rows, LinearRegression)
    cv_forest = cross_validate(rows, lambda: RandomForestRegressor(n_estimators=300, random_state=7))
    print(f"5-fold CV MAE: linear ${cv_linear:,.0f}   random forest ${cv_forest:,.0f}")

    metrics = {
        "n_train": len(train_rows),
        "n_test": len(test_rows),
        "median_price": median,
        "baseline_mae": mae(y_test, baseline),
        "linear_mae": mae(y_test, linear_guess),
        "linear_rmse": rmse(y_test, linear_guess),
        "linear_r2": r2(y_test, linear_guess),
        "forest_mae": mae(y_test, forest_guess),
        "forest_rmse": rmse(y_test, forest_guess),
        "forest_r2": r2(y_test, forest_guess),
        "cv_linear_mae": cv_linear,
        "cv_forest_mae": cv_forest,
    }
    model = export(linear, stats, metrics, defaults_from(train_rows))
    with open(MODEL_PATH, "w") as handle:
        json.dump(model, handle, indent=1)
    print("wrote", MODEL_PATH)
    return model


if __name__ == "__main__":
    main()
