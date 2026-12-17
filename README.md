# What does a car cost? A small regression with honest baselines

Change the specs, get a price estimate. The model runs in your browser, no signup, no server.

**Try it here: [fahm12.github.io/car-price-regression](https://fahm12.github.io/car-price-regression/)**

![The demo estimating a price](docs/screenshot.png)

## The numbers

201 cars from the UCI Automobile data set. 160 to train on, 41 held back and never seen during training (seed 7, so you get the same split with `python3 src/train.py`).

| | MAE | RMSE | R2 |
| --- | --- | --- | --- |
| Always answer the median price ($10,698) | $4,854 | $7,249 | -0.028 |
| Linear regression | **$1,859** | **$2,811** | **0.845** |
| Random forest (300 trees) | **$1,494** | **$2,175** | **0.907** |

5-fold cross-validated MAE, rebuilding the encoders inside every fold: linear $2,076, random forest $1,560. The cross-validated numbers are the honest ones, because the 41 test cars are a small sample and they happen to suit the linear model.

## What this taught me

The median baseline is the part worth keeping. Predicting the middle price gets you a mean absolute error of $4,854 on a car market where the median is $10,698. Any model that cannot beat that has learned nothing, and on a 201-row dataset it is easy to fool yourself into thinking a model works.

The random forest beats the linear model by about 20%, which is what you expect: price depends on combinations (a heavy car with a small engine is a different thing from a heavy car with a big one), and a straight line cannot say that. I ship the linear model in the demo anyway, because the page repeats the arithmetic itself and a forest of 300 trees does not fit in a static page. That is a product decision, not a claim that linear regression is the better model.

## The data

[UCI Automobile Data Set](https://archive.ics.uci.edu/ml/machine-learning-databases/autos/imports-85.data): 205 cars sold in the US in 1985, 26 columns, `?` for missing values.

- 4 rows have no price, so they cannot train or test anything: dropped, 201 left.
- `normalized-losses` is missing in 41 rows and is an insurance rating rather than a car spec: dropped.
- `make` and the model name have too many values for 201 rows, so a model could memorise the name instead of learning the specs: dropped.
- Kept: 9 numbers (wheel base, length, width, height, curb weight, engine size, horsepower, city and highway mpg) and 8 categories (fuel type, aspiration, doors, body style, drive wheels, engine type, cylinders, fuel system).

Missing numbers are filled with the training mean, and the fill is learned from the training rows only. Same for the scaling and the category list. Every fold of the cross-validation rebuilds them, because filling missing values with a mean computed over the test rows leaks the answer into the training.

## What it does not do

- Prices are 1985 US dollars. There is no inflation adjustment, so read the estimate as a shape, not a quote.
- It is not the Egyptian market. I build tools for Arabic business data; this one is a regression exercise on a clean public dataset, and I am not pretending otherwise.
- 201 rows. The error bars are wide and the page shows them.
- No car made after 1985 will look like the training data.

## How it works, end to end

1. `src/prepare.py` reads the raw file, turns `?` into `None`, drops rows without a price, and builds the design matrix by hand: standardised numbers, then one-hot categories.
2. `src/train.py` fits the median baseline, a linear regression and a random forest, runs the 5-fold cross-validation, prints the table above, and writes `docs/model.json`.
3. `docs/model.js` is the same arithmetic in JavaScript, so the demo needs nothing but static files. `src/scorer.py` is the same arithmetic in Python.
4. `tests/test_scorer.py` checks that the exported coefficients reproduce scikit-learn to within 1e-6, and that the JavaScript in `docs/model.js` agrees with the Python scorer on the same cars.

12 tests: `python3 -m unittest discover -s tests`

## Run it yourself

```bash
pip install scikit-learn
python3 src/train.py     # prints the table, rewrites docs/model.json
python3 -m unittest discover -s tests
```

Open `docs/index.html` with any static server to use the page locally.
