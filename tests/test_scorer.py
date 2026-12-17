import json
import subprocess
import sys
import unittest

sys.path.insert(0, "src")
import prepare
import scorer
import train


class ScorerMatchesSklearnTest(unittest.TestCase):
    """The exported coefficients must reproduce the fitted model exactly."""

    @classmethod
    def setUpClass(cls):
        from sklearn.linear_model import LinearRegression

        rows = prepare.load()
        cls.train_rows, cls.test_rows = train.split(rows)
        cls.stats = prepare.fit_stats(cls.train_rows)
        cls.linear = LinearRegression().fit(
            prepare.design_matrix(cls.train_rows, cls.stats), prepare.target(cls.train_rows)
        )
        cls.model = train.export(
            cls.linear, cls.stats, {"linear_mae": 0}, train.defaults_from(cls.train_rows)
        )

    def test_python_scorer_equals_sklearn(self):
        x_test = prepare.design_matrix(self.test_rows, self.stats)
        expected = list(self.linear.predict(x_test))
        for row, want in zip(self.test_rows, expected):
            self.assertAlmostEqual(scorer.predict(self.model, row), want, places=6)

    def test_missing_number_falls_back_to_the_mean(self):
        row = dict(self.test_rows[0])
        row["horsepower"] = None
        self.assertGreater(scorer.predict(self.model, row), 0)

    def test_unknown_category_is_ignored(self):
        row = dict(self.test_rows[0])
        row["body-style"] = "spaceship"
        self.assertIsInstance(scorer.predict(self.model, row), float)


class BrowserScorerTest(unittest.TestCase):
    """docs/model.js must agree with the Python scorer on the same cars."""

    def test_javascript_matches_python(self):
        model = scorer.load()
        rows = prepare.load()[:25]
        script = (
            "const {predict}=require('./docs/model.js');"
            "const model=JSON.parse(require('fs').readFileSync('docs/model.json','utf8'));"
            "const cars=JSON.parse(require('fs').readFileSync(process.argv[1],'utf8'));"
            "console.log(JSON.stringify(cars.map(c=>predict(model,c))));"
        )
        path = "/tmp/car-price-cars.json"
        with open(path, "w") as handle:
            json.dump(rows, handle)
        output = subprocess.run(
            ["node", "-e", script, path], capture_output=True, text=True, check=True
        ).stdout
        for row, want in zip(rows, json.loads(output)):
            self.assertAlmostEqual(scorer.predict(model, row), want, places=6)


class MetricsTest(unittest.TestCase):
    def test_exported_metrics_tell_a_consistent_story(self):
        metrics = scorer.load()["metrics"]
        self.assertEqual(metrics["n_train"] + metrics["n_test"], 201)
        self.assertLess(metrics["linear_mae"], metrics["baseline_mae"])
        self.assertLess(metrics["forest_mae"], metrics["linear_mae"])


if __name__ == "__main__":
    unittest.main()
