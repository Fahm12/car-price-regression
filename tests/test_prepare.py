import sys
import unittest

sys.path.insert(0, "src")
import prepare


class ParseRowTest(unittest.TestCase):
    def test_question_mark_becomes_none(self):
        raw = ["3", "?", "alfa-romero", "gas", "std", "two", "convertible", "rwd",
               "front", "88.60", "168.80", "64.10", "48.80", "2548", "dohc", "four",
               "130", "mpfi", "3.47", "2.68", "9.00", "111", "5000", "21", "27", "13495"]
        row = prepare.parse_row(raw)
        self.assertIsNone(row["normalized-losses"])
        self.assertEqual(row["price"], 13495.0)
        self.assertEqual(row["make"], "alfa-romero")

    def test_wrong_column_count_is_an_error(self):
        with self.assertRaises(ValueError):
            prepare.parse_row(["3", "gas"])


class LoadTest(unittest.TestCase):
    def test_rows_without_a_price_are_dropped(self):
        rows = prepare.load()
        self.assertEqual(len(rows), 201)
        self.assertTrue(all(row["price"] is not None for row in rows))


class FeaturesTest(unittest.TestCase):
    def setUp(self):
        self.rows = prepare.load()
        self.stats = prepare.fit_stats(self.rows)

    def test_missing_number_is_filled_with_the_training_mean(self):
        row = dict(self.rows[0])
        row["horsepower"] = None
        vector = prepare.features(row, self.stats)
        index = prepare.NUMERIC.index("horsepower")
        self.assertEqual(vector[index], 0.0)

    def test_unknown_category_leaves_its_block_at_zero(self):
        row = dict(self.rows[0])
        row["drive-wheels"] = "tracks"
        vector = prepare.features(row, self.stats)
        start = len(prepare.NUMERIC)
        for name in prepare.CATEGORICAL:
            block = self.stats["categorical"][name]
            if name == "drive-wheels":
                self.assertEqual(sum(vector[start:start + len(block)]), 0.0)
            start += len(block)

    def test_one_hot_block_has_exactly_one_active_column(self):
        row = dict(self.rows[0])
        vector = prepare.features(row, self.stats)
        start = len(prepare.NUMERIC)
        for name in prepare.CATEGORICAL:
            block = self.stats["categorical"][name]
            self.assertEqual(sum(vector[start:start + len(block)]), 1.0, name)
            start += len(block)

    def test_feature_names_line_up_with_the_vector(self):
        self.assertEqual(
            len(prepare.feature_names(self.stats)),
            len(prepare.features(self.rows[0], self.stats)),
        )


if __name__ == "__main__":
    unittest.main()
