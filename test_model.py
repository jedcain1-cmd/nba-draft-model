import unittest

import numpy as np
import pandas as pd

from evaluate import ROOT, counts, evaluate
from train import split


class DraftTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.p = pd.read_csv(ROOT / "results/predictions.csv", float_precision="round_trip")

    def test_unique_picks(self):
        self.assertFalse(self.p.duplicated(["Year", "Pick"]).any())
        self.assertEqual(self.p.groupby("Year").size().to_dict(), dict.fromkeys(range(2017, 2022), 60))

    def test_outcome_window(self):
        years = pd.Series([2012, 2013, 2017, 2018])
        train, test = split(years, 2017)
        self.assertEqual(years[train].tolist(), [2012])
        self.assertEqual(years[test].tolist(), [2017])

    def test_ties(self):
        self.assertEqual(counts(np.array([1, 1, 2]), np.array([0, 1, 1])), (1.5, 2))

    def test_blend(self):
        rank = self.p.groupby("Year").NBA.rank(pct=True)
        np.testing.assert_allclose(self.p.final, (self.p.expected + self.p.upside) / 2)
        np.testing.assert_allclose(self.p.hybrid, .75 * rank + .25 * self.p.final)

    def test_original_results(self):
        pd.testing.assert_frame_equal(evaluate(self.p), pd.read_csv(ROOT / "results/metrics.csv"))

    def test_rounded_outcomes(self):
        rounded = self.p.round({"ws": 1, "vorp": 1})
        totals = evaluate(rounded).pivot(index="year", columns="model", values="top10_ws")
        self.assertTrue((totals.hybrid > totals.NBA).all())
        self.assertEqual((totals.final > totals.NBA).sum(), 3)
        self.assertAlmostEqual((totals.hybrid - totals.NBA).sum(), 133.1)


if __name__ == "__main__":
    unittest.main()
