import unittest
import numpy as np
from src.generate_data import make_dataset
from src.analysis import expected_cost, evaluate, choose_threshold, policy_baselines, FEATURES
class CreditTests(unittest.TestCase):
    def test_reproducible(self):
        self.assertTrue(make_dataset(100,5).equals(make_dataset(100,5)))
    def test_dataset_schema(self):
        df=make_dataset(100,4)
        self.assertEqual(len(df),100)
        self.assertFalse(df[FEATURES+['default_12m']].isna().any().any())
    def test_cost(self):
        self.assertEqual(expected_cost([1,0],[.1,.9],.5),45000)
    def test_metrics(self):
        z=evaluate([0,1,0,1],[.1,.8,.2,.9],.5)
        self.assertEqual(z['tp'],2)
        self.assertEqual(z['fp'],0)
        self.assertEqual(z['roc_auc'],1.0)
    def test_exact_threshold_beats_coarse_grid(self):
        y, p = [0, 1], [.124, .126]
        threshold, cost = choose_threshold(y, p)
        self.assertAlmostEqual(threshold, .126)
        self.assertEqual(cost, 0)
        self.assertEqual(expected_cost(y, p, threshold), cost)

    def test_tied_scores_stay_together(self):
        threshold, cost = choose_threshold([1, 0], [.2, .2])
        self.assertEqual(threshold, .2)
        self.assertEqual(cost, 5000)

    def test_cost_tie_favors_approval(self):
        y, p = [1] + [0] * 8, [.2] * 9
        threshold, cost = choose_threshold(y, p)
        self.assertGreater(threshold, .2)
        self.assertEqual(cost, 40000)
        self.assertEqual(expected_cost(y, p, threshold), cost)

    def test_fixed_policies(self):
        policies = policy_baselines([1, 0, 0])
        self.assertEqual(policies['approve_all']['assumed_cost_rub'], 40000)
        self.assertEqual(policies['reject_all']['assumed_cost_rub'], 10000)
if __name__=='__main__':unittest.main()
