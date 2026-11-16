"""Small synthetic checks for the target's most consequential edge cases."""
import unittest
import numpy as np
from model import window_labels, contains_activity, choose_window

class WindowTests(unittest.TestCase):
    def test_missing_hour_is_not_a_negative(self):
        activity=np.zeros((1,24),dtype=bool);observed=np.ones((1,24),dtype=bool)
        observed[0,16]=False
        positive,known=window_labels(activity,observed)
        self.assertFalse(positive[0,14]);self.assertFalse(known[0,14])
        self.assertTrue(known[0,17])

    def test_recorded_positive_resolves_partial_window(self):
        activity=np.zeros((1,24),dtype=bool);observed=np.zeros((1,24),dtype=bool)
        activity[0,15]=True;observed[0,15]=True
        positive,known=window_labels(activity,observed)
        self.assertTrue(positive[0,14]);self.assertTrue(known[0,14])
        self.assertFalse(known[0,16])

    def test_exclusive_end_and_midnight(self):
        self.assertTrue(contains_activity(14,[17]))
        self.assertFalse(contains_activity(14,[18]))
        self.assertTrue(contains_activity(20,[23]))
        self.assertFalse(contains_activity(20,[0]))

    def test_earliest_tie(self):
        self.assertEqual(choose_window(np.ones(24)),0)
        scores=np.zeros(24);scores[23]=1
        self.assertEqual(choose_window(scores),20)

if __name__=='__main__':unittest.main()
