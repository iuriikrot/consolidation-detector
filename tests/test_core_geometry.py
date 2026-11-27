"""Synthetic geometry controls: repetition, simple reversals and tolerances."""
import unittest

import numpy as np
import pandas as pd

from consolidation_detector.core.geometry import evaluate_range_gate, range_geometry


def bars(close):
    close = np.asarray(close, dtype=float)
    opening = np.r_[close[0], close[:-1]]
    return pd.DataFrame(dict(open=opening, high=np.maximum(opening, close) + .2,
                             low=np.minimum(opening, close) - .2, close=close))


class CoreGeometryTests(unittest.TestCase):
    def test_alternating_motion_passes_but_a_single_v_is_insufficient(self):
        alternating = range_geometry(bars(100 + np.where(np.arange(20) % 2, 1., -1.)))
        self.assertTrue(evaluate_range_gate(alternating, "repeated")["accepted"])
        self.assertEqual(alternating["edge_legs"], 19)
        one_v = range_geometry(bars(100 + np.r_[np.linspace(1, -1, 10), np.linspace(-1, 1, 10)]))
        rejected = evaluate_range_gate(one_v, "repeated")
        self.assertFalse(rejected["accepted"])
        self.assertIn("insufficient_edge_traversals", rejected["reasons"])

    def test_flat_or_directional_paths_are_not_repeated_motion(self):
        flat = evaluate_range_gate(range_geometry(bars(np.full(20, 100.))), "repeated")
        self.assertFalse(flat["accepted"])
        self.assertIn("no_repeated_price_motion", flat["reasons"])
        trend = range_geometry(bars(np.linspace(100, 102, 20)))
        self.assertAlmostEqual(trend["efficiency"], 1.)
        self.assertAlmostEqual(trend["r_squared"], 1.)
        self.assertIn("directional_efficiency", evaluate_range_gate(trend, "repeated")["reasons"])

    def test_inclusive_final_geometry_tolerances(self):
        features = dict(has_motion=True, efficiency=.5, edge_legs=3, center_shift=.5)
        self.assertTrue(evaluate_range_gate(features, "repeated")["accepted"])
        self.assertEqual(evaluate_range_gate({**features, "efficiency": np.nextafter(.5, 1.)},
                                           "repeated")["reasons"], ("directional_efficiency",))
        self.assertEqual(evaluate_range_gate({**features, "edge_legs": 2},
                                           "repeated")["reasons"], ("insufficient_edge_traversals",))
        self.assertEqual(evaluate_range_gate({**features, "center_shift": np.nextafter(.5, 1.)},
                                           "repeated")["reasons"], ("shifting_price_center",))

    def test_geometry_is_invariant_to_positive_price_scaling_and_translation(self):
        seed = bars(100 + np.sin(np.arange(24) * np.pi / 3))
        original = range_geometry(seed)
        transformed = range_geometry(seed * 7. + 500.)
        self.assertEqual(original.keys(), transformed.keys())
        for key in original:
            self.assertAlmostEqual(original[key], transformed[key], places=11, msg=key)


if __name__ == "__main__":
    unittest.main()
