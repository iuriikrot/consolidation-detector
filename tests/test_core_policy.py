"""Synthetic controls for final v12 recognition clocks and causal geometry."""
import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd
from pandas.testing import assert_frame_equal

from consolidation_detector.core.input import DEFAULT_LOOKBACKS
from consolidation_detector.core.policy import (
    derive_product_policy, derive_product_policy_from_quality,
)
from consolidation_detector.core.evidence import derive_quality_state
from consolidation_detector._vendor.cdf.core import ConsolidationDetector, FeatureEngineer


def fixture(n=72, split=None):
    close = 100 + np.where(np.arange(n) % 2, 1., -1.)
    opening = np.r_[close[0], close[:-1]]
    bars = pd.DataFrame({"time": pd.date_range("2000-01-03", periods=n, freq="h", tz="UTC"),
                         "open": opening, "high": np.maximum(opening, close) + .2,
                         "low": np.minimum(opening, close) - .2, "close": close, "contract": "T1"})
    if split is not None:
        bars.loc[split:, "contract"] = "T2"
    available = pd.date_range("2000-01-03 01:00", periods=n, freq="h", tz="UTC")
    scores = np.full((n, len(DEFAULT_LOOKBACKS)), np.nan)
    for idx in range(n):
        local = idx - (split if split is not None and idx >= split else 0)
        for col, length in enumerate(DEFAULT_LOOKBACKS):
            if local >= max(40, length):
                scores[idx, col] = .55
    return bars, scores, available


class ProductPolicyTests(unittest.TestCase):
    def test_raw_threshold_is_strict_and_two_closes_are_required(self):
        bars, scores, available = fixture(55)
        scores[np.isfinite(scores)] = .45
        exact = derive_product_policy(bars, scores, available, available[-1])
        self.assertTrue(exact["events"].empty)
        self.assertTrue(all(state["state"] == "inactive" for state in exact["states"]))
        scores[np.isfinite(scores)] = np.nextafter(.45, 1.)
        above = derive_product_policy(bars, scores, available, available[-1])
        self.assertEqual(above["states"][40]["state"], "inactive")
        self.assertEqual(above["states"][41]["state"], "forming")
        self.assertEqual(above["states"][41]["candidate_known_at"], available[41])
        self.assertEqual(above["states"][42]["state"], "consolidating")
        self.assertEqual(above["states"][42]["first_confirmation_at"], available[42])

    def test_raw_parity_no_scoring_and_immutable_inputs(self):
        bars, scores, available = fixture(130, split=77)
        bars.loc[60, ["open", "close", "high", "low"]] = [105., 105., 105.2, 104.8]
        original_bars, original_scores = bars.copy(deep=True), scores.copy()
        upstream = derive_quality_state(bars, scores, available, available[-1], stream_id="parity")
        with patch.object(ConsolidationDetector, "score_live_window", side_effect=AssertionError("scorer")), \
             patch.object(ConsolidationDetector, "detect", side_effect=AssertionError("detector")), \
             patch.object(FeatureEngineer, "calculate_all_features", side_effect=AssertionError("features")):
            result = derive_product_policy(bars, scores, available, available[-1], stream_id="parity")
        columns = [name for name in result["events"].columns if name != "episode_id"]
        assert_frame_equal(result["events"][columns], upstream["events"][columns])
        self.assertTrue(result["events"].episode_id.str.startswith("cdf-p11-").all())
        self.assertEqual(len(result["states"]), len(bars))
        assert_frame_equal(bars, original_bars)
        np.testing.assert_equal(scores, original_scores)
        stopped = result["states"][60]
        self.assertEqual(stopped["state"], "ended")
        self.assertFalse(stopped["anchor_alive"])
        self.assertEqual(len(result["events"].loc[result["events"].observed_idx.eq(60)]), 1)
        self.assertFalse(result["evidence"].loc[result["evidence"].idx.eq(61), "qualified"].any())
        self.assertEqual(result["states"][77]["state"], "ended")
        self.assertIsNone(result["states"][78]["first_confirmation_at"])

    def test_prefix_and_poisoned_future_invariance(self):
        bars, scores, available = fixture(66)
        full = derive_product_policy(bars, scores, available, available[-1])
        for cutoff in (7, 41, 42, 53):
            prefix = derive_product_policy(bars.iloc[:cutoff + 1], scores[:cutoff + 1],
                                           available[:cutoff + 1], available[cutoff])
            poisoned_bars, poisoned_scores = bars.copy(), scores.copy()
            poisoned_bars.loc[cutoff + 1:, ["open", "high", "low", "close"]] = np.nan
            poisoned_scores[cutoff + 1:] = np.inf
            poisoned = derive_product_policy(poisoned_bars, poisoned_scores, available, available[cutoff])
            self.assertEqual(prefix["states"], full["states"][:cutoff + 1])
            self.assertEqual(prefix["states"], poisoned["states"])
            assert_frame_equal(prefix["evidence"], full["evidence"].loc[full["evidence"].idx.le(cutoff)].reset_index(drop=True))
            assert_frame_equal(prefix["evidence"], poisoned["evidence"])

    def test_nested_scope_allows_new_short_range_after_longer_past_trend(self):
        bars, scores, available = fixture()
        upstream = derive_quality_state(bars, scores, available, available[-1])
        # The direction row is an exact synthetic policy input. It is
        # deliberately outside the shortest repeated8 witness; a global
        # any-length veto would incorrectly suppress that new local range.
        upstream["evidence"].loc[upstream["evidence"].lookback.eq(20), "current_directional"] = True
        result = derive_product_policy_from_quality(upstream)
        state = result["states"][42]
        self.assertEqual(state["state"], "consolidating")
        self.assertEqual(state["current_lookback"], 8)
        rows = result["evidence"].loc[result["evidence"].idx.eq(42)].set_index("lookback")
        self.assertFalse(rows.loc[8].nested_direction_veto)
        self.assertTrue(rows.loc[20].nested_direction_veto)
        self.assertEqual(rows.loc[20].nested_directional_lookbacks, (20,))

    def test_final_confirmation_cannot_inherit_evidence_stage_clock(self):
        bars, scores, available = fixture()
        scores[:, [0, 1, 4]] = np.nan  # Only original20/32 can support admission.
        upstream = derive_quality_state(bars, scores, available, available[-1])
        self.assertEqual(upstream["states"][42]["first_confirmation_at"], available[42])
        mask = upstream["evidence"].idx.between(41, 45) & upstream["evidence"].lookback.eq(14)
        upstream["evidence"].loc[mask, "current_directional"] = True
        result = derive_product_policy_from_quality(upstream)
        self.assertTrue(all(s["first_confirmation_at"] is None for s in result["states"][:47]))
        first = result["states"][47]
        self.assertEqual(first["state"], "consolidating")
        self.assertEqual(first["first_confirmation_at"], available[47])
        self.assertEqual(first["phase_known_at"], available[47])
        self.assertEqual(first["current_lookback"], 20)
        self.assertEqual(result["states"][46]["state"], "forming")

    def test_gap_cannot_join_proof_and_reentry_owns_new_phase_clock(self):
        bars, scores, available = fixture()
        upstream = derive_quality_state(bars, scores, available, available[-1])
        mask = upstream["evidence"].idx.between(50, 51) & upstream["evidence"].lookback.eq(8)
        upstream["evidence"].loc[mask, "current_directional"] = True
        result = derive_product_policy_from_quality(upstream)
        self.assertEqual(result["states"][49]["state"], "consolidating")
        self.assertEqual(result["states"][50]["state"], "uncertain")
        self.assertEqual(result["states"][51]["state"], "uncertain")
        self.assertNotEqual(result["states"][52]["state"], "consolidating")
        self.assertFalse(result["evidence"].loc[result["evidence"].idx.eq(52), "qualified"].any())
        self.assertEqual(result["states"][53]["state"], "consolidating")
        self.assertEqual(result["states"][53]["phase_known_at"], available[53])
        self.assertNotEqual(result["states"][49]["phase_id"], result["states"][53]["phase_id"])
        self.assertEqual(result["states"][53]["first_confirmation_at"], available[42])

    def test_true_same_start_growing_control_is_preserved(self):
        bars, scores, available = fixture(68)
        close = np.full(68, 102.8)
        close[55:67] = 100 + np.array([17.5, 6.75, 4.5, -18.75, -6., 14.5,
                                     8.25, -.25, 16.25, .5, -3., -7.5]) / 10
        close[67] = close[66]
        opening = np.r_[close[0], close[:-1]]
        bars.loc[:, "close"], bars.loc[:, "open"] = close, opening
        bars.loc[:, "high"], bars.loc[:, "low"] = np.maximum(close, opening) + .2, np.minimum(close, opening) - .2
        bars.loc[20, ["high", "low"]] = [110., 90.]
        scores[:, :3], scores[63:, :2] = np.nan, .55
        result = derive_product_policy(bars, scores, available, available[-1])
        first = result["states"][65]
        self.assertEqual(first["state"], "consolidating")
        self.assertEqual(first["first_confirmation_at"], available[65])
        self.assertEqual(first["witness_start_idx"], 55)
        self.assertEqual(first["witness_predecessor"], "growing")
        self.assertEqual(first["current_lookback"], 11)
        self.assertEqual(result["states"][66]["current_lookback"], 12)


if __name__ == "__main__":
    unittest.main()
