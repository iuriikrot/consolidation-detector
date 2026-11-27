"""Regression against frozen original CDF calls on explicitly synthetic prices.

The JSON reference was captured from the final page's original scorer before
extraction. It is not calculated by the implementation being tested. Arithmetic
uses a 1e-12 absolute allowance across numerical-library builds; causal slots,
statuses, indices, publication clocks and call counts must match exactly.
"""
from __future__ import annotations

import json
from pathlib import Path
import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd
from pandas.testing import assert_frame_equal

from consolidation_detector.core import adapter, scoring
from consolidation_detector.core.components import COMPONENT_COLUMNS
from consolidation_detector._vendor.cdf.core import (
    ConsolidationDetector, FeatureEngineer, OptimizationParams,
)


def synthetic_bars(count=110, contract="A"):
    t = np.arange(count)
    close = 100 + np.sin(t * np.pi / 3) * .7 + np.sin(t * np.pi / 11) * .2
    if count >= 90:
        close[65:90] += np.linspace(0, 1.5, 25)
    opening = np.r_[close[0], close[:-1]]
    clock = pd.date_range("2025-01-01", periods=count, freq="15min", tz="UTC")
    return pd.DataFrame({"time": clock, "available_at": clock + pd.Timedelta(minutes=15),
                         "open": opening, "high": np.maximum(opening, close) + .15,
                         "low": np.minimum(opening, close) - .15,
                         "close": close, "contract": contract})


def original_fixed_parameters(length):
    """Independent declaration of the frozen adapter's upstream parameters."""
    return OptimizationParams(
        lookback_period=length, lookforward_period=5, min_bars=5,
        range_threshold=2., position_sensitivity=1., consolidation_threshold=.60,
        min_expansion=1.5, weight_contraction=.125, weight_range=.125,
        weight_position=.125, weight_hurst=.125, max_hold=20,
        logistic_steepness=3., logistic_threshold=.8,
        weight_periodic=.125, weight_attention=.125,
        weight_scale=.125, weight_sutte=.125,
    )


class CoreScoringTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.bars = synthetic_bars()
        cls.progress = []
        cls.actual, cls.measurement = scoring.score_bars(
            cls.bars, cls.bars.available_at, as_of=cls.bars.available_at.iloc[-1],
            progress=lambda done, total: cls.progress.append((done, total)))
        cls.reference = json.loads(Path(__file__).with_name(
            "fixtures_core_original_scores.json").read_text())

    def test_original_reference_all_rows_components_slots_and_context(self):
        reference = self.reference
        self.assertEqual(len(self.actual), 340)
        self.assertEqual(self.measurement["actual_call_count"], reference["original_scoring_calls"])
        self.assertEqual(self.measurement["slot_sha256"], reference["slot_sha256"])
        expected = pd.DataFrame(reference["rows"], columns=reference["columns"])
        for column in expected:
            actual_values = self.actual[column]
            if column in ("original_score", *COMPONENT_COLUMNS):
                np.testing.assert_allclose(actual_values, expected[column], rtol=0, atol=1e-12)
            else:
                self.assertEqual(actual_values.tolist(), expected[column].tolist(), column)
        self.assertTrue(self.actual.parity_error.le(1e-12).all())
        self.assertTrue(self.actual.original_score.lt(.60).any())
        self.assertEqual(self.measurement["duplicate_call_count"], 0)

    def test_pinned_scorer_without_adapter_caches_agrees_on_each_scale(self):
        raw = self.bars.loc[:, list(adapter.OHLC)].copy()
        raw.index = pd.DatetimeIndex(self.bars.available_at)
        features = FeatureEngineer(raw).calculate_all_features()
        for length in (8, 12, 20, 32, 50):
            detector = ConsolidationDetector(original_fixed_parameters(length))
            result = detector.score_live_window(features, idx=109)
            row = self.actual.loc[(self.actual.decision_idx == 109)
                                  & (self.actual.lookback == length)].iloc[0]
            self.assertAlmostEqual(result.consolidation_score, row.original_score, places=12)
            self.assertEqual((result.start_idx, result.end_idx), (109 - length, 108))

    def test_warmup_and_original_seed_clocks(self):
        for length, first in ((8, 40), (12, 40), (20, 40), (32, 40), (50, 50)):
            selected = self.actual.loc[self.actual.lookback.eq(length)]
            self.assertEqual(selected.decision_idx.min(), first)
            self.assertTrue((selected.start_idx == selected.decision_idx - length).all())
            self.assertTrue((selected.end_idx == selected.decision_idx - 1).all())
            self.assertEqual(selected.available_at.tolist(),
                             self.bars.available_at.iloc[selected.decision_idx].tolist())

    def test_poisoned_future_is_ignored_and_exact_close_is_inclusive(self):
        changed = self.bars.copy(deep=True)
        changed[list(adapter.OHLC)] = changed[list(adapter.OHLC)].astype(object)
        changed["time"] = changed["time"].astype(object)
        changed.loc[45:, list(adapter.OHLC)] = "FUTURE_POISON"
        changed.loc[45:, "time"] = "FUTURE_BAD_CLOCK"
        changed.loc[45:, "contract"] = None
        matrix, evidence = scoring.score_bars(changed, changed.available_at,
                                             as_of=self.bars.available_at.iloc[44])
        assert_frame_equal(matrix, self.actual.loc[
            self.actual.decision_idx.le(44)].reset_index(drop=True), check_exact=True)
        self.assertEqual(evidence["closed_input_rows"], 45)
        before, _ = scoring.score_bars(changed, changed.available_at,
            as_of=self.bars.available_at.iloc[44] - pd.Timedelta(1, unit="ns"))
        self.assertEqual(before.decision_idx.max(), 43)

    def test_publication_candle_is_excluded_from_its_score(self):
        changed = self.bars.copy(deep=True)
        changed.loc[len(changed) - 1, list(adapter.OHLC)] *= 5
        matrix, _ = scoring.score_bars(changed, changed.available_at,
            as_of=changed.available_at.iloc[-1], start_index=len(changed) - 1)
        assert_frame_equal(matrix, self.actual.loc[
            self.actual.decision_idx.eq(109)].reset_index(drop=True), check_exact=True)

    def test_suffix_reuses_history_without_mutating_input(self):
        before = self.bars.copy(deep=True)
        matrix, evidence = scoring.score_bars(self.bars, self.bars.available_at,
            as_of=self.bars.available_at.iloc[-1], start_index=106)
        assert_frame_equal(matrix, self.actual.loc[
            self.actual.decision_idx.ge(106)].reset_index(drop=True), check_exact=True)
        assert_frame_equal(before, self.bars, check_exact=True)
        self.assertEqual(evidence["actual_call_count"], 20)

    def test_contract_reset_never_scores_across_boundary(self):
        bars = synthetic_bars(88)
        bars.loc[44:, "contract"] = "B"
        matrix, measurement = scoring.score_bars(bars, bars.available_at,
            as_of=bars.available_at.iloc[-1])
        self.assertEqual(len(measurement["segments"]), 2)
        self.assertEqual(set(matrix.segment_idx), {0, 1})
        self.assertTrue(matrix.loc[matrix.segment_idx.eq(1), "start_idx"].ge(44).all())
        self.assertEqual(matrix.loc[matrix.segment_idx.eq(1), "decision_idx"].min(), 84)
        self.assertEqual(measurement["actual_call_count"], 32)

    def test_progress_empty_and_invalid_input_are_checked_before_scoring(self):
        self.assertEqual(self.progress[0], (0, 340))
        self.assertEqual(self.progress[-1], (340, 340))
        self.assertEqual([done for done, _ in self.progress],
                         sorted(set(done for done, _ in self.progress)))
        short = synthetic_bars(20)
        with patch.object(scoring, "FeatureEngineer", side_effect=AssertionError("unexpected scoring")):
            matrix, evidence = scoring.score_bars(short, short.available_at,
                as_of=short.available_at.iloc[-1])
        self.assertTrue(matrix.empty)
        self.assertEqual(evidence["actual_call_count"], 0)
        for bad in (True, -1, 1.5):
            with self.assertRaises(ValueError):
                scoring.score_bars(self.bars, self.bars.available_at, start_index=bad)
        invalid = self.bars.copy(deep=True)
        invalid.loc[0, "high"] = -1
        with patch.object(scoring, "FeatureEngineer") as engineer, self.assertRaises(ValueError):
            scoring.score_bars(invalid, invalid.available_at,
                               as_of=invalid.available_at.iloc[-1])
        engineer.assert_not_called()


if __name__ == "__main__":
    unittest.main()
