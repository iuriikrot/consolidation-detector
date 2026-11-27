"""Continuous analytical history with fresh contract lifecycle clocks.

Prices are deterministic synthetic OHLC on one consistent scale. No test fits
thresholds or downloads data; actual scoring is compared with the unchanged
scorer treating the same prices as one constant stream.
"""
import hashlib
import json
import unittest

import numpy as np
import pandas as pd
from pandas.testing import assert_frame_equal

from consolidation_detector.core._raw import prepare_research_case
from consolidation_detector.core.continuous import score_continuous_bars
from consolidation_detector.core.input import DEFAULT_LOOKBACKS
from consolidation_detector.core.policy import derive_product_policy
from consolidation_detector.core.scoring import score_bars
from tests.test_core_scoring import synthetic_bars


def lifecycle_fixture(n=110, roll=70):
    close = 100 + np.where(np.arange(n) % 2, 1., -1.)
    opening = np.r_[close[0], close[:-1]]
    clocks = pd.date_range("2025-01-01", periods=n, freq="15min", tz="UTC")
    bars = pd.DataFrame(dict(time=clocks, open=opening,
                            high=np.maximum(opening, close) + .2,
                            low=np.minimum(opening, close) - .2,
                            close=close, contract="A"))
    bars.loc[roll:, "contract"] = "B"
    scores = np.full((n, len(DEFAULT_LOOKBACKS)), np.nan)
    for column, length in enumerate(DEFAULT_LOOKBACKS):
        scores[max(40, length):, column] = .55
    return bars, scores, clocks + pd.Timedelta(minutes=15)


class ContinuousScoringTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.bars = synthetic_bars(60)
        cls.bars.loc[43:, "contract"] = "B"
        cls.reference, cls.reference_measurement = score_bars(
            cls.bars.drop(columns="contract"), cls.bars.available_at,
            as_of=cls.bars.available_at.iloc[-1])
        cls.progress = []
        cls.actual, cls.measurement = score_continuous_bars(
            cls.bars, cls.bars.available_at, as_of=cls.bars.available_at.iloc[-1],
            progress=lambda done, total: cls.progress.append((done, total)))

    def test_original_scoring_is_identical_to_one_continuous_stream(self):
        assert_frame_equal(self.actual.drop(columns="contract"),
                           self.reference.drop(columns="contract"), check_exact=True)
        self.assertEqual(self.measurement["actual_call_count"], 90)
        self.assertEqual(self.measurement["feature_slot_sha256"], self.reference_measurement["slot_sha256"])
        self.assertEqual(self.measurement["history_mode"], "continuous")
        self.assertFalse(self.measurement["contract_roll_resets_features"])

    def test_roll_does_not_remove_eligible_scores_or_contract_provenance(self):
        at_roll = self.actual.loc[self.actual.decision_idx.eq(43)]
        self.assertEqual(set(at_roll.lookback), {8, 12, 20, 32})
        self.assertEqual(set(at_roll.contract), {"B"})
        self.assertEqual(set(self.actual.segment_idx), {0})
        digest = hashlib.sha256()
        for row in self.actual.itertuples():
            self.assertEqual(row.contract, self.bars.contract.iloc[row.decision_idx])
            slot = [0, row.contract, int(row.decision_idx), int(row.lookback), row.available_at.isoformat()]
            digest.update(json.dumps(slot, separators=(",", ":")).encode() + b"\n")
        self.assertEqual(self.measurement["slot_sha256"], digest.hexdigest())
        self.assertEqual(self.measurement["duplicate_call_count"], 0)
        self.assertEqual(self.progress[0], (0, 90))
        self.assertEqual(self.progress[-1], (90, 90))

    def test_scoring_prefix_ignores_future_contract_and_price_poison(self):
        poison = self.bars.copy(deep=True)
        poison[list(("open", "high", "low", "close"))] = poison[["open", "high", "low", "close"]].astype(object)
        poison.loc[45:, ["open", "high", "low", "close"]] = "FUTURE_POISON"
        poison.loc[45:, "contract"] = None
        matrix, _ = score_continuous_bars(poison, poison.available_at,
            as_of=self.bars.available_at.iloc[44])
        assert_frame_equal(matrix, self.actual.loc[
            self.actual.decision_idx.le(44)].reset_index(drop=True), check_exact=True)

    def test_suffix_keeps_previous_contract_history_without_mutating_inputs(self):
        before = self.bars.copy(deep=True)
        matrix, _ = score_continuous_bars(self.bars, self.bars.available_at,
            as_of=self.bars.available_at.iloc[-1], start_index=56)
        assert_frame_equal(matrix, self.actual.loc[
            self.actual.decision_idx.ge(56)].reset_index(drop=True), check_exact=True)
        assert_frame_equal(before, self.bars, check_exact=True)


class ContinuousLifecycleTests(unittest.TestCase):
    def test_history_warmup_and_geometry_cross_roll_but_lifecycle_segments_remain_real(self):
        bars, scores, closes = lifecycle_fixture()
        case = prepare_research_case(bars, scores, closes, closes[-1], preserve_history=True)
        self.assertTrue(case.preserve_history)
        self.assertTrue((case.segment_start == 0).all())
        self.assertEqual(case.segments[69], 0)
        self.assertEqual(case.segments[70], 1)
        self.assertTrue(case.eligible_call[70].all())
        self.assertTrue(case.finite_call[70].all())
        self.assertTrue((case.seed_high[70] > case.seed_low[70]).all())
        with self.assertRaisesRegex(ValueError, "before warmup"):
            prepare_research_case(bars, scores, closes, closes[-1])

    def test_roll_stops_old_anchor_and_requires_fresh_pairs_and_proofs(self):
        bars, scores, closes = lifecycle_fixture()
        result = derive_product_policy(bars, scores, closes, closes[-1], preserve_history=True)
        states = result["states"]
        self.assertEqual(states[69]["state"], "consolidating")
        old_episode, old_phase = states[69]["episode_id"], states[69]["phase_id"]
        self.assertEqual(states[70]["state"], "ended")
        self.assertEqual(states[70]["reason"], "contract_change")
        self.assertEqual(states[70]["episode_id"], old_episode)
        self.assertFalse(states[70]["anchor_alive"])
        self.assertEqual(states[70]["raw_supported_lookbacks"], ())
        self.assertEqual(states[71]["state"], "inactive")
        self.assertEqual(states[72]["state"], "forming")
        self.assertEqual(states[72]["candidate_known_at"], closes[72])
        self.assertIsNone(states[72]["first_confirmation_at"])
        self.assertEqual(states[73]["state"], "consolidating")
        self.assertEqual(states[73]["first_confirmation_at"], closes[73])
        self.assertEqual(states[73]["phase_known_at"], closes[73])
        self.assertNotEqual(states[73]["episode_id"], old_episode)
        self.assertNotEqual(states[73]["phase_id"], old_phase)
        self.assertLess(states[72]["seed_start_idx"], 70)
        self.assertTrue(result["config"]["preserve_history"])
        rows = result["evidence"].loc[result["evidence"].idx.eq(72)]
        self.assertFalse(rows.qualified.any())
        opens = result["events"].loc[result["events"].event_type.eq("open")]
        self.assertEqual(opens.detected_idx.tolist(), [41, 72])
        self.assertEqual(opens.segment_idx.tolist(), [0, 1])

    def test_roll_without_active_anchor_counts_the_roll_bar_as_first_fresh_pass(self):
        bars, scores, closes = lifecycle_fixture()
        scores[:70] = np.nan
        result = derive_product_policy(bars, scores, closes, closes[-1], preserve_history=True)
        states = result["states"]
        self.assertEqual(states[70]["state"], "inactive")
        self.assertEqual(states[70]["raw_supported_lookbacks"], ())
        self.assertEqual(states[71]["state"], "forming")
        self.assertEqual(states[71]["candidate_known_at"], closes[71])
        self.assertEqual(states[72]["state"], "consolidating")
        self.assertEqual(states[72]["first_confirmation_at"], closes[72])

    def test_nonoverlap_barrier_is_not_carried_from_previous_contract(self):
        bars, scores, closes = lifecycle_fixture()
        result = derive_product_policy(bars, scores, closes, closes[-1], preserve_history=True)
        old_stop = result["events"].loc[(result["events"].event_type.eq("close"))
                                       & result["events"].detected_idx.eq(70)].iloc[0]
        new_open = result["events"].loc[(result["events"].event_type.eq("open"))
                                       & result["events"].detected_idx.eq(72)].iloc[0]
        self.assertLessEqual(new_open.start_idx, old_stop.end_idx)
        self.assertEqual(new_open.lookback, 50)

    def test_roll_clears_nonoverlap_barrier_even_when_old_anchor_already_stopped(self):
        bars, scores, closes = lifecycle_fixture()
        bars.loc[65, ["open", "high", "low", "close"]] = [105., 105.2, 104.8, 105.]
        result = derive_product_policy(bars, scores, closes, closes[-1], preserve_history=True)
        self.assertEqual(result["states"][65]["state"], "ended")
        self.assertEqual(result["states"][69]["state"], "inactive")
        self.assertEqual(result["states"][70]["state"], "inactive")
        opening = result["events"].loc[result["events"].event_type.eq("open")].iloc[-1]
        self.assertEqual(opening.detected_idx, 71)
        self.assertEqual(opening.segment_idx, 1)
        self.assertLess(opening.start_idx, 65)

    def test_roll_still_requires_same_pair_on_two_fresh_closes(self):
        bars, scores, closes = lifecycle_fixture(n=80)
        scores[71:, :] = np.nan
        scores[71, :2] = .55
        scores[72, 2:4] = .55
        scores[73, :2] = .55
        result = derive_product_policy(bars, scores, closes, closes[-1], preserve_history=True)
        self.assertEqual(result["events"].loc[result["events"].event_type.eq("open"),
                                              "detected_idx"].tolist(), [41])
        self.assertTrue(all(state["episode_id"] is None for state in result["states"][71:]))

    def test_prefix_and_future_poison_do_not_rewrite_roll_decisions(self):
        bars, scores, closes = lifecycle_fixture(n=88)
        before = bars.copy(deep=True)
        before_scores = scores.copy()
        full = derive_product_policy(bars, scores, closes, closes[-1], preserve_history=True)
        for cutoff in (69, 70, 71, 72, 73):
            prefix = derive_product_policy(bars.iloc[:cutoff + 1], scores[:cutoff + 1],
                closes[:cutoff + 1], closes[cutoff], preserve_history=True)
            poison = bars.copy(deep=True)
            poison[["open", "high", "low", "close"]] = poison[["open", "high", "low", "close"]].astype(object)
            poison.loc[cutoff + 1:, ["open", "high", "low", "close"]] = "FUTURE_POISON"
            poison.loc[cutoff + 1:, "contract"] = None
            poisoned_scores = scores.astype(object)
            poisoned_scores[cutoff + 1:] = "FUTURE_SCORE_POISON"
            actual = derive_product_policy(poison, poisoned_scores, closes, closes[cutoff], preserve_history=True)
            self.assertEqual(prefix["states"], full["states"][:cutoff + 1])
            self.assertEqual(actual["states"], prefix["states"])
            assert_frame_equal(actual["evidence"], prefix["evidence"], check_exact=True)
            assert_frame_equal(prefix["evidence"], full["evidence"].loc[
                full["evidence"].idx.le(cutoff)].reset_index(drop=True), check_exact=True)
        assert_frame_equal(bars, before, check_exact=True)
        np.testing.assert_equal(scores, before_scores)

    def test_hard_barrier_as_separate_input_restores_full_warmup(self):
        bars, scores, closes = lifecycle_fixture(n=85)
        # API supplies the short post-barrier fragment as a new invocation.
        fresh = bars.iloc[70:].reset_index(drop=True)
        matrix, measured = score_continuous_bars(fresh, closes[70:], as_of=closes[-1])
        self.assertTrue(matrix.empty)
        self.assertEqual(measured["actual_call_count"], 0)
        absent = np.full((len(fresh), len(DEFAULT_LOOKBACKS)), np.nan)
        result = derive_product_policy(fresh, absent, closes[70:], closes[-1], preserve_history=True)
        self.assertTrue(result["events"].empty)
        self.assertTrue(all(state["state"] == "inactive" for state in result["states"]))


if __name__ == "__main__":
    unittest.main()
