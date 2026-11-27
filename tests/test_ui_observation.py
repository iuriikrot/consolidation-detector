"""Current-card facts retain causal clocks across replay, crop and owners."""

from copy import deepcopy
from datetime import datetime, timezone
import unittest

from consolidation_detector.ui.chart import compose_view
from consolidation_detector.ui.observation import observation_summary
from consolidation_detector.ui.traffic import build_traffic
from tests.test_ui_traffic import fixture


def observe(case, index, *, cases=None, history_limit=None, **settings):
    cases = cases or [case]
    as_of = case["bars"][index]["available_at"]
    view = compose_view(cases, as_of, history_limit=history_limit)
    traffic = build_traffic(cases, as_of, view, **settings)
    return observation_summary(view, traffic), view, traffic


class ObservationSummaryTests(unittest.TestCase):
    def test_actual_box_clock_follows_configured_green_threshold_not_phase_left_edge(self):
        case = fixture(length=12)
        for green_from, yellow_from in [(3, 2), (5, 3), (8, 3)]:
            with self.subTest(green_from=green_from):
                index = 42 + green_from - 1
                before, _, _ = observe(case, index - 1, green_from=green_from,
                                       yellow_from=yellow_from)
                at, _, _ = observe(case, index, green_from=green_from,
                                   yellow_from=yellow_from)
                later, _, _ = observe(case, index + 1, green_from=green_from,
                                      yellow_from=yellow_from)
                self.assertIsNone(before["box_known_at"])
                self.assertEqual(at["phase_known_at"], case["bars"][42]["available_at"])
                self.assertEqual(at["box_known_at"], case["bars"][index]["available_at"])
                self.assertEqual(later["box_known_at"], at["box_known_at"])
                self.assertEqual((at["phase_age"], at["maturity_stage"]), (green_from, "green"))

    def test_crop_preserves_original_clocks_age_and_three_distinct_ranges(self):
        case = fixture(length=12)
        case["bars"][42].update(low=98., high=104.)
        case["states"][48].update(current_low=96., current_high=109., current_lookback=12)
        full, _, _ = observe(case, 48)
        cropped, _, _ = observe(case, 48, history_limit=1)
        self.assertEqual(full, cropped)
        self.assertEqual(cropped["phase_age"], 7)
        self.assertEqual(cropped["phase_range"], {
            "low": 95., "high": 110., "lookback": 8,
            "known_at": case["bars"][42]["available_at"], "price_basis": "ohlc"})
        self.assertEqual(cropped["current_range"], {"low": 96., "high": 109., "lookback": 12, "price_basis": "ohlc"})
        self.assertEqual(cropped["confirmed_envelope"], {
            "low": 100.2, "high": 100.2, "confirmed_closes": 7, "price_basis": "close"})
        self.assertEqual(cropped["confirmed_ohlc_envelope"], {
            "low": 98., "high": 104., "confirmed_closes": 7, "price_basis": "ohlc"})
        self.assertEqual(cropped["display_price_basis"], "close")
        self.assertEqual(cropped["raw_anchor"], {
            "low": 90., "high": 120., "lookback": 20,
            "known_at": case["bars"][40]["available_at"], "price_basis": "ohlc"})

    def test_close_display_is_distinct_from_unchanged_ohlc_witness_and_raw_anchor(self):
        case = fixture(length=12)
        for index, value in enumerate((100.05, 100.15, 100.4, 100.1, 100.3, 100.25), 42):
            case["bars"][index]["close"] = value
        case["bars"][42].update(low=1., high=300.)
        original = deepcopy(case)
        result, _, _ = observe(case, 47, history_limit=2)
        self.assertEqual((result["confirmed_envelope"]["low"], result["confirmed_envelope"]["high"]),
                         (100.05, 100.4))
        self.assertEqual(result["confirmed_envelope"]["price_basis"], "close")
        self.assertEqual((result["confirmed_ohlc_envelope"]["low"], result["confirmed_ohlc_envelope"]["high"]),
                         (1., 300.))
        for field in ("phase_range", "current_range", "raw_anchor", "confirmed_ohlc_envelope"):
            self.assertEqual(result[field]["price_basis"], "ohlc")
        self.assertEqual((result["raw_anchor"]["low"], result["raw_anchor"]["high"]), (90., 120.))
        self.assertEqual(result["phase_known_at"], case["bars"][42]["available_at"])
        self.assertEqual(result["box_known_at"], case["bars"][44]["available_at"])
        self.assertEqual(result["phase_age"], 6)
        self.assertEqual(case, original)

    def test_new_phase_within_old_episode_keeps_its_own_clock(self):
        case = fixture(length=3)
        for state in case["states"][48:56]:
            state.update(state="consolidating", phase_id="second-phase",
                         phase_known_at=case["bars"][48]["available_at"],
                         current_low=97., current_high=107.)
        result, _, _ = observe(case, 52, history_limit=2)
        self.assertEqual(result["first_confirmation_at"], case["bars"][42]["available_at"])
        self.assertEqual(result["phase_known_at"], case["bars"][48]["available_at"])
        self.assertEqual(result["box_known_at"], case["bars"][50]["available_at"])
        self.assertEqual(result["phase_age"], 5)
        self.assertEqual(result["phase_range"]["low"], 97.)

    def test_same_episode_and_phase_ids_in_other_contract_do_not_supply_old_green_box(self):
        first = fixture(length=18)
        second = fixture(length=10, start=datetime(2024, 1, 5, tzinfo=timezone.utc),
                         identifier="case-b", contract="ESM4")
        second["states"][42].update(current_low=94., current_high=108.)
        result, _, _ = observe(second, 43, cases=[first, second])
        self.assertEqual(result["case_id"], "case-b")
        self.assertEqual((result["phase_age"], result["maturity_stage"]), (2, "yellow"))
        self.assertEqual(result["phase_range"]["low"], 94.)
        self.assertIsNone(result["box_known_at"])
        self.assertEqual(result["confirmed_envelope"]["confirmed_closes"], 2)

    def test_wrong_owner_or_display_phase_never_attaches_foreign_envelope(self):
        case = fixture(length=12)
        _, view, traffic = observe(case, 48)
        for field, value in [("case_id", "other-case"), ("episode_id", "other-episode"),
                             ("phase_id", "other-phase"), ("display_phase_id", ["wrong-segment"])]:
            changed = deepcopy(traffic)
            changed["phases"][0][field] = value
            with self.subTest(field=field):
                result = observation_summary(view, changed)
                self.assertIsNone(result["box_known_at"])
                self.assertIsNone(result["confirmed_envelope"])
                self.assertIsNone(result["confirmed_ohlc_envelope"])
        changed = deepcopy(traffic)
        changed["rows"][-1]["case_id"] = "other-case"
        result = observation_summary(view, changed)
        self.assertIsNone(result["phase_age"])
        self.assertIsNone(result["maturity_stage"])

    def test_calculation_gap_starts_new_display_age_without_reusing_old_green_clock(self):
        case = fixture(length=12)
        case["coverage"]["calculated_ranges"] = [
            {"start_idx": 40, "end_idx": 46}, {"start_idx": 48, "end_idx": 59}]
        result, _, traffic = observe(case, 49)
        self.assertEqual(len(traffic["phases"]), 2)
        self.assertIsNotNone(traffic["phases"][0]["box_known_at"])
        self.assertEqual(result["phase_known_at"], case["bars"][42]["available_at"])
        self.assertEqual((result["phase_age"], result["maturity_stage"]), (2, "yellow"))
        self.assertIsNone(result["box_known_at"])
        self.assertEqual(result["confirmed_envelope"]["confirmed_closes"], 2)

    def test_ended_confirmation_does_not_carry_old_phase_and_frame_into_current_signal(self):
        case = fixture(length=5)
        result, _, traffic = observe(case, 47)
        self.assertTrue(traffic["boxes"])
        self.assertEqual(result["state"], "directional_inside")
        self.assertEqual(result["local_direction"], "up")
        self.assertEqual(result["local_direction_lookback"], 8)
        self.assertEqual(result["first_confirmation_at"], case["bars"][42]["available_at"])
        for field in ("phase_id", "phase_known_at", "box_known_at", "phase_age",
                      "maturity_stage", "phase_range", "confirmed_envelope", "confirmed_ohlc_envelope"):
            self.assertIsNone(result[field], field)

    def test_warmup_and_unavailable_do_not_publish_market_conclusions(self):
        case = fixture(length=12)
        _, view, traffic = observe(case, 48)
        for coverage in ("warmup", "unavailable"):
            changed = deepcopy(view)
            changed["coverage"][-1] = coverage
            result = observation_summary(changed, traffic)
            with self.subTest(coverage=coverage):
                self.assertFalse(result["has_market_observation"])
                for key in ("local_direction", "local_direction_lookback", "scale_conflict",
                            "broad_range_supported", "phase_range", "current_range",
                            "confirmed_envelope", "confirmed_ohlc_envelope", "raw_anchor", "phase_known_at", "box_known_at"):
                    self.assertIsNone(result[key], key)

    def test_unpublished_facts_stay_unknown_and_inputs_are_not_mutated(self):
        case = fixture(length=12)
        _, view, traffic = observe(case, 48)
        for field in ("broad_range_supported", "local_direction", "scale_conflict"):
            view["states"][-1].pop(field, None)
        before = deepcopy((view, traffic))
        result = observation_summary(view, traffic)
        self.assertEqual((view, traffic), before)
        self.assertIsNone(result["broad_range_supported"])
        self.assertIsNone(result["local_direction"])
        self.assertIsNone(result["scale_conflict"])
        result["display_phase_id"][0] = "changed-output"
        result["phase_range"]["low"] = -1
        self.assertEqual((view, traffic), before)
        empty = observation_summary({"bars": []}, {})
        self.assertFalse(empty["has_market_observation"])
        self.assertIsNone(empty["state"])


if __name__ == "__main__":
    unittest.main()
