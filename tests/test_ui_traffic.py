"""Synthetic causal contracts for display-only persistence and qualified frames."""

from tests.test_ui_fixtures import fixture
from copy import deepcopy
from datetime import datetime, timedelta, timezone
import json
import unittest

from consolidation_detector.ui.chart import compose_view
from consolidation_detector.ui.traffic import build_traffic




def project(case, at, *, cases=None, **kwargs):
    cases = cases or [case]
    as_of = case["bars"][at]["available_at"]
    view = compose_view(cases, as_of, history_limit=None)
    return build_traffic(cases, as_of, view, **kwargs)


class TrafficProjectionTests(unittest.TestCase):
    def test_default_stages_first_red_second_yellow_third_and_later_green(self):
        case = fixture()
        expected = ["red", "yellow", "green", "green", "green"]
        for age, stage in enumerate(expected, 1):
            result = project(case, 41 + age)
            row = result["rows"][-1]
            self.assertEqual((row["phase_age"], row["maturity_stage"]), (age, stage))
            self.assertEqual(len(result["boxes"]), int(age >= 3))
        self.assertEqual(result["boxes"][0]["box_known_at"], case["bars"][44]["available_at"])
        self.assertFalse(result["boxes"][0]["completed"])
        self.assertEqual(result["boxes"][0]["start_idx"], 42)

    def test_custom_stage_thresholds_and_validation(self):
        case = fixture()
        result = project(case, 45, yellow_from=2, green_from=4)
        self.assertEqual([row["maturity_stage"] for row in result["rows"][-4:]],
                         ["red", "yellow", "yellow", "green"])
        self.assertEqual(len(result["boxes"]), 1)
        view = compose_view([case], case["bars"][46]["available_at"])
        for yellow, green in [(1, 5), (3, 3), (4, 3), (True, 5), (3, True), (3., 5), (3, 5.0)]:
            with self.subTest(yellow=yellow, green=green), self.assertRaises(ValueError):
                build_traffic([case], case["bars"][46]["available_at"], view,
                              yellow_from=yellow, green_from=green)

    def test_short_phases_are_boxed_only_after_the_default_third_close(self):
        for length, stage in [(1, "red"), (2, "yellow"), (3, "green"), (4, "green")]:
            case = fixture(length=length)
            before = project(case, 41 + length)
            after = project(case, 42 + length)
            self.assertEqual(len(before["boxes"]), int(length >= 3))
            self.assertEqual(len(after["boxes"]), int(length >= 3))
            self.assertFalse(before["phases"][0]["completed"])
            phase = after["phases"][0]
            self.assertTrue(phase["completed"])
            self.assertFalse(phase["censored"])
            self.assertEqual(phase["stage"], stage)
            self.assertEqual(phase["confirmed_closes"], length)
            self.assertEqual(phase["ended_known_at"], case["bars"][42 + length]["available_at"])
            self.assertEqual(phase["end_idx"], 41 + length)

    def test_green_completion_is_known_only_at_next_exact_close(self):
        case = fixture(length=3)
        before = project(case, 44)["boxes"][0]
        after = project(case, 45)["boxes"][0]
        self.assertFalse(before["completed"])
        self.assertIsNone(before["ended_known_at"])
        self.assertTrue(after["completed"])
        self.assertEqual(after["ended_known_at"], case["bars"][45]["available_at"])
        self.assertEqual((after["start_idx"], after["end_idx"]), (42, 44))
        self.assertEqual(after["confirmed_closes"], 3)

    def test_loaded_period_edge_is_right_censored_even_if_no_more_bars_exist(self):
        case = fixture()
        case["bars"] = case["bars"][:47]
        case["states"] = case["states"][:47]
        phase = project(case, 46)["boxes"][0]
        self.assertFalse(phase["completed"])
        self.assertTrue(phase["censored"])
        self.assertEqual(phase["censor_reason"], "active_right_edge")

    def test_display_crop_retains_full_age_true_origin_and_box_bounds(self):
        case = fixture()
        case["bars"][42].update(low=98., high=104.)
        at = case["bars"][47]["available_at"]
        view = compose_view([case], at, visible_start=case["bars"][45]["available_at"],
                            history_limit=2)
        result = build_traffic([case], at, view)
        self.assertEqual([row["phase_age"] for row in result["rows"]], [5, 6])
        phase = result["boxes"][0]
        self.assertEqual((phase["start_idx"], phase["end_idx"]), (46, 47))
        self.assertEqual((phase["true_start_idx"], phase["true_end_idx"]), (42, 47))
        self.assertEqual(phase["source_start_idx"], 42)
        self.assertEqual(phase["confirmed_closes"], 6)
        self.assertEqual(phase["visible_confirmed_closes"], 2)
        self.assertEqual((phase["low"], phase["high"]), (100.2, 100.2))
        self.assertEqual((phase["ohlc_low"], phase["ohlc_high"]), (98., 104.))
        self.assertEqual(phase["price_basis"], "close")
        self.assertTrue(phase["clipped_left"])
        self.assertFalse(phase["completed"])

    def test_close_bounds_ignore_huge_wicks_but_preserve_ohlc_and_states(self):
        case = fixture()
        for index, value in enumerate((100.05, 100.15, 100.4, 100.1, 100.3, 100.25), 42):
            case["bars"][index]["close"] = value
        case["bars"][42].update(low=1., high=300.)
        original = deepcopy(case)
        cutoff = case["bars"][47]["available_at"]
        full = compose_view([case], cutoff, history_limit=None)
        cropped = compose_view([case], cutoff, history_limit=2)
        complete = build_traffic([case], cutoff, full)["boxes"][0]
        clipped = build_traffic([case], cutoff, cropped)["boxes"][0]
        for box in (complete, clipped):
            self.assertEqual((box["low"], box["high"]), (100.05, 100.4))
            self.assertEqual((box["close_low"], box["close_high"]), (100.05, 100.4))
            self.assertEqual((box["ohlc_low"], box["ohlc_high"]), (1., 300.))
            self.assertEqual(box["price_basis"], "close")
            self.assertEqual(box["confirmed_closes"], 6)
            self.assertEqual(box["box_known_at"], case["bars"][44]["available_at"])
        self.assertEqual(case, original)
        self.assertEqual(full, compose_view([case], cutoff, history_limit=None))

    def test_past_row_stages_never_repaint_with_later_green_or_completion(self):
        case = fixture()
        early, later = project(case, 44), project(case, 50)
        self.assertEqual(early["rows"], later["rows"][:len(early["rows"])])
        self.assertEqual([row["maturity_stage"] for row in later["rows"][42:47]],
                         ["red", "yellow", "green", "green", "green"])

    def test_future_payload_poison_and_future_only_bounds_do_not_affect_prefix(self):
        case = fixture()
        at = case["bars"][46]["available_at"]
        view = compose_view([case], at, history_limit=None)
        expected = build_traffic([case], at, view)
        changed = deepcopy(case)
        for bar in changed["bars"][47:]:
            bar.update(time="NOT_A_DATE", open="POISON", high="POISON", low="POISON", close="POISON")
        for state in changed["states"][47:]:
            state.update(idx="POISON", state="POISON", phase_id={"future": True},
                         anchor_low="POISON", current_lookback="POISON")
        self.assertEqual(expected, build_traffic([changed], at, view))
        self.assertEqual((expected["boxes"][0]["low"], expected["boxes"][0]["high"]), (100.2, 100.2))
        self.assertEqual((expected["boxes"][0]["ohlc_low"], expected["boxes"][0]["ohlc_high"]), (99., 101.))
        self.assertNotIn("FORBIDDEN", json.dumps(expected))

    def test_bounds_use_confirmed_candles_not_raw_anchor_seed_or_stop_candle(self):
        case = fixture(length=5)
        case["bars"][20].update(low=1., high=300.)
        case["bars"][47].update(low=2., high=200.)
        phase = project(case, 47)["boxes"][0]
        self.assertEqual((phase["low"], phase["high"]), (100.2, 100.2))
        self.assertEqual((phase["ohlc_low"], phase["ohlc_high"]), (99., 101.))
        at_first = project(case, 42)["phases"][0]
        self.assertEqual((at_first["low"], at_first["high"]), (100.2, 100.2))
        self.assertEqual((at_first["ohlc_low"], at_first["ohlc_high"]), (99., 101.))

    def test_missing_calculation_censors_and_resets_age_without_joining_same_phase(self):
        case = fixture(length=12)
        case["coverage"]["calculated_ranges"] = [
            {"start_idx": 40, "end_idx": 46}, {"start_idx": 48, "end_idx": 59}]
        result = project(case, 53)
        self.assertEqual([row["phase_age"] for row in result["rows"][46:50]], [5, None, 1, 2])
        self.assertEqual(len(result["boxes"]), 2)
        first, second = result["boxes"]
        self.assertEqual(first["censor_reason"], "calculation_gap")
        self.assertFalse(first["completed"])
        self.assertIsNone(first["ended_known_at"])
        self.assertNotEqual(first["display_phase_id"], second["display_phase_id"])
        self.assertTrue(second["left_censored"])
        self.assertEqual(second["confirmed_closes"], 6)

    def test_contracts_with_identical_episode_and_phase_ids_never_join(self):
        first = fixture(length=18)
        second = fixture(start=datetime(2024, 1, 5, tzinfo=timezone.utc),
                         identifier="case-b", contract="ESM4")
        result = project(second, 46, cases=[second, first])
        self.assertEqual(len(result["boxes"]), 2)
        left, right = result["boxes"]
        self.assertEqual(left["censor_reason"], "case_boundary")
        self.assertFalse(left["completed"])
        self.assertEqual((right["true_start_idx"], right["source_start_idx"]), (102, 42))
        self.assertEqual(result["rows"][-1]["phase_age"], 5)
        self.assertEqual(left["phase_id"], right["phase_id"])
        self.assertNotEqual(left["display_phase_id"], right["display_phase_id"])

    def test_unavailable_source_index_censors_even_when_later_state_is_calculated(self):
        case = fixture(length=12)
        # An unavailable source slot must not be treated as an observed stop.
        # Its payload is deliberately invalid; the close clock excludes it.
        missing = "2099-01-01T00:00:00+00:00"
        case["bars"][47].update(available_at=missing, time="POISON", open="POISON")
        case["states"][47].update(available_at=missing, state="POISON")
        for state in case["states"][48:54]:
            state.update(phase_id="new-phase-after-gap", phase_known_at=case["bars"][48]["available_at"])
        result = project(case, 53)
        first, second = result["boxes"]
        self.assertEqual(first["censor_reason"], "source_index_gap")
        self.assertFalse(first["completed"])
        self.assertIsNone(first["ended_known_at"])
        self.assertEqual(second["source_start_idx"], 48)
        self.assertEqual(second["confirmed_closes"], 6)

    def test_empty_visible_range_has_no_rows_or_frames(self):
        case = fixture()
        at = case["bars"][46]["available_at"]
        view = compose_view([case], at, visible_start=case["bars"][55]["available_at"])
        result = build_traffic([case], at, view)
        self.assertEqual((result["rows"], result["boxes"], result["phases"]), ([], [], []))

    def test_market_calendar_pause_does_not_break_consecutive_source_closes(self):
        case = fixture()
        for index in range(45, len(case["bars"])):
            for field in ("time", "available_at"):
                old = datetime.fromisoformat(case["bars"][index][field])
                case["bars"][index][field] = (old + timedelta(days=2)).isoformat()
            case["states"][index]["available_at"] = case["bars"][index]["available_at"]
        result = project(case, 46)
        self.assertEqual(result["rows"][-1]["phase_age"], 5)
        self.assertEqual(len(result["boxes"]), 1)

    def test_stale_coordinates_rejected_and_input_objects_not_mutated(self):
        case = fixture()
        at = case["bars"][46]["available_at"]
        view = compose_view([case], at)
        old_case, old_view = deepcopy(case), deepcopy(view)
        build_traffic([case], at, view)
        self.assertEqual(case, old_case)
        self.assertEqual(view, old_view)
        for change in [{"source_index": 0}, {"case_id": "missing"}, {"index": 987}, {"close": 100.3}]:
            stale = deepcopy(view)
            stale["bars"][-1].update(change)
            with self.subTest(change=change), self.assertRaises(ValueError):
                build_traffic([case], at, stale)


if __name__ == "__main__":
    unittest.main()
