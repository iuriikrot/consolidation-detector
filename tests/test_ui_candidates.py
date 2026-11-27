"""Synthetic contracts for neutral candidate publication, censoring and replay."""

from copy import deepcopy
from datetime import datetime, timedelta, timezone
import unittest

from consolidation_detector.ui.candidates import build_candidates
from consolidation_detector.ui.chart import compose_view
from tests.test_ui_fixtures import fixture


def candidate_case(*, confirmed_at=42, stop=50, **kwargs):
    case = fixture(**kwargs)
    for index, state in enumerate(case["states"]):
        if index < 40:
            continue
        anchored = stop is None or index <= stop
        ended = stop is not None and index == stop
        confirmed = anchored and confirmed_at is not None and index >= confirmed_at
        state.update(
            state=("inactive" if not anchored else "ended" if ended else
                   "consolidating" if confirmed else "forming"),
            anchor_alive=anchored and not ended,
            episode_id="same-anchor-id" if anchored else None,
            candidate_known_at=case["bars"][40]["available_at"] if anchored else None,
            first_confirmation_at=(case["bars"][confirmed_at]["available_at"] if confirmed else None),
            phase_id="same-phase-id" if confirmed and not ended else None,
            phase_known_at=(case["bars"][confirmed_at]["available_at"] if confirmed and not ended else None),
            local_direction=None,
        )
    return case


def project(case, index, *, cases=None, **kwargs):
    cases = cases or [case]
    cutoff = case["bars"][index]["available_at"]
    view = compose_view(cases, cutoff, **kwargs)
    return build_candidates(cases, cutoff, view), view


class CandidateProjectionTests(unittest.TestCase):
    def test_candidate_begins_on_publication_close_never_historical_seed(self):
        case = candidate_case()
        before, _ = project(case, 39)
        self.assertEqual(before, {"boxes": [], "markers": []})
        result, view = project(case, 40)
        box, marker = result["boxes"][0], result["markers"][0]
        self.assertEqual((box["start_idx"], box["end_idx"]), (40, 40))
        self.assertEqual(box["true_publication_idx"], 40)
        self.assertEqual(box["candidate_known_at"], case["bars"][40]["available_at"])
        self.assertEqual(marker["available_at"], box["candidate_known_at"])
        self.assertEqual(marker["marker_price"], case["bars"][40]["high"])
        self.assertLess(view["states"][-1]["seed_end_idx"], box["start_idx"])
        self.assertEqual(box["anchor_lookback"], 20)
        self.assertEqual(box["seed_start_available_at"], case["bars"][20]["available_at"])
        self.assertEqual(box["seed_end_available_at"], case["bars"][39]["available_at"])
        self.assertLess(box["seed_end_available_at"], box["candidate_known_at"])
        self.assertEqual(marker["seed_start_available_at"], box["seed_start_available_at"])
        self.assertFalse(box["confirmed"])
        self.assertIsNone(box["first_confirmation_at"])

    def test_failed_candidate_is_visible_before_and_after_actual_stop(self):
        case = candidate_case(confirmed_at=None, stop=45)
        before, _ = project(case, 44)
        box = before["boxes"][0]
        self.assertFalse(box["completed"])
        self.assertTrue(box["censored"])
        self.assertIsNone(box["ended_known_at"])
        self.assertEqual(box["censor_reason"], "active_right_edge")
        stopped, _ = project(case, 45)
        box = stopped["boxes"][0]
        self.assertEqual((box["start_idx"], box["end_idx"]), (40, 44))
        self.assertTrue(box["completed"])
        self.assertFalse(box["confirmed"])
        self.assertFalse(box["censored"])
        self.assertEqual(box["ended_known_at"], case["bars"][45]["available_at"])
        self.assertIsNone(box["first_confirmation_at"])

    def test_confirmation_metadata_only_appears_on_actual_confirmation_close(self):
        case = candidate_case()
        before, _ = project(case, 41)
        confirmed, _ = project(case, 42)
        self.assertFalse(before["boxes"][0]["confirmed"])
        self.assertIsNone(before["markers"][0]["first_confirmation_at"])
        self.assertTrue(confirmed["boxes"][0]["confirmed"])
        self.assertEqual(confirmed["boxes"][0]["first_confirmation_at"],
                         case["bars"][42]["available_at"])
        self.assertEqual(confirmed["boxes"][0]["start_idx"], 40)

    def test_future_prices_states_and_stop_metadata_cannot_change_prefix(self):
        case = candidate_case()
        before = deepcopy(case)
        expected, _ = project(case, 43)
        poisoned = deepcopy(case)
        for bar in poisoned["bars"][44:]:
            bar.update(open="FUTURE_POISON", high="FUTURE_POISON")
        for state in poisoned["states"][44:]:
            state.update(state="FUTURE_POISON", episode_id={"future": True},
                         candidate_known_at="FUTURE_POISON", anchor_low="FUTURE_POISON")
        actual, _ = project(poisoned, 43)
        self.assertEqual(actual, expected)
        self.assertEqual(case, before)
        self.assertIsNone(actual["boxes"][0]["ended_known_at"])

    def test_crop_keeps_true_publication_and_fixed_anchor_without_new_marker(self):
        case = candidate_case()
        case["bars"][45].update(low=98., high=104.)
        result, _ = project(case, 47, visible_start=case["bars"][45]["available_at"],
                            history_limit=2)
        box = result["boxes"][0]
        self.assertEqual((box["start_idx"], box["end_idx"]), (46, 47))
        self.assertEqual((box["true_start_idx"], box["true_end_idx"]), (40, 47))
        self.assertEqual(box["true_publication_idx"], 40)
        self.assertEqual(box["true_start_available_at"], case["bars"][40]["available_at"])
        self.assertEqual((box["low"], box["high"]), (90., 120.))
        self.assertEqual(box["seed_start_available_at"], case["bars"][20]["available_at"])
        self.assertEqual(box["seed_end_available_at"], case["bars"][39]["available_at"])
        self.assertTrue(box["clipped_left"])
        self.assertEqual(result["markers"], [])

    def test_marker_is_present_only_when_actual_publication_candle_is_visible(self):
        case = candidate_case()
        includes, _ = project(case, 43, history_limit=4)
        excludes, _ = project(case, 43, history_limit=3)
        self.assertEqual([m["index"] for m in includes["markers"]], [40])
        self.assertEqual(excludes["markers"], [])

    def test_calculation_gap_censors_and_splits_observation_without_bridging(self):
        case = candidate_case()
        case["coverage"]["calculated_ranges"] = [
            {"start_idx": 40, "end_idx": 44}, {"start_idx": 46, "end_idx": 59}]
        result, _ = project(case, 50)
        first, resumed = result["boxes"]
        self.assertEqual((first["start_idx"], first["end_idx"]), (40, 44))
        self.assertEqual(first["censor_reason"], "calculation_gap")
        self.assertFalse(first["completed"])
        self.assertIsNone(first["ended_known_at"])
        self.assertEqual((resumed["start_idx"], resumed["end_idx"]), (46, 49))
        self.assertTrue(resumed["left_censored"])
        self.assertTrue(resumed["clipped_left"])
        self.assertEqual(resumed["true_start_available_at"], case["bars"][46]["available_at"])
        self.assertEqual(resumed["true_publication_available_at"], case["bars"][40]["available_at"])
        self.assertEqual(resumed["true_publication_idx"], 40)
        self.assertTrue(resumed["completed"])
        self.assertEqual([m["index"] for m in result["markers"]], [40])

    def test_uncalculated_stop_never_completes_candidate(self):
        case = candidate_case()
        case["coverage"]["calculated_ranges"] = [
            {"start_idx": 40, "end_idx": 49}, {"start_idx": 51, "end_idx": 59}]
        result, _ = project(case, 51)
        box = result["boxes"][0]
        self.assertFalse(box["completed"])
        self.assertIsNone(box["ended_known_at"])
        self.assertEqual(box["censor_reason"], "calculation_gap")

    def test_contract_cases_with_same_episode_id_keep_distinct_candidates(self):
        first = candidate_case(stop=None)
        second = candidate_case(stop=None, identifier="case-b", contract="ESM4",
                                start=datetime(2024, 1, 5, tzinfo=timezone.utc))
        result, _ = project(second, 44, cases=[first, second], history_limit=None)
        a, b = result["boxes"]
        self.assertEqual(a["episode_id"], b["episode_id"])
        self.assertNotEqual(a["case_id"], b["case_id"])
        self.assertEqual((a["start_idx"], b["start_idx"]), (40, 100))
        self.assertEqual(a["censor_reason"], "case_boundary")
        self.assertFalse(a["completed"])
        self.assertEqual(b["censor_reason"], "active_right_edge")
        self.assertEqual([m["index"] for m in result["markers"]], [40, 100])
        self.assertEqual(a["seed_start_available_at"], first["bars"][20]["available_at"])
        self.assertEqual(b["seed_start_available_at"], second["bars"][20]["available_at"])

    def test_market_pause_does_not_reset_contiguous_calculated_source_observations(self):
        case = candidate_case(stop=None)
        for index, bar in enumerate(case["bars"][44:], 44):
            for key in ("time", "available_at"):
                bar[key] = (datetime.fromisoformat(bar[key]) + timedelta(days=2)).isoformat()
            case["states"][index]["available_at"] = bar["available_at"]
        # Publication/confirmation precede the pause, so their clocks are fixed.
        result, _ = project(case, 48)
        self.assertEqual(len(result["boxes"]), 1)
        self.assertEqual((result["boxes"][0]["start_idx"], result["boxes"][0]["end_idx"]), (40, 48))

    def test_stale_view_coordinates_are_rejected_without_mutating_inputs(self):
        case = candidate_case()
        result, view = project(case, 44)
        original = deepcopy(view)
        invalid = deepcopy(view)
        invalid["bars"][-1]["high"] += 1
        with self.assertRaises(ValueError):
            build_candidates([case], case["bars"][44]["available_at"], invalid)
        self.assertEqual(view, original)
        self.assertEqual(build_candidates([case], case["bars"][44]["available_at"], view), result)

    def test_empty_visible_range_has_no_frame_or_synthetic_marker(self):
        case = candidate_case()
        result, _ = project(case, 44, visible_start=case["bars"][45]["available_at"])
        self.assertEqual(result, {"boxes": [], "markers": []})


if __name__ == "__main__":
    unittest.main()
