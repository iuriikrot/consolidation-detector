"""Indexed display validation must preserve the frozen causal contract."""
from copy import deepcopy
import unittest

from tests.test_ui_fixtures import synthetic_case
from consolidation_detector.ui.projection import indexed_visible_states


class IndexedProjectionTests(unittest.TestCase):
    def test_every_prefix_ignores_future_poison_and_retains_published_facts(self):
        case = synthetic_case()
        for i, bar in enumerate(case["bars"]):
            with self.subTest(i=i):
                states = deepcopy(case["states"])
                for future in states[i + 1:]:
                    future.update(state="FUTURE_POISON", episode_id={"bad": True}, idx=-99)
                expected = indexed_visible_states(case["states"], case["bars"], case["bars"][-1]["available_at"])[:i + 1]
                self.assertEqual(indexed_visible_states(states, case["bars"], bar["available_at"]), expected)

    def test_rewritten_anchor_confirmation_and_reused_phase_are_still_rejected(self):
        for field, value, index in (("candidate_known_at", "2024-01-02T18:00:00+00:00", 48),
                                    ("anchor_low", 98., 48),
                                    ("first_confirmation_at", "2024-01-02T20:00:00+00:00", 48),
                                    ("phase_id", "synthetic-ES-ESH4-phase-1", 65)):
            case = synthetic_case()
            case["states"][index][field] = value
            for validator in (indexed_visible_states,):
                with self.subTest(field=field, validator=validator.__name__):
                    with self.assertRaises(ValueError):
                        validator(case["states"], case["bars"], case["bars"][-1]["available_at"])

    def test_ambiguous_publication_clock_cannot_be_silently_accepted(self):
        case = synthetic_case()
        case["bars"][39]["available_at"] = case["bars"][40]["available_at"]
        with self.assertRaises(ValueError):
            indexed_visible_states(case["states"], case["bars"], case["bars"][-1]["available_at"])


if __name__ == "__main__": unittest.main()
