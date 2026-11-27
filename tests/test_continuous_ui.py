"""A coherent price series keeps context but never joins observations across rolls."""

from copy import deepcopy
import unittest
from xml.etree import ElementTree as ET

from consolidation_detector.ui.candidates import build_candidates
from consolidation_detector.ui.chart import (compose_view, crop_view, interactive_chart,
                                              price_precision, render_product_chart)
from consolidation_detector.ui.observation import observation_summary
from consolidation_detector.ui.traffic import build_traffic
from consolidation_detector.ui.traffic_chart import render_traffic_chart
from consolidation_detector.ui.trading_chart import interactive_trading_chart
from consolidation_detector.ui.validation import closed_bars
from tests.test_ui_fixtures import fixture


def continuous_case():
    """Synthetic roll at 49, old phase 42..48, fresh candidate/phase at 52/54."""
    case = fixture()
    case["contract"] = "continuous"
    case["price_mode"] = "continuous"
    for index, (bar, state) in enumerate(zip(case["bars"], case["states"])):
        bar["contract"] = "ESH4" if index < 49 else "ESM4"
        old = 40 <= index <= 49
        new = index >= 52
        anchored = old or new
        confirmed = old and index >= 42 or new and index >= 54
        ended = index == 49
        publication = 40 if old else 52
        confirmation = 42 if old else 54
        state.update(
            state=("inactive" if not anchored else "ended" if ended else
                   "consolidating" if confirmed else "forming"),
            anchor_alive=anchored and not ended,
            episode_id=("old-anchor" if old else "new-anchor") if anchored else None,
            candidate_known_at=case["bars"][publication]["available_at"] if anchored else None,
            first_confirmation_at=case["bars"][confirmation]["available_at"] if confirmed else None,
            phase_id=("old-phase" if old else "new-phase") if confirmed and not ended else None,
            phase_known_at=case["bars"][confirmation]["available_at"] if confirmed and not ended else None,
            seed_start_idx=20 if old else 32 if new else None,
            seed_end_idx=39 if old else 51 if new else None,
            anchor_lookback=20 if anchored else None,
            anchor_low=90. if old else 95. if new else None,
            anchor_high=120. if old else 115. if new else None,
            local_direction=None,
        )
    return case


def projected(case, index, **kwargs):
    cutoff = case["bars"][index]["available_at"]
    view = compose_view([case], cutoff, **kwargs)
    return view, build_traffic([case], cutoff, view), build_candidates([case], cutoff, view)


class ContinuousProjectionTests(unittest.TestCase):
    def test_bar_state_phase_and_observation_contracts_use_actual_origin(self):
        case = continuous_case()
        view, traffic, _ = projected(case, 59, history_limit=None)
        self.assertEqual([b["contract"] for b in view["bars"]], ["ESH4"] * 49 + ["ESM4"] * 11)
        self.assertEqual([s["contract"] for s in view["states"]], [b["contract"] for b in view["bars"]])
        self.assertEqual([p["contract"] for p in view["phases"]], ["ESH4", "ESM4"])
        self.assertNotIn("continuous", {p["contract"] for p in view["phases"]})
        self.assertEqual(observation_summary(view, traffic)["contract"], "ESM4")
        self.assertEqual(view["coverage"][49:], ["calculated"] * 11)

    def test_roll_censors_old_green_frame_and_restarts_new_phase_age(self):
        case = continuous_case()
        view, traffic, _ = projected(case, 59, history_limit=None)
        old, new = traffic["boxes"]
        self.assertEqual((old["contract"], old["source_start_idx"], old["source_end_idx"]),
                         ("ESH4", 42, 48))
        self.assertEqual(old["censor_reason"], "contract_change")
        self.assertTrue(old["censored"])
        self.assertFalse(old["completed"])
        self.assertIsNone(old["ended_known_at"])
        self.assertEqual((new["contract"], new["source_start_idx"]), ("ESM4", 54))
        self.assertEqual([r["phase_age"] for r in traffic["rows"]][49:55],
                         [None, None, None, None, None, 1])
        self.assertEqual(traffic["rows"][54]["maturity_stage"], "red")
        self.assertEqual(new["box_known_at"], case["bars"][58]["available_at"])
        self.assertEqual(view["states"][49]["state"], "ended")

    def test_candidate_frame_stays_on_old_contract_and_does_not_complete_on_roll(self):
        case = continuous_case()
        _, _, candidates = projected(case, 59, history_limit=None)
        old, new = candidates["boxes"]
        self.assertEqual((old["contract"], old["start_idx"], old["end_idx"]), ("ESH4", 40, 48))
        self.assertFalse(old["completed"])
        self.assertIsNone(old["ended_known_at"])
        self.assertEqual(old["censor_reason"], "contract_change")
        self.assertEqual((new["contract"], new["start_idx"]), ("ESM4", 52))
        self.assertEqual([m["index"] for m in candidates["markers"]], [40, 52])
        self.assertEqual([m["contract"] for m in candidates["markers"]], ["ESH4", "ESM4"])

    def test_contract_filter_preserves_phase_age_publication_clock_and_coverage(self):
        case = continuous_case()
        view, traffic, candidates = projected(case, 57, contract="ESM4", history_limit=2)
        self.assertEqual([b["source_index"] for b in view["bars"]], [56, 57])
        self.assertEqual(view["coverage"], ["calculated", "calculated"])
        self.assertEqual([r["phase_age"] for r in traffic["rows"]], [3, 4])
        self.assertEqual([r["maturity_stage"] for r in traffic["rows"]], ["yellow", "yellow"])
        self.assertEqual(view["phases"][0]["phase_known_at"], case["bars"][54]["available_at"])
        self.assertEqual(candidates["boxes"][0]["candidate_known_at"], case["bars"][52]["available_at"])
        self.assertEqual(candidates["boxes"][0]["true_start_idx"], 52)
        self.assertEqual(candidates["markers"], [])
        self.assertEqual(view["phases"][0]["contract"], "ESM4")

    def test_filter_happens_before_history_limit_and_never_reindexes(self):
        case = continuous_case()
        view, _, _ = projected(case, 59, contract="ESH4", history_limit=2)
        self.assertEqual([b["index"] for b in view["bars"]], [47, 48])
        full, _, _ = projected(case, 59, history_limit=None)
        self.assertEqual(crop_view(full, 2, contract="ESH4"), view)
        self.assertEqual(compose_view([case], case["bars"][48]["available_at"], contract="ESM4")["bars"], [])

    def test_roll_is_not_known_one_close_before_and_future_contract_poison_is_ignored(self):
        case = continuous_case()
        before, traffic_before, candidates_before = projected(case, 48)
        poisoned = deepcopy(case)
        for bar in poisoned["bars"][49:]:
            bar.update(contract={"future": True}, high="FUTURE_POISON")
        for state in poisoned["states"][49:]:
            state.update(state="FUTURE_POISON", episode_id={"future": True})
        self.assertEqual(projected(poisoned, 48), (before, traffic_before, candidates_before))
        self.assertEqual(traffic_before["boxes"][0]["censor_reason"], "active_right_edge")
        self.assertEqual(candidates_before["boxes"][0]["censor_reason"], "active_right_edge")
        _, traffic_at, candidates_at = projected(case, 49)
        self.assertEqual(traffic_at["boxes"][0]["censor_reason"], "contract_change")
        self.assertEqual(candidates_at["boxes"][0]["censor_reason"], "contract_change")

    def test_calendar_dense_and_svg_mark_internal_actual_contract_boundary(self):
        case = continuous_case()
        view, _, _ = projected(case, 59, history_limit=None)
        calendar = interactive_chart(view).to_dict()
        dense = interactive_trading_chart(view).to_dict()
        for spec in (calendar, dense):
            boundary = next(layer for layer in spec["vconcat"][0]["layer"]
                            if layer["mark"].get("strokeDash") == [3, 4])
            self.assertEqual(len(boundary["data"]["values"]), 1)
            self.assertEqual(boundary["data"]["values"][0]["contract"], "ESM4")
            self.assertEqual(boundary["data"]["values"][0]["available_at"],
                             case["bars"][49]["available_at"])
        self.assertEqual(dense["vconcat"][0]["layer"][-1]["data"]["values"][0]["bar_position"], 49)
        root = ET.fromstring(render_product_chart(view))
        ns = {"s": "http://www.w3.org/2000/svg"}
        boundaries = [g for g in root.findall("s:g", ns) if g.get("class") == "contract-boundary"]
        self.assertEqual(len(boundaries), 1)
        self.assertIn("ESM4", boundaries[0].find("s:title", ns).text)

    def test_roll_ended_snapshot_labels_old_anchor_without_carrying_diagnostics(self):
        case = continuous_case()
        view, traffic, _ = projected(case, 49, contract="ESM4", history_limit=None)
        self.assertEqual(view["states"][0]["contract"], "ESM4")
        self.assertEqual(view["states"][0]["anchor_contract"], "ESH4")
        facts = observation_summary(view, traffic)
        self.assertEqual(facts["contract"], "ESM4")
        self.assertEqual(facts["raw_anchor_contract"], "ESH4")
        self.assertEqual(facts["state"], "ended")
        spec = interactive_chart(view, show_candidates=True).to_dict()
        self.assertFalse(any(layer["mark"].get("strokeDash") == [4, 3]
                             for layer in spec["vconcat"][0]["layer"]))
        root = ET.fromstring(render_product_chart(view, show_candidates=True))
        self.assertFalse(any(g.get("class") == "raw-anchor" for g in root))

    def test_optional_contract_is_whitelisted_only_after_close(self):
        case = fixture()
        cutoff = case["bars"][0]["available_at"]
        self.assertNotIn("contract", closed_bars(case["bars"], cutoff)[0])
        case["bars"][0]["contract"] = "ESH4"
        case["bars"][1]["contract"] = {"future": True}
        visible = closed_bars(case["bars"], cutoff)
        self.assertEqual(visible[0]["contract"], "ESH4")
        self.assertNotIn("private_future_outcome", visible[0])
        with self.assertRaises(ValueError):
            closed_bars(case["bars"], case["bars"][1]["available_at"])

    def test_display_contract_tampering_is_rejected_by_frame_helpers(self):
        case = continuous_case()
        view, _, _ = projected(case, 57, history_limit=2)
        view["bars"][-1]["contract"] = "WRONG"
        cutoff = case["bars"][57]["available_at"]
        for helper in (build_traffic, build_candidates):
            with self.subTest(helper=helper.__name__), self.assertRaises(ValueError):
                helper([case], cutoff, view)

    def test_adjusted_price_labels_and_domain_flag_survive_filtering_only_in_continuous_mode(self):
        case = continuous_case()
        view, traffic, candidates = projected(case, 59, contract="ESM4", history_limit=2)
        self.assertEqual(view["price_mode"], "continuous")
        self.assertEqual(crop_view(view, 1)["price_mode"], "continuous")
        spec = interactive_chart(view).to_dict()
        y_titles = [layer["encoding"]["y"]["title"] for layer in spec["vconcat"][0]["layer"]
                    if layer.get("encoding", {}).get("y", {}).get("field") in ("low", "body_low")]
        self.assertEqual(y_titles, ["Скорректированная цена"] * 2)
        svg = render_product_chart(view)
        self.assertIn("скорректированные OHLC", svg)
        self.assertIn("Скорректированные OHLC", svg)
        decorated = render_traffic_chart(view, traffic, candidates=candidates)
        self.assertIn("скорректированные OHLC", decorated)
        self.assertIn("Скорректированные OHLC", decorated)
        raw = fixture()
        raw_view = compose_view([raw], raw["bars"][-1]["available_at"])
        self.assertNotIn("price_mode", raw_view)
        self.assertIn("исходные цены OHLC", render_product_chart(raw_view))

    def test_visible_roll_label_appears_on_first_new_close_with_separate_start_clock(self):
        case = continuous_case()
        before, _, _ = projected(case, 48, history_limit=None)
        at_roll, traffic, candidates = projected(case, 49, history_limit=None)
        self.assertEqual(before["contract_transitions"], [])
        for chart in (interactive_chart(before), interactive_trading_chart(before)):
            self.assertFalse(any(layer["mark"]["type"] == "text"
                                 for layer in chart.to_dict()["vconcat"][0]["layer"]))
        for chart in (interactive_chart(at_roll), interactive_trading_chart(at_roll)):
            layers = chart.to_dict()["vconcat"][0]["layer"]
            text = next(layer for layer in layers if layer["mark"]["type"] == "text")
            row = text["data"]["values"][0]
            self.assertEqual(row["transition_label"], "ESH4 → ESM4")
            self.assertEqual(row["prev_contract"], "ESH4")
            self.assertEqual(row["contract"], "ESM4")
            self.assertEqual(row["time_label"], case["bars"][49]["time"])
            self.assertEqual(row["available_at_label"], case["bars"][49]["available_at"])
            self.assertNotEqual(row["time_label"], row["available_at_label"])
            self.assertEqual(text["mark"]["align"], "right")
            self.assertIn("time_label", {item["field"] for item in text["encoding"]["tooltip"]})
            self.assertIn("available_at_label", {item["field"] for item in text["encoding"]["tooltip"]})
        for svg in (render_product_chart(at_roll),
                    render_traffic_chart(at_roll, traffic, candidates=candidates)):
            root = ET.fromstring(svg)
            ns = {"s": "http://www.w3.org/2000/svg"}
            labels = [item for item in root.iter("{http://www.w3.org/2000/svg}text")
                      if item.get("class") == "contract-transition-label"]
            self.assertEqual([item.text for item in labels], ["ESH4 → ESM4"])
            boundary = next(g for g in root.findall("s:g", ns) if g.get("class") == "contract-boundary")
            self.assertEqual(boundary.get("data-known-at"), case["bars"][49]["available_at"])
            title = boundary.find("s:title", ns).text
            self.assertIn(case["bars"][49]["time"], title)
            self.assertIn(case["bars"][49]["available_at"], title)

    def test_roll_label_keeps_real_boundary_at_view_start_and_never_moves_offscreen_roll(self):
        case = continuous_case()
        first, _, _ = projected(case, 49, contract="ESM4", history_limit=None)
        self.assertEqual([b["index"] for b in first["bars"]], [49])
        self.assertEqual([r["index"] for r in first["contract_transitions"]], [49])
        self.assertIn("ESH4 → ESM4", render_product_chart(first))
        later, _, _ = projected(case, 59, contract="ESM4", history_limit=2)
        self.assertEqual([b["index"] for b in later["bars"]], [58, 59])
        self.assertEqual(later["contract_transitions"], [])
        self.assertNotIn("contract-transition-label", render_product_chart(later))
        for chart in (interactive_chart(later), interactive_trading_chart(later)):
            self.assertFalse(any(layer["mark"]["type"] == "text"
                                 for layer in chart.to_dict()["vconcat"][0]["layer"]))

    def test_raw_mode_boundary_keeps_legacy_dashed_line_without_new_text_layer(self):
        case = continuous_case()
        case.pop("price_mode")
        view, _, _ = projected(case, 59, history_limit=None)
        self.assertNotIn("contract_transitions", view)
        layers = interactive_chart(view).to_dict()["vconcat"][0]["layer"]
        self.assertTrue(any(layer["mark"].get("strokeDash") == [3, 4] for layer in layers))
        self.assertFalse(any(layer["mark"]["type"] == "text" for layer in layers))
        self.assertNotIn("contract-transition-label", render_product_chart(view))

    def test_continuous_precision_fits_es_labels_and_keeps_source_values_exact(self):
        bars = [{"open": 6616.504563219847, "high": 6616.50647812345,
                 "low": 6616.5001234579, "close": 6616.504239481}]
        view = {"price_mode": "continuous", "bars": bars}
        unchanged = deepcopy(view)
        self.assertEqual(price_precision(view), 4)
        self.assertEqual(f"{bars[0]['open']:.{price_precision(view)}f}", "6616.5046")
        self.assertEqual(view, unchanged)
        # Raw-price label behaviour remains identical to the original chart.
        self.assertEqual(price_precision({"bars": bars}), 10)

    def test_continuous_tiny_fx_labels_keep_nine_decimals_instead_of_six(self):
        bars = [{"open": .00009126703478123, "high": .00009127803478123,
                 "low": .00009124003478123, "close": .00009126903478123}]
        view = {"price_mode": "continuous", "bars": bars}
        unchanged = deepcopy(view)
        self.assertEqual(price_precision(view), 9)
        self.assertEqual(f"{bars[0]['close']:.{price_precision(view)}f}", "0.000091269")
        self.assertEqual(view, unchanged)
        self.assertEqual(price_precision({"bars": bars}), 10)


if __name__ == "__main__":
    unittest.main()
