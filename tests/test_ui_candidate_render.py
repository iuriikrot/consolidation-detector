"""Candidate display starts at publication; synthetic controls never rescore CDF."""
from copy import deepcopy
import json
import unittest
from xml.etree import ElementTree as ET

import pandas as pd

from consolidation_detector.ui.candidates import build_candidates
from consolidation_detector.ui.chart import compose_view
from consolidation_detector.ui.traffic import build_traffic
from consolidation_detector.ui.traffic_chart import interactive_traffic_chart, render_traffic_chart
from tests.test_ui_fixtures import synthetic_case, trading_case

NS = {"s": "http://www.w3.org/2000/svg"}


def projected(sample, index, history_limit=None):
    cutoff = sample["bars"][index]["available_at"]
    view = compose_view([sample], cutoff, history_limit=history_limit)
    return view, build_traffic([sample], cutoff, view), build_candidates([sample], cutoff, view)


def groups(svg, label):
    return [item for item in ET.fromstring(svg).findall("s:g", NS)
            if item.attrib.get("class") == label]


def candidate_layers(spec):
    return [layer for layer in spec["vconcat"][0]["layer"]
            if layer.get("encoding", {}).get("y", {}).get("field") == "candidate_price"]


def marker_layers(spec):
    return [layer for layer in spec["vconcat"][0]["layer"]
            if layer.get("encoding", {}).get("x", {}).get("field") == "candidate_clock_x"]


class CandidateRenderTests(unittest.TestCase):
    def test_two_levels_and_square_appear_at_publication_not_historical_seed(self):
        sample = synthetic_case()
        before, before_traffic, before_candidates = projected(sample, 39)
        self.assertEqual(candidate_layers(interactive_traffic_chart(
            before, before_traffic, candidates=before_candidates).to_dict()), [])
        self.assertEqual(groups(render_traffic_chart(before, before_traffic,
                                                     candidates=before_candidates), "traffic-candidate-levels"), [])
        view, traffic, candidates = projected(sample, 40)
        spec = interactive_traffic_chart(view, traffic, candidates=candidates).to_dict()
        frame = candidate_layers(spec)[0]
        rows = frame["data"]["values"]
        row = rows[0]
        self.assertEqual(len(rows), 2)
        self.assertEqual([(r["candidate_bound"], r["candidate_price"]) for r in rows],
                         [("low", 99.), ("high", 101.)])
        self.assertEqual((row["candidate_left"], row["candidate_right"]), (40, 40))
        self.assertEqual((row["candidate_low"], row["candidate_high"]), (99., 101.))
        self.assertEqual(row["candidate_known_at"], sample["bars"][40]["available_at"])
        self.assertIsNone(row["first_confirmation_at"])
        self.assertEqual(frame["mark"]["type"], "rule")
        self.assertNotIn("fillOpacity", frame["mark"])
        self.assertNotIn("y2", frame["encoding"])
        self.assertEqual(frame["mark"]["strokeDash"], [3, 3])
        self.assertEqual(marker_layers(spec)[0]["mark"]["shape"], "square")
        self.assertEqual(marker_layers(spec)[0]["data"]["values"][0]["candidate_clock_x"], 40)
        svg = render_traffic_chart(view, traffic, candidates=candidates)
        group = groups(svg, "traffic-candidate-levels")[0]
        self.assertEqual(group.attrib["data-start-idx"], "40")
        lines = group.findall("s:line", NS)
        self.assertEqual(len(lines), 2)
        self.assertEqual(group.findall("s:rect", NS), [])
        for line in lines:
            self.assertEqual(line.attrib["y1"], line.attrib["y2"])
            self.assertEqual(line.attrib["x1"], line.attrib["x2"])
        self.assertEqual([line.attrib["data-price"] for line in lines], ["99.0", "101.0"])
        self.assertEqual(groups(svg, "traffic-candidate-clock")[0].attrib["data-index"], "40")
        self.assertNotIn("Первое подтверждение UTC:", group.find("s:title", NS).text)
        self.assertIn("Исторический диапазон до сигнала", group.find("s:title", NS).text)
        self.assertNotIn(sample["bars"][42]["available_at"], svg)

    def test_candidate_without_confirmation_remains_visible_and_gray_after_failure(self):
        sample = synthetic_case()
        for state in sample["states"][40:50]:
            state.update(state="forming", first_confirmation_at=None, phase_id=None, phase_known_at=None)
        sample["states"][50].update(state="ended", anchor_alive=False,
            first_confirmation_at=None, phase_id=None, phase_known_at=None)
        view, traffic, candidates = projected(sample, 50)
        self.assertEqual(traffic["boxes"], [])
        self.assertTrue(candidates["boxes"][0]["completed"])
        spec = interactive_traffic_chart(view, traffic, candidates=candidates).to_dict()
        frame = candidate_layers(spec)[0]
        self.assertEqual(frame["mark"]["color"], "#64748b")
        self.assertEqual(frame["mark"]["strokeDash"], [3, 3])
        self.assertEqual(frame["data"]["values"][0]["candidate_right"], 49)
        self.assertEqual(groups(render_traffic_chart(view, traffic, candidates=candidates), "traffic-phase-frame"), [])
        self.assertEqual(len(groups(render_traffic_chart(view, traffic, candidates=candidates),
                                    "traffic-candidate-levels")), 1)

    def test_neutral_candidate_does_not_change_maturity_cells_or_candles(self):
        view, traffic, candidates = projected(synthetic_case(), 48)
        untouched = deepcopy((view, traffic, candidates))
        before = interactive_traffic_chart(view, traffic).to_dict()
        after = interactive_traffic_chart(view, traffic, candidates=candidates).to_dict()
        self.assertEqual(before["data"], after["data"])
        self.assertEqual(before["vconcat"][0]["layer"][0], after["vconcat"][0]["layer"][0])
        self.assertEqual(before["vconcat"][1], after["vconcat"][1])
        before_svg = render_traffic_chart(view, traffic)
        after_svg = render_traffic_chart(view, traffic, candidates=candidates)
        self.assertEqual([ET.tostring(g) for g in groups(before_svg, "candle")],
                         [ET.tostring(g) for g in groups(after_svg, "candle")])
        self.assertEqual([ET.tostring(g) for g in groups(before_svg, "traffic-phase-frame")],
                         [ET.tostring(g) for g in groups(after_svg, "traffic-phase-frame")])
        self.assertEqual([ET.tostring(g) for g in groups(before_svg, "traffic-box-clock")],
                         [ET.tostring(g) for g in groups(after_svg, "traffic-box-clock")])
        green_layers = lambda spec: [layer for layer in spec["vconcat"][0]["layer"]
                                     if layer.get("encoding", {}).get("y", {}).get("field") == "phase_low"
                                     or layer["mark"].get("shape") == "diamond"]
        self.assertEqual(green_layers(before), green_layers(after))
        self.assertEqual(untouched, (view, traffic, candidates))
        layers = after["vconcat"][0]["layer"]
        candle_idx = next(i for i, layer in enumerate(layers)
                          if layer.get("encoding", {}).get("y", {}).get("field") == "low")
        self.assertLess(layers.index(candidate_layers(after)[0]), candle_idx)
        self.assertLess(layers.index(marker_layers(after)[0]), candle_idx)
        self.assertEqual(after["params"], before["params"])
        self.assertEqual(after["resolve"], before["resolve"])

    def test_cropped_old_anchor_is_clipped_without_price_expansion_or_new_marker(self):
        sample = synthetic_case()
        for state in sample["states"][40:]:
            if state["episode_id"] is not None:
                state.update(anchor_low=1., anchor_high=1000.)
        view, traffic, candidates = projected(sample, 47, history_limit=2)
        spec = interactive_traffic_chart(view, traffic, candidates=candidates).to_dict()
        row = candidate_layers(spec)[0]["data"]["values"][0]
        self.assertEqual((row["candidate_left"], row["candidate_right"]), (0, 1))
        self.assertEqual((row["candidate_low"], row["candidate_high"]), (1., 1000.))
        self.assertEqual(candidate_layers(spec)[0]["encoding"]["y"]["scale"]["domain"], [98.88, 101.12])
        self.assertEqual(marker_layers(spec), [])
        before = render_traffic_chart(view, traffic)
        after = render_traffic_chart(view, traffic, candidates=candidates)
        self.assertEqual([ET.tostring(g) for g in groups(before, "candle")],
                         [ET.tostring(g) for g in groups(after, "candle")])
        root = ET.fromstring(after)
        ids = [node.attrib["id"] for node in root.iter() if "id" in node.attrib]
        self.assertEqual(len(ids), len(set(ids)))
        self.assertEqual(len(root.findall("s:defs/s:clipPath", NS)), 1)
        self.assertEqual(groups(after, "traffic-candidate-levels")[0].attrib["clip-path"],
                         "url(#cdf-traffic-phase-plot)")
        self.assertEqual(groups(after, "traffic-candidate-clock"), [])

    def test_publication_marker_uses_candle_high_when_old_anchor_is_outside_view(self):
        sample = synthetic_case()
        for state in sample["states"][40:]:
            if state["episode_id"] is not None:
                state.update(anchor_high=1000.)
        view, traffic, candidates = projected(sample, 40)
        spec = interactive_traffic_chart(view, traffic, candidates=candidates).to_dict()
        self.assertEqual(marker_layers(spec)[0]["data"]["values"][0]["marker_price"], 101.)
        svg = render_traffic_chart(view, traffic, candidates=candidates)
        square = groups(svg, "traffic-candidate-clock")[0].find("s:rect", NS)
        self.assertGreater(float(square.attrib["y"]), 30)
        self.assertLess(float(square.attrib["y"]), 412)

    def test_calendar_dense_and_svg_coordinates_share_true_publication(self):
        sample = trading_case()
        view, traffic, candidates = projected(sample, 43)
        dense = interactive_traffic_chart(view, traffic, candidates=candidates).to_dict()
        calendar = interactive_traffic_chart(view, traffic, calendar_axis=True, candidates=candidates).to_dict()
        dense_row = candidate_layers(dense)[0]["data"]["values"][0]
        calendar_row = candidate_layers(calendar)[0]["data"]["values"][0]
        known = sample["bars"][40]["available_at"]
        self.assertEqual(dense_row["candidate_known_at"], known)
        self.assertEqual(calendar_row["candidate_known_at"], known)
        self.assertEqual(pd.Timestamp(calendar_row["candidate_left"]),
                         pd.Timestamp(known))
        self.assertEqual(candidate_layers(dense)[0]["encoding"]["x"]["axis"],
                         dense["vconcat"][0]["layer"][3]["encoding"]["x"]["axis"])
        self.assertEqual(candidate_layers(calendar)[0]["encoding"]["x"]["type"], "temporal")
        bound_tooltips = [item for item in candidate_layers(calendar)[0]["encoding"]["tooltip"]
                          if item["field"] in ("candidate_low", "candidate_high")]
        self.assertEqual([item["format"] for item in bound_tooltips], [".8f", ".8f"])
        self.assertEqual(marker_layers(calendar)[0]["data"]["values"][0]["candidate_clock_x"], known)
        svg = render_traffic_chart(view, traffic, candidates=candidates)
        level_group = groups(svg, "traffic-candidate-levels")[0]
        lines = level_group.findall("s:line", NS)
        step = 1086 / len(view["bars"])
        self.assertEqual(len(lines), 2)
        self.assertEqual(level_group.findall("s:rect", NS), [])
        for line, dense_level, calendar_level in zip(lines, candidate_layers(dense)[0]["data"]["values"],
                                                    candidate_layers(calendar)[0]["data"]["values"]):
            self.assertAlmostEqual(float(line.attrib["x1"]),
                                   90 + (dense_level["candidate_left"] + .5) * step, places=2)
            self.assertAlmostEqual(float(line.attrib["x2"]),
                                   90 + (dense_level["candidate_right"] + .5) * step, places=2)
            self.assertEqual(line.attrib["y1"], line.attrib["y2"])
            self.assertEqual(float(line.attrib["data-price"]), dense_level["candidate_price"])
            self.assertEqual(dense_level["candidate_price"], calendar_level["candidate_price"])

    def test_future_poison_cannot_add_confirmation_or_rewrite_rendered_prefix(self):
        sample = synthetic_case()
        view, traffic, candidates = projected(sample, 41)
        expected = interactive_traffic_chart(view, traffic, candidates=candidates).to_dict()
        expected_svg = render_traffic_chart(view, traffic, candidates=candidates)
        poisoned = deepcopy(sample)
        for bar in poisoned["bars"][42:]:
            bar.update(open="FUTURE_POISON", high="FUTURE_POISON", low="FUTURE_POISON", close="FUTURE_POISON")
        for state in poisoned["states"][42:]:
            state.update(state="FUTURE_POISON", candidate_known_at={"future": True},
                         first_confirmation_at={"future": True}, anchor_high="FUTURE_POISON")
        actual_view, actual_traffic, actual_candidates = projected(poisoned, 41)
        actual = interactive_traffic_chart(actual_view, actual_traffic, candidates=actual_candidates).to_dict()
        self.assertEqual(expected, actual)
        self.assertEqual(expected_svg, render_traffic_chart(actual_view, actual_traffic, candidates=actual_candidates))
        self.assertNotIn("PRIVATE", json.dumps(actual))

    def test_seed_tooltip_explains_historical_bounds_and_optional_window_details(self):
        sample = synthetic_case()
        view, traffic, candidates = projected(sample, 41)
        spec = interactive_traffic_chart(view, traffic, candidates=candidates).to_dict()
        row = candidate_layers(spec)[0]["data"]["values"][0]
        self.assertEqual(row["candidate_label"], "Исторический диапазон до сигнала")
        self.assertEqual((row["candidate_low"], row["candidate_high"]), (99., 101.))
        self.assertEqual(row["anchor_lookback"], 20)
        self.assertEqual(row["seed_start_available_at"], sample["bars"][20]["available_at"])
        self.assertEqual(row["seed_end_available_at"], sample["bars"][39]["available_at"])
        self.assertLess(pd.Timestamp(row["seed_end_available_at"]), pd.Timestamp(row["candidate_known_at"]))
        title = groups(render_traffic_chart(view, traffic, candidates=candidates),
                       "traffic-candidate-levels")[0].find("s:title", NS).text
        self.assertIn("Исторический диапазон до сигнала", title)
        self.assertIn("Нижняя граница: 99.0", title)
        self.assertIn("Верхняя граница: 101.0", title)
        self.assertIn("Свечей в историческом окне: 20", title)
        self.assertIn(sample["bars"][20]["available_at"], title)
        legacy = deepcopy(candidates)
        for item in legacy["boxes"] + legacy["markers"]:
            for field in ("anchor_lookback", "seed_start_available_at", "seed_end_available_at"):
                item.pop(field, None)
        old_spec = interactive_traffic_chart(view, traffic, candidates=legacy).to_dict()
        self.assertIsNone(candidate_layers(old_spec)[0]["data"]["values"][0]["anchor_lookback"])
        old_title = groups(render_traffic_chart(view, traffic, candidates=legacy),
                           "traffic-candidate-levels")[0].find("s:title", NS).text
        self.assertNotIn("Свечей в историческом окне", old_title)

    def test_horizontal_levels_keep_original_prices_as_later_candles_change(self):
        sample = synthetic_case()
        early_view, early_traffic, early_candidates = projected(sample, 41)
        early = interactive_traffic_chart(early_view, early_traffic, candidates=early_candidates).to_dict()
        for bar in sample["bars"][42:46]:
            bar["high"] = 105.
        later_view, later_traffic, later_candidates = projected(sample, 45)
        later = interactive_traffic_chart(later_view, later_traffic, candidates=later_candidates).to_dict()
        for spec in (early, later):
            layer = candidate_layers(spec)[0]
            self.assertEqual([r["candidate_price"] for r in layer["data"]["values"]], [99., 101.])
            self.assertEqual(layer["mark"]["type"], "rule")
            self.assertNotIn("y2", layer["encoding"])
        self.assertEqual(candidate_layers(early)[0]["data"]["values"][0]["candidate_right"], 41)
        self.assertEqual(candidate_layers(later)[0]["data"]["values"][0]["candidate_right"], 45)

    def test_calculation_gap_has_separate_level_segments_without_a_bridge(self):
        sample = synthetic_case()
        sample["coverage"]["calculated_ranges"] = [
            {"start_idx": 40, "end_idx": 44}, {"start_idx": 46, "end_idx": 83}]
        view, traffic, candidates = projected(sample, 48)
        layer = candidate_layers(interactive_traffic_chart(view, traffic, candidates=candidates).to_dict())[0]
        self.assertEqual([(r["candidate_left"], r["candidate_right"], r["candidate_price"])
                          for r in layer["data"]["values"]],
                         [(40, 44, 99.), (40, 44, 101.), (46, 48, 99.), (46, 48, 101.)])
        svg = render_traffic_chart(view, traffic, candidates=candidates)
        segments = groups(svg, "traffic-candidate-levels")
        self.assertEqual([(g.attrib["data-start-idx"], g.attrib["data-end-idx"]) for g in segments],
                         [("40", "44"), ("46", "48")])
        for group in segments:
            self.assertEqual(len(group.findall("s:line", NS)), 2)
            self.assertEqual(group.findall("s:rect", NS), [])


if __name__ == "__main__":
    unittest.main()
