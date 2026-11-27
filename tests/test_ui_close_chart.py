"""Close-line rendering changes price glyphs, never detector facts or clocks."""

from copy import deepcopy
import unittest
from xml.etree import ElementTree as ET

from consolidation_detector.ui.candidates import build_candidates
from consolidation_detector.ui.chart import compose_view
from consolidation_detector.ui.traffic import build_traffic
from consolidation_detector.ui.traffic_chart import interactive_traffic_chart, render_traffic_chart
from tests.test_continuous_ui import continuous_case
from tests.test_ui_fixtures import synthetic_case, trading_case


NS = {"s": "http://www.w3.org/2000/svg"}


def project(case, index, **kwargs):
    cutoff = case["bars"][index]["available_at"]
    view = compose_view([case], cutoff, **kwargs)
    return view, build_traffic([case], cutoff, view)


def line_layer(spec):
    return next(layer for layer in spec["vconcat"][0]["layer"]
                if layer.get("encoding", {}).get("y", {}).get("field") == "close")


def frame_rows(spec):
    return [row for layer in spec["vconcat"][0]["layer"]
            if layer.get("encoding", {}).get("y", {}).get("field") == "phase_low"
            for row in layer["data"]["values"]]


class CloseChartTests(unittest.TestCase):
    def test_chart_type_is_strict_and_default_is_explicit_candles(self):
        view, traffic = project(synthetic_case(), 48)
        self.assertEqual(interactive_traffic_chart(view, traffic).to_dict(),
                         interactive_traffic_chart(view, traffic, chart_type="candles").to_dict())
        self.assertEqual(render_traffic_chart(view, traffic),
                         render_traffic_chart(view, traffic, chart_type="candles"))
        for invalid in (None, "", "close", "LINE", "bars", 1, True, {}):
            for renderer in (interactive_traffic_chart, render_traffic_chart):
                with self.subTest(value=invalid, renderer=renderer.__name__), self.assertRaises(ValueError):
                    renderer(view, traffic, chart_type=invalid)

    def test_close_values_use_exact_publication_coordinates_and_straight_segments(self):
        case = synthetic_case()
        for i, bar in enumerate(case["bars"]):
            bar["close"] = 100.1 + (i % 3) * .1
        view, traffic = project(case, 48)
        candle = interactive_traffic_chart(view, traffic).to_dict()
        for calendar in (False, True):
            spec = interactive_traffic_chart(view, traffic, chart_type="line", calendar_axis=calendar).to_dict()
            layer = line_layer(spec)
            self.assertEqual(layer["mark"]["type"], "line")
            self.assertEqual(layer["mark"]["interpolate"], "linear")
            self.assertTrue(layer["mark"]["point"])
            self.assertEqual(layer["encoding"]["y"]["field"], "close")
            self.assertEqual(layer["encoding"]["x"]["field"], "available_at" if calendar else "bar_position")
            self.assertFalse(any(item.get("encoding", {}).get("y", {}).get("field") in ("low", "body_low")
                                 for item in spec["vconcat"][0]["layer"]))
            self.assertEqual([row["close"] for row in spec["data"]["values"]], [bar["close"] for bar in view["bars"]])
            self.assertEqual([row["available_at"] for row in spec["data"]["values"]],
                             [bar["available_at"] for bar in view["bars"]])
            if not calendar:
                self.assertEqual([row["bar_position"] for row in spec["data"]["values"]], list(range(49)))
                cleaned = [{key: value for key, value in row.items() if key not in ("close_segment", "close_order")}
                           for row in spec["data"]["values"]]
                self.assertEqual(cleaned, candle["data"]["values"])

    def test_no_connections_across_time_gaps_or_actual_contract_roll(self):
        view, traffic = project(trading_case(), 48)
        spec = interactive_traffic_chart(view, traffic, chart_type="line").to_dict()
        segments = [row["close_segment"] for row in spec["data"]["values"]]
        self.assertEqual((segments[40], segments[41], segments[43], segments[44]), (0, 1, 1, 2))
        svg = ET.fromstring(render_traffic_chart(view, traffic, chart_type="line"))
        runs = [g for g in svg.findall("s:g", NS) if g.get("class") == "close-segment"]
        self.assertEqual(len(runs), 3)
        roll, traffic = project(continuous_case(), 59)
        rows = interactive_traffic_chart(roll, traffic, chart_type="line").to_dict()["data"]["values"]
        self.assertNotEqual(rows[48]["close_segment"], rows[49]["close_segment"])
        self.assertEqual(rows[49]["close_segment"], rows[59]["close_segment"])
        svg = render_traffic_chart(roll, traffic, chart_type="line")
        self.assertIn("contract-boundary", svg)
        self.assertIn("ESH4 → ESM4", svg)

    def test_source_and_calculation_gaps_split_without_removing_price_points(self):
        view, traffic = project(synthetic_case(), 48)
        view["coverage"][45] = "not_calculated"
        view["bars"][47]["source_index"] += 5
        rows = interactive_traffic_chart(view, traffic, chart_type="line").to_dict()["data"]["values"]
        self.assertNotEqual(rows[44]["close_segment"], rows[45]["close_segment"])
        self.assertNotEqual(rows[45]["close_segment"], rows[46]["close_segment"])
        self.assertNotEqual(rows[46]["close_segment"], rows[47]["close_segment"])
        self.assertEqual(len(rows), len(view["bars"]))

    def test_close_scale_ignores_hidden_wicks_but_includes_explicit_debug_levels(self):
        case = synthetic_case()
        case["bars"][10].update(high=1000000., low=1.)
        for state in case["states"][40:]:
            if state["episode_id"] is not None:
                state.update(anchor_low=1., anchor_high=1000.)
        view, traffic = project(case, 48)
        plain = interactive_traffic_chart(view, traffic, chart_type="line").to_dict()
        domain = line_layer(plain)["encoding"]["y"]["scale"]["domain"]
        self.assertGreater(domain[0], 99.)
        self.assertLess(domain[1], 102.)
        candidates = build_candidates([case], case["bars"][48]["available_at"], view)
        debug = interactive_traffic_chart(view, traffic, chart_type="line", candidates=candidates).to_dict()
        levels = line_layer(debug)["encoding"]["y"]["scale"]["domain"]
        self.assertLess(levels[0], 1.)
        self.assertGreater(levels[1], 1000.)
        self.assertLess(levels[1], 100000.)
        anchor = interactive_traffic_chart(view, traffic, chart_type="line", show_candidates=True).to_dict()
        self.assertEqual(line_layer(anchor)["encoding"]["y"]["scale"]["domain"], levels)

    def test_svg_close_points_frames_and_state_clocks_match_without_input_mutation(self):
        case = synthetic_case()
        case["bars"][42]["close"] = 100.1
        view, traffic = project(case, 48)
        saved = deepcopy((view, traffic))
        candles = interactive_traffic_chart(view, traffic).to_dict()
        line = interactive_traffic_chart(view, traffic, chart_type="line").to_dict()
        self.assertEqual(frame_rows(candles), frame_rows(line))
        self.assertEqual(candles["vconcat"][1], line["vconcat"][1])
        before = ET.fromstring(render_traffic_chart(view, traffic))
        after = ET.fromstring(render_traffic_chart(view, traffic, chart_type="line"))
        self.assertFalse(any(g.get("class") == "candle" for g in after.findall("s:g", NS)))
        points = [g for g in after.iter("{http://www.w3.org/2000/svg}g") if g.get("class") == "close-point"]
        self.assertEqual(len(points), len(view["bars"]))
        for position, (point, bar) in enumerate(zip(points, view["bars"])):
            self.assertEqual(point.get("data-known-at"), bar["available_at"])
            self.assertEqual(float(point.get("data-close")), bar["close"])
            self.assertAlmostEqual(float(point.find("s:circle", NS).get("cx")),
                                   90 + (position + .5) * 1086 / len(points), places=2)
        for label in ("traffic-phase-frame", "traffic-box-clock", "traffic-confirmation"):
            a = [g for g in before.findall("s:g", NS) if g.get("class", "").split()[0] == label]
            b = [g for g in after.findall("s:g", NS) if g.get("class", "").split()[0] == label]
            self.assertEqual([g.attrib for g in a], [g.attrib for g in b])
        self.assertEqual((view, traffic), saved)

    def test_singleton_line_has_one_point_without_an_invented_segment(self):
        view, traffic = project(synthetic_case(), 42, history_limit=1)
        root = ET.fromstring(render_traffic_chart(view, traffic, chart_type="line"))
        self.assertEqual(len(list(root.iter("{http://www.w3.org/2000/svg}circle"))), 1)
        self.assertEqual(list(root.iter("{http://www.w3.org/2000/svg}polyline")), [])
        spec = interactive_traffic_chart(view, traffic, chart_type="line", calendar_axis=True).to_dict()
        self.assertEqual(len(spec["data"]["values"]), 1)
        self.assertEqual(line_layer(spec)["mark"]["interpolate"], "linear")


if __name__ == "__main__":
    unittest.main()
