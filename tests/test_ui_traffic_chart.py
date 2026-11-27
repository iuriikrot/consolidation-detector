"""Display integration checks over causal synthetic CDF projections."""

from copy import deepcopy
import json
import unittest
from xml.etree import ElementTree as ET

import altair as alt

from consolidation_detector.ui.chart import compose_view, render_product_chart
from consolidation_detector.ui.traffic import build_traffic, COLORS
from consolidation_detector.ui.traffic_chart import (
    interactive_traffic_chart, render_traffic_chart, render_traffic_timeline,
)
from tests.test_ui_fixtures import synthetic_case
from tests.test_ui_trading_chart import case as fx_case


NS = {"s": "http://www.w3.org/2000/svg"}


def projected(sample, index, *, history_limit=None):
    cutoff = sample["bars"][index]["available_at"]
    view = compose_view([sample], cutoff, history_limit=history_limit)
    return view, build_traffic([sample], cutoff, view)


def groups(svg, class_name):
    return [item for item in ET.fromstring(svg).findall("s:g", NS)
            if class_name in item.attrib.get("class", "").split()]


class TrafficChartTests(unittest.TestCase):
    def test_per_close_stages_do_not_repaint_and_candles_keep_original_colors(self):
        sample = synthetic_case()
        view, traffic = projected(sample, 49)
        untouched_view, untouched_traffic = deepcopy(view), deepcopy(traffic)
        spec = interactive_traffic_chart(view, traffic).to_dict()
        confirmed = spec["vconcat"][0]["layer"][0]
        self.assertNotIn("color", confirmed["mark"])
        self.assertEqual([row["maturity_stage"] for row in confirmed["data"]["values"]],
                         ["red", "yellow", "green", "green", "green", "green", "green", "green"])
        self.assertEqual([row["phase_age"] for row in confirmed["data"]["values"]], list(range(1, 9)))
        rows = spec["data"]["values"]
        self.assertEqual(rows[42]["state_color"], COLORS["red"])
        self.assertEqual(rows[43]["state_color"], COLORS["yellow"])
        self.assertEqual(rows[44]["state_color"], COLORS["green"])
        self.assertIsNone(rows[41]["maturity_stage"])
        for layer in spec["vconcat"][0]["layer"][1:3]:
            color = layer["encoding"]["color"]
            self.assertEqual(color["condition"]["value"], "#334155")
            self.assertEqual(color["value"], "#9f1239")
        self.assertEqual(view, untouched_view)
        self.assertEqual(traffic, untouched_traffic)
        self.assertNotIn("PRIVATE", json.dumps(spec))

    def test_first_green_close_creates_dashed_box_and_observed_stop_makes_solid(self):
        sample = synthetic_case()
        two, two_traffic = projected(sample, 43)
        self.assertEqual(two_traffic["boxes"], [])
        self.assertEqual(groups(render_traffic_chart(two, two_traffic), "traffic-phase-frame"), [])
        three, three_traffic = projected(sample, 44)
        spec = interactive_traffic_chart(three, three_traffic).to_dict()
        layer = spec["vconcat"][0]["layer"][-1]
        self.assertEqual(layer["mark"]["strokeDash"], [5, 3])
        row = layer["data"]["values"][0]
        self.assertEqual((row["box_left"], row["box_right"]), (41.54, 44.46))
        self.assertIsNone(row["ended_known_at"])
        active = groups(render_traffic_chart(three, three_traffic), "traffic-phase-frame")[0]
        self.assertEqual(active.find("s:rect", NS).attrib["stroke-dasharray"], "5 3")
        closed, closed_traffic = projected(sample, 50)
        layer = interactive_traffic_chart(closed, closed_traffic).to_dict()["vconcat"][0]["layer"][-1]
        self.assertNotIn("strokeDash", layer["mark"])
        row = layer["data"]["values"][0]
        self.assertEqual(row["last_confirmation_utc"], sample["bars"][49]["available_at"])
        self.assertEqual(row["ended_known_at"], sample["bars"][50]["available_at"])
        self.assertEqual(row["box_right"], 49.46)
        solid = groups(render_traffic_chart(closed, closed_traffic), "traffic-phase-frame")[0]
        self.assertNotIn("stroke-dasharray", solid.find("s:rect", NS).attrib)
        self.assertEqual(solid.attrib["data-end-idx"], "49")

    def test_three_close_phase_keeps_early_colors_and_its_completed_box(self):
        sample = synthetic_case()
        # The second original phase starts at 65; close it after three confirmations.
        sample["states"][68] = {**deepcopy(sample["states"][70]), "idx": 68,
                                "available_at": sample["bars"][68]["available_at"]}
        view, traffic = projected(sample, 68)
        view["bars"], view["states"], view["coverage"] = [items[-4:] for items in
            (view["bars"], view["states"], view["coverage"])]
        view["phases"] = [phase for phase in view["phases"] if phase["start_idx"] == 65]
        traffic = build_traffic([sample], sample["bars"][68]["available_at"], view)
        self.assertEqual([item["maturity_stage"] for item in traffic["rows"]], ["red", "yellow", "green", None])
        self.assertEqual(len(traffic["boxes"]), 1)
        self.assertTrue(traffic["phases"][0]["completed"])
        self.assertEqual(traffic["boxes"][0]["box_known_at"], sample["bars"][67]["available_at"])
        spec = interactive_traffic_chart(view, traffic).to_dict()
        self.assertTrue(any("stroke" in layer["encoding"] for layer in spec["vconcat"][0]["layer"]))
        self.assertEqual(len(groups(render_traffic_chart(view, traffic), "traffic-phase-frame")), 1)
        timeline = render_traffic_timeline(view, traffic)
        self.assertEqual([group.find("s:rect", NS).attrib["fill"] for group in groups(timeline, "state-cell")],
                         [COLORS["red"], COLORS["yellow"], COLORS["green"], "#eef2f6"])

    def test_cropped_phase_uses_full_age_and_full_known_close_bounds(self):
        sample = synthetic_case()
        sample["bars"][42].update(high=103., low=97., close=100.1)
        view, traffic = projected(sample, 47, history_limit=2)
        self.assertEqual([item["phase_age"] for item in traffic["rows"]], [5, 6])
        spec = interactive_traffic_chart(view, traffic).to_dict()
        box = spec["vconcat"][0]["layer"][-1]["data"]["values"][0]
        self.assertEqual((box["phase_low"], box["phase_high"]), (100.1, 100.2))
        self.assertEqual((box["ohlc_low"], box["ohlc_high"]), (97., 103.))
        self.assertEqual((box["box_left"], box["box_right"]), (-.46, 1.46))
        self.assertEqual(box["phase_start_utc"], sample["bars"][42]["available_at"])
        self.assertEqual([item["maturity_stage"] for item in spec["data"]["values"]], ["green", "green"])
        svg = ET.fromstring(render_traffic_chart(view, traffic))
        self.assertIsNotNone(svg.find("s:defs/s:clipPath", NS))
        frame = next(item for item in svg.findall("s:g", NS) if item.attrib.get("class") == "traffic-phase-frame")
        self.assertEqual(frame.attrib["clip-path"], "url(#cdf-traffic-phase-plot)")

    def test_calendar_and_dense_use_same_real_clocks_prices_and_frames(self):
        sample = fx_case()
        view, traffic = projected(sample, 48)
        dense = interactive_traffic_chart(view, traffic).to_dict()
        calendar = interactive_traffic_chart(view, traffic, calendar_axis=True).to_dict()
        left = dense["vconcat"][0]["layer"][-1]
        right = calendar["vconcat"][0]["layer"][-1]
        self.assertEqual(left["encoding"]["x"]["type"], "quantitative")
        self.assertEqual(right["encoding"]["x"]["type"], "temporal")
        self.assertEqual(left["encoding"]["x"]["scale"]["domain"], [-.5, 48.5])
        self.assertEqual(right["encoding"]["x"]["scale"]["type"], "utc")
        self.assertEqual(left["encoding"]["x"]["axis"], dense["vconcat"][0]["layer"][1]["encoding"]["x"]["axis"])
        self.assertEqual(right["encoding"]["x"]["axis"], calendar["vconcat"][0]["layer"][1]["encoding"]["x"]["axis"])
        self.assertEqual(right["encoding"]["y"]["title"], "Исходная цена")
        self.assertEqual(right["encoding"]["y"]["axis"]["format"], ".8f")
        self.assertEqual(left["data"]["values"][0]["phase_start_utc"], right["data"]["values"][0]["phase_start_utc"])
        dense_rows, calendar_rows = dense["data"]["values"], calendar["data"]["values"]
        self.assertEqual([{key: value for key, value in row.items() if key != "bar_position"} for row in dense_rows], calendar_rows)
        self.assertEqual(dense_rows[-1]["close"], .00009127)
        self.assertEqual(dense["vconcat"][0]["layer"][1]["encoding"]["tooltip"][5]["format"], ".8f")
        self.assertEqual(dense["params"][0]["bind"], "scales")

    def test_exact_prefix_and_future_poison_leave_svg_and_specs_identical(self):
        sample = synthetic_case()
        view, traffic = projected(sample, 46)
        expected = interactive_traffic_chart(view, traffic).to_dict()
        expected_svg = render_traffic_chart(view, traffic)
        changed = deepcopy(sample)
        for bar in changed["bars"][47:]:
            bar.update(open="FUTURE_POISON", high="FUTURE_POISON", low="FUTURE_POISON", close="FUTURE_POISON")
        for state in changed["states"][47:]:
            state.update(state="FUTURE_POISON", phase_id={"future": True})
        actual_view, actual_traffic = projected(changed, 46)
        self.assertEqual(interactive_traffic_chart(actual_view, actual_traffic).to_dict(), expected)
        self.assertEqual(render_traffic_chart(actual_view, actual_traffic), expected_svg)
        self.assertNotIn(sample["bars"][47]["available_at"], expected_svg)

    def test_svg_preserves_wicks_bodies_true_utc_and_optional_anchors(self):
        sample = fx_case()
        view, traffic = projected(sample, 48)
        before = render_product_chart(view)
        after = render_traffic_chart(view, traffic)
        self.assertEqual([ET.tostring(item) for item in groups(before, "candle")],
                         [ET.tostring(item) for item in groups(after, "candle")])
        self.assertIn("C 9.127e-05", after)
        self.assertEqual(groups(after, "raw-anchor"), [])
        self.assertTrue(groups(render_traffic_chart(view, traffic, show_candidates=True), "raw-anchor"))
        self.assertEqual(groups(after, "confirmed-phase"), [])
        cells = groups(after, "traffic-confirmation")
        self.assertEqual([item.attrib["data-age"] for item in cells], [str(i) for i in range(1, 8)])
        self.assertEqual(cells[0].find("s:rect", NS).attrib["fill"], COLORS["red"])
        self.assertIn(sample["bars"][42]["available_at"], cells[0].find("s:title", NS).text)

    def test_interrupted_observation_is_not_described_as_an_active_phase(self):
        sample = synthetic_case()
        view, traffic = projected(sample, 49)
        traffic["boxes"][0]["censor_reason"] = "case_boundary"
        spec = interactive_traffic_chart(view, traffic).to_dict()
        row = spec["vconcat"][0]["layer"][-1]["data"]["values"][0]
        self.assertEqual(row["box_status"], "Окончание фазы неизвестно: наблюдение прервано")
        self.assertIn(row["box_status"], render_traffic_chart(view, traffic))

    def test_non_green_box_is_defensively_ignored(self):
        view, traffic = projected(synthetic_case(), 46)
        traffic["boxes"][0].update(stage="yellow", color=COLORS["yellow"])
        self.assertEqual(groups(render_traffic_chart(view, traffic), "traffic-phase-frame"), [])
        spec = interactive_traffic_chart(view, traffic).to_dict()
        self.assertFalse(any("stroke" in layer["encoding"] for layer in spec["vconcat"][0]["layer"]))

    def test_singleton_red_is_visible_but_never_boxed(self):
        view, traffic = projected(synthetic_case(), 42, history_limit=1)
        spec = interactive_traffic_chart(view, traffic, calendar_axis=True).to_dict()
        self.assertEqual(spec["data"]["values"][0]["phase_age"], 1)
        self.assertEqual(len(groups(render_traffic_chart(view, traffic), "traffic-confirmation")), 1)
        self.assertEqual(groups(render_traffic_chart(view, traffic), "traffic-phase-frame"), [])

    def test_more_than_5000_rows_remain_inline_without_global_transformer_changes(self):
        sample = synthetic_case(count=5001)
        view, traffic = projected(sample, 5000)
        settings = (alt.data_transformers.active, deepcopy(alt.data_transformers.options))
        spec = interactive_traffic_chart(view, traffic).to_dict()
        self.assertEqual(len(spec["data"]["values"]), 5001)
        self.assertNotIn("datasets", spec)
        self.assertEqual((alt.data_transformers.active, alt.data_transformers.options), settings)

    def test_misaligned_traffic_is_rejected_before_drawing(self):
        view, traffic = projected(synthetic_case(), 46)
        traffic["rows"][0]["index"] += 1
        for renderer in (interactive_traffic_chart, render_traffic_chart, render_traffic_timeline):
            with self.assertRaisesRegex(ValueError, "Координаты"):
                renderer(view, traffic)


if __name__ == "__main__":
    unittest.main()
