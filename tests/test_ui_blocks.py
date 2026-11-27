"""Complete-block causal display, clocks, source coordinates and one-frame UI."""

from copy import deepcopy
from datetime import datetime, timedelta, timezone
import unittest
from unittest.mock import patch
from xml.etree import ElementTree as ET

import pandas as pd

from consolidation_detector.core.blocks import assemble_blocks
from consolidation_detector.ui.blocks import build_blocks
from consolidation_detector.ui.block_chart import interactive_block_chart, render_block_chart
from consolidation_detector.ui.chart import compose_view
from consolidation_detector.ui.traffic import build_traffic
from consolidation_detector.ui.traffic_chart import interactive_traffic_chart, render_traffic_chart
from tests.test_ui_fixtures import synthetic_case
from tests.test_continuous_ui import continuous_case


NS = {"s": "http://www.w3.org/2000/svg"}


def sample_case(*, breakout=52, **kwargs):
    case = synthetic_case(**kwargs)
    for i, bar in enumerate(case["bars"]):
        bar.update(open=100., high=101., low=99., close=100.4 if i % 2 == 0 else 99.6)
        case["states"][i]["witness_start_idx"] = i - 7 if case["states"][i]["state"] == "consolidating" else None
    if breakout is not None:
        case["bars"][breakout]["high"] = 102.
    return case


def project(case, index, *, cases=None, **kwargs):
    cases = cases or [case]
    cutoff = case["bars"][index]["available_at"]
    view = compose_view(cases, cutoff, **kwargs)
    return view, build_traffic(cases, cutoff, view), build_blocks(cases, cutoff, view)


def groups(svg, label):
    return [g for g in ET.fromstring(svg).findall("s:g", NS) if g.get("class") == label]


def full_frames(spec):
    return [layer for layer in spec["vconcat"][0]["layer"]
            if layer.get("encoding", {}).get("y", {}).get("field") == "block_low"]


class FullBlockUITests(unittest.TestCase):
    def test_historical_start_is_visible_only_on_actual_discovery(self):
        case = sample_case()
        _, _, before = project(case, 41)
        self.assertEqual(before["boxes"], [])
        view, _, blocks = project(case, 42)
        box = blocks["boxes"][0]
        self.assertEqual((box["true_start_idx"], box["detected_idx"], box["true_end_idx"]), (35, 42, 42))
        self.assertEqual(box["start_time"], case["bars"][35]["time"])
        self.assertEqual(box["start_available_at"], case["bars"][35]["available_at"])
        self.assertEqual(box["detected_at"], case["bars"][42]["available_at"])
        self.assertEqual(box["status"], "active")
        self.assertIsNone(box["end_known_at"])
        self.assertEqual([m["index"] for m in blocks["markers"]], [42])
        self.assertEqual(blocks["markers"][0]["marker_price"], view["bars"][42]["high"])
        self.assertEqual(box["formation_closes"], 7)

    def test_prefix_excludes_future_endpoint_prices_and_outcomes(self):
        case = sample_case()
        early = project(case, 51)
        self.assertEqual(early[2]["boxes"][0]["status"], "active")
        self.assertIsNone(early[2]["boxes"][0]["end_known_at"])
        poisoned = deepcopy(case)
        for bar in poisoned["bars"][52:]:
            bar.update(open="FUTURE_POISON", high="FUTURE_POISON", low="FUTURE_POISON", close="FUTURE_POISON")
        for state in poisoned["states"][52:]:
            state.update(state="FUTURE_POISON", candidate_known_at={"future": True})
        self.assertEqual(project(poisoned, 51), early)
        truncated = deepcopy(case)
        truncated["bars"] = truncated["bars"][:52]
        truncated["states"] = truncated["states"][:52]
        self.assertEqual(project(truncated, 51)[2], early[2])

    def test_fixed_wick_bounds_and_end_clock_are_distinct_from_last_included_close(self):
        case = sample_case()
        view, traffic, blocks = project(case, 52)
        box = blocks["boxes"][0]
        self.assertEqual((box["start_idx"], box["end_idx"], box["updated_idx"]), (35, 51, 52))
        self.assertEqual((box["low"], box["high"]), (99., 101.))
        self.assertEqual((box["reference_low"], box["reference_high"]), (99., 101.))
        self.assertEqual(box["end_available_at"], case["bars"][51]["available_at"])
        self.assertEqual(box["end_known_at"], case["bars"][52]["available_at"])
        self.assertEqual(box["status"], "accepted")
        self.assertEqual(box["observed_bars"], 17)
        self.assertEqual(box["bridge_closes"], 2)
        frame = full_frames(interactive_block_chart(view, traffic, blocks).to_dict())[0]
        self.assertNotIn("strokeDash", frame["mark"])

    def test_rejected_outline_turns_gray_only_when_endpoint_decision_is_known(self):
        case = sample_case(breakout=45)
        _, _, pending = project(case, 44)
        self.assertEqual(pending["boxes"][0]["status"], "active")
        self.assertIsNone(pending["boxes"][0]["end_known_at"])
        view, traffic, blocks = project(case, 45)
        box = blocks["boxes"][0]
        self.assertEqual(box["status"], "rejected")
        self.assertEqual(box["end_idx"], 44)
        self.assertEqual(box["end_known_at"], case["bars"][45]["available_at"])
        frame = full_frames(interactive_block_chart(view, traffic, blocks).to_dict())[0]
        self.assertEqual(frame["mark"]["stroke"], "#94a3b8")
        self.assertIn("shifting_price_center", frame["data"]["values"][0]["rejection_reasons"])
        svg = groups(render_block_chart(view, traffic, blocks), "full-block-frame")[0]
        self.assertEqual(svg.find("s:rect", NS).get("stroke"), "#94a3b8")

    def test_crop_preserves_full_bounds_counts_and_clocks_without_moving_marker(self):
        case = sample_case()
        _, _, blocks = project(case, 48, history_limit=3)
        box = blocks["boxes"][0]
        self.assertEqual((box["start_idx"], box["end_idx"]), (46, 48))
        self.assertEqual((box["true_start_idx"], box["true_end_idx"]), (35, 48))
        self.assertEqual((box["observed_bars"], box["visible_bars"]), (14, 3))
        self.assertTrue(box["clipped_left"])
        self.assertEqual((box["low"], box["high"]), (99., 101.))
        self.assertEqual(blocks["markers"], [])
        self.assertEqual(box["detected_at"], case["bars"][42]["available_at"])

    def test_default_chart_has_one_full_frame_and_no_legacy_phase_frames_or_diamonds(self):
        view, traffic, blocks = project(sample_case(), 48)
        self.assertEqual(len(traffic["boxes"]), 1)
        old = interactive_traffic_chart(view, traffic, phase_frames=False).to_dict()
        current = interactive_block_chart(view, traffic, blocks).to_dict()
        self.assertEqual(len(full_frames(current)[0]["data"]["values"]), 1)
        self.assertEqual(current["data"], old["data"])
        self.assertEqual(current["vconcat"][1], old["vconcat"][1])
        layers = current["vconcat"][0]["layer"]
        self.assertFalse(any(layer.get("encoding", {}).get("y", {}).get("field") == "phase_low" for layer in layers))
        self.assertFalse(any(layer.get("encoding", {}).get("x", {}).get("field") == "box_clock_x" for layer in layers))
        blue = [layer for layer in layers if layer.get("encoding", {}).get("x", {}).get("field") == "block_discovery_x"]
        self.assertEqual(len(blue), 1)
        self.assertEqual(blue[0]["mark"]["color"], "#2563eb")
        svg = render_block_chart(view, traffic, blocks)
        self.assertEqual(len(groups(svg, "full-block-frame")), 1)
        self.assertEqual(len(groups(svg, "full-block-discovery")), 1)
        self.assertEqual(groups(svg, "traffic-phase-frame"), [])
        self.assertEqual(groups(svg, "traffic-box-clock"), [])
        before_svg = render_traffic_chart(view, traffic, phase_frames=False)
        self.assertEqual([ET.tostring(g) for g in groups(svg, "candle")],
                         [ET.tostring(g) for g in groups(before_svg, "candle")])

    def test_dense_calendar_and_svg_share_full_bar_edges_and_exact_discovery(self):
        case = sample_case()
        view, traffic, blocks = project(case, 48)
        dense = interactive_block_chart(view, traffic, blocks).to_dict()
        calendar = interactive_block_chart(view, traffic, blocks, calendar_axis=True).to_dict()
        row = full_frames(dense)[0]["data"]["values"][0]
        self.assertEqual((row["block_left"], row["block_right"]), (34.5, 48.5))
        temporal = full_frames(calendar)[0]["data"]["values"][0]
        self.assertEqual(temporal["block_left"], (datetime.fromisoformat(case["bars"][35]["available_at"]) - timedelta(minutes=30)).isoformat())
        self.assertEqual(temporal["block_right"], (datetime.fromisoformat(case["bars"][48]["available_at"]) + timedelta(minutes=30)).isoformat())
        frame = groups(render_block_chart(view, traffic, blocks), "full-block-frame")[0].find("s:rect", NS)
        step = 1086 / len(view["bars"])
        self.assertAlmostEqual(float(frame.get("x")), 90 + 35 * step, places=2)
        self.assertAlmostEqual(float(frame.get("width")), 14 * step, places=2)
        marker = next(layer for layer in dense["vconcat"][0]["layer"]
                      if layer.get("encoding", {}).get("x", {}).get("field") == "block_discovery_x")
        self.assertEqual(marker["data"]["values"][0]["block_discovery_x"], 42)
        self.assertEqual(row["full_start_utc"], case["bars"][35]["time"])
        self.assertEqual(row["first_close_utc"], case["bars"][35]["available_at"])

    def test_formation_and_bridge_use_a_separate_strip_without_repainting_v12(self):
        view, traffic, blocks = project(sample_case(), 51)
        spec = interactive_block_chart(view, traffic, blocks).to_dict()
        self.assertEqual(len(spec["vconcat"]), 3)
        role_rows = spec["vconcat"][2]["data"]["values"]
        self.assertEqual([(row["role"], row["source_start_idx"], row["source_end_idx"])
                          for row in role_rows], [("formation", 35, 41), ("bridge", 50, 51)])
        baseline = interactive_traffic_chart(view, traffic, phase_frames=False).to_dict()
        self.assertEqual(spec["vconcat"][1], baseline["vconcat"][1])
        self.assertEqual(spec["data"], baseline["data"])

    def test_roll_and_calculation_gap_censor_without_joining_blocks(self):
        roll = continuous_case()
        for i, bar in enumerate(roll["bars"]):
            bar["close"] = 100.4 if i % 2 == 0 else 99.6
            roll["states"][i]["witness_start_idx"] = i - 7 if roll["states"][i]["state"] == "consolidating" else None
        _, _, blocks = project(roll, 59)
        first, second = blocks["boxes"]
        self.assertEqual((first["contract"], first["end_idx"], first["status"]), ("ESH4", 48, "censored"))
        self.assertIsNone(first["end_known_at"])
        self.assertEqual((second["contract"], second["true_start_idx"], second["detected_idx"]), ("ESM4", 49, 56))
        gap = sample_case(breakout=None)
        gap["coverage"]["calculated_ranges"] = [{"start_idx": 40, "end_idx": 46}, {"start_idx": 48, "end_idx": 83}]
        _, _, interrupted = project(gap, 48)
        self.assertEqual(interrupted["boxes"][0]["end_idx"], 46)
        self.assertEqual(interrupted["boxes"][0]["censor_reason"], "calculation_gap")
        self.assertIsNone(interrupted["boxes"][0]["end_known_at"])

    def test_case_local_indices_map_to_global_coordinates_after_contract_filter(self):
        first = sample_case()
        second = sample_case(contract="ESM4", start=datetime(2024, 1, 5, tzinfo=timezone.utc))
        _, _, blocks = project(second, 48, cases=[first, second], contract="ESM4", history_limit=5)
        box = blocks["boxes"][0]
        self.assertEqual((box["source_start_idx"], box["source_end_idx"]), (35, 48))
        self.assertEqual((box["true_start_idx"], box["start_idx"], box["end_idx"]), (119, 128, 132))
        self.assertEqual(box["detected_idx"], 126)
        self.assertEqual(blocks["markers"], [])

    def test_assembler_is_called_with_cutoff_and_future_record_payload_is_not_read(self):
        case = sample_case()
        cutoff = case["bars"][48]["available_at"]
        view = compose_view([case], cutoff)
        with patch("consolidation_detector.core.blocks.assemble_blocks", wraps=assemble_blocks) as call:
            build_blocks([case], cutoff, view)
            call.assert_called_once_with([case], as_of=cutoff)
        future = {"updated_at": case["bars"][49]["available_at"], "block_id": {"poison": True}, "high": "FUTURE_POISON"}
        with patch("consolidation_detector.core.blocks.assemble_blocks", return_value={"blocks": [future]}):
            self.assertEqual(build_blocks([case], cutoff, view)["boxes"], [])


if __name__ == "__main__":
    unittest.main()
