from copy import deepcopy
import unittest
from xml.etree import ElementTree as ET

from consolidation_detector.ui.chart import compose_view
from consolidation_detector.ui.traffic import build_traffic
from consolidation_detector.ui.traffic_chart import interactive_traffic_chart, render_traffic_chart
from consolidation_detector.ui.coverage_chart import annotate_coverage, coverage_markers
from tests.test_ui_fixtures import synthetic_case
from tests.test_ui_trading_chart import case as gapped_case


class ObservationChartTests(unittest.TestCase):
    def projected(self, idx, history=None, green=None):
        case = synthetic_case()
        cutoff = case['bars'][idx]['available_at']
        view = compose_view([case], cutoff, history_limit=history)
        traffic = (build_traffic([case], cutoff, view) if green is None else
                   build_traffic([case], cutoff, view, yellow_from=min(3, green-1), green_from=green))
        return case, view, traffic

    def test_default_clock_is_third_close_not_first_and_crop_does_not_move_marker(self):
        case, view, traffic = self.projected(44)
        spec = interactive_traffic_chart(view, traffic).to_dict()
        marker = next(layer for layer in spec['vconcat'][0]['layer'] if layer['mark']['type'] == 'point')
        self.assertEqual(marker['data']['values'][0]['box_clock_x'], 44)
        self.assertEqual(marker['data']['values'][0]['box_known_at'], case['bars'][44]['available_at'])
        box = spec['vconcat'][0]['layer'][-1]['data']['values'][0]
        self.assertEqual(box['phase_start_utc'], case['bars'][42]['available_at'])
        self.assertEqual(box['box_known_at'], case['bars'][44]['available_at'])
        _, cropped, tr = self.projected(49, history=2)
        layers = interactive_traffic_chart(cropped, tr).to_dict()['vconcat'][0]['layer']
        self.assertFalse(any(layer['mark']['type'] == 'point' for layer in layers))
        self.assertEqual(layers[-1]['data']['values'][0]['box_known_at'], case['bars'][44]['available_at'])

    def test_custom_green_threshold_clock_and_svg_are_consistent(self):
        ns = {'s': 'http://www.w3.org/2000/svg'}
        for green in (3, 5, 8):
            case, before, tr_before = self.projected(42+green-2, green=green)
            self.assertFalse(any(layer['mark']['type'] == 'point' for layer in interactive_traffic_chart(before, tr_before).to_dict()['vconcat'][0]['layer']))
            _, view, traffic = self.projected(42+green-1, green=green)
            root = ET.fromstring(render_traffic_chart(view, traffic))
            marker = next(g for g in root.findall('s:g', ns) if g.get('class') == 'traffic-box-clock')
            self.assertEqual(marker.get('data-known-at'), case['bars'][42+green-1]['available_at'])

    def test_missing_window_is_boundary_annotation_without_changing_rows_or_states(self):
        case = gapped_case()
        cutoff = case['bars'][46]['available_at']
        view = compose_view([case], cutoff, history_limit=None)
        traffic = build_traffic([case], cutoff, view)
        before = deepcopy(view)
        audit = {'as_of': view['bars'][-1]['available_at'], 'intervals': [{
            'kind': 'unobserved', 'start': view['bars'][43]['available_at'],
            'end': view['bars'][44]['time'], 'known_at': view['bars'][44]['time'],
            'label': 'Synthetic absent interval', 'windows': 1}]}
        chart = interactive_traffic_chart(view, traffic)
        plain = chart.to_dict()
        annotated = annotate_coverage(chart, view, audit).to_dict()
        self.assertEqual(view, before)
        self.assertEqual(plain['data'], annotated['data'])
        self.assertEqual(coverage_markers(view, audit)[0]['coverage_position'], 43.5)
        self.assertEqual(annotated['vconcat'][0]['layer'][-1]['mark']['strokeDash'], [2, 4])
        # Future intervals are never emitted into the historical specification.
        future = deepcopy(audit)
        future['intervals'][0]['known_at'] = '2099-01-01T00:00:00+00:00'
        self.assertEqual(coverage_markers(view, future), [])


if __name__ == '__main__':
    unittest.main()
