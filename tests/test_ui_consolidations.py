"""Download the same already-green v12 observations independently of rendering."""
from copy import deepcopy
from datetime import datetime, timezone
from io import StringIO
import json

import pandas as pd
from pandas.testing import assert_frame_equal

from consolidation_detector.ui.chart import compose_view
from consolidation_detector.ui.consolidations import CONSOLIDATION_COLUMNS, consolidations_table
from consolidation_detector.ui.traffic import build_traffic, DEFAULT_YELLOW_FROM, DEFAULT_GREEN_FROM
from tests.test_ui_fixtures import fixture


def table(case, index, **kwargs):
    return consolidations_table([case], case['bars'][index]['available_at'], **kwargs)


def test_empty_export_has_stable_csv_headers_and_does_not_export_short_phases():
    case = fixture(length=2)
    for cutoff in (39, 43, 44):
        result = table(case, cutoff)
        assert result.empty
        assert tuple(result.columns) == CONSOLIDATION_COLUMNS
        assert tuple(pd.read_csv(StringIO(result.to_csv(index=False))).columns) == CONSOLIDATION_COLUMNS


def test_export_separates_detection_frame_visibility_and_observed_end():
    case = fixture(length=3)
    assert (DEFAULT_YELLOW_FROM, DEFAULT_GREEN_FROM) == (2, 3)
    assert table(case, 43).empty
    active = table(case, 44).iloc[0]
    complete = table(case, 45).iloc[0]
    assert (active.yellow_from, active.green_from) == (2, 3)
    assert active.id == complete.id
    assert (active.source_start_idx, active.source_end_idx) == (42, 44)
    assert active.start_time == case['bars'][42]['time']
    assert active.start_available_at == active.detected_at == case['bars'][42]['available_at']
    assert active.end_time == case['bars'][44]['time']
    assert active.end_available_at == active.frame_known_at == case['bars'][44]['available_at']
    assert not active.completed and active.censored
    assert active.ended_known_at is None
    assert active.censor_reason == 'active_right_edge'
    assert complete.completed and not complete.censored
    assert complete.ended_known_at == case['bars'][45]['available_at']
    assert complete.end_available_at == case['bars'][44]['available_at']
    assert complete.confirmed_closes == 3
    assert complete.price_basis == 'close'
    assert not {'training_eligible', 'accepted', 'bridge_closes'}.intersection(table(case, 45).columns)


def test_close_frame_and_csv_preserve_separate_complete_ohlc_envelope():
    case = fixture(length=6)
    for index, value in enumerate((100.05, 100.15, 100.4, 100.1, 100.3, 100.25), 42):
        case['bars'][index]['close'] = value
    case['bars'][42].update(low=1., high=300.)
    original = deepcopy(case)
    result = table(case, 48)
    row = result.iloc[0]
    assert (row.close_low, row.close_high) == (100.05, 100.4)
    assert (row.ohlc_low, row.ohlc_high) == (1., 300.)
    restored = pd.read_csv(StringIO(result.to_csv(index=False)), float_precision='round_trip')
    assert tuple(restored.columns) == CONSOLIDATION_COLUMNS
    for field in ('close_low', 'close_high', 'ohlc_low', 'ohlc_high', 'confirmed_closes'):
        assert restored.iloc[0][field] == row[field]
    assert restored.iloc[0]['completed']
    assert restored.iloc[0]['id'] == row.id
    assert case == original


def test_download_uses_full_known_prefix_after_arbitrary_viewport_work():
    first = fixture(length=18)
    second = fixture(identifier='case-b', contract='ESM4',
                     start=datetime(2024, 1, 5, tzinfo=timezone.utc))
    cutoff = second['bars'][47]['available_at']
    expected = consolidations_table([first, second], cutoff)
    assert len(expected) == 2
    assert expected.id.nunique() == 2
    cropped = compose_view([first, second], cutoff, history_limit=2, contract='ESM4')
    build_traffic([first, second], cutoff, cropped)
    actual = consolidations_table([second, first], cutoff)
    assert_frame_equal(actual, expected, check_exact=True)
    assert expected.iloc[0].censor_reason == 'case_boundary'
    assert expected.iloc[1].source_start_idx == 42
    assert expected.iloc[1].confirmed_closes == 6


def test_future_payload_and_truncated_input_do_not_change_exported_prefix():
    case = fixture()
    # The future must neither make the third-close frame appear early nor alter it
    # at its actual publication close or after it has already become visible.
    for index in (43, 44, 46):
        cutoff = case['bars'][index]['available_at']
        expected = consolidations_table([case], cutoff)
        assert len(expected) == int(index >= 44)
        changed = deepcopy(case)
        for bar in changed['bars'][index + 1:]:
            bar.update(time='POISON', open='POISON', high='POISON', low='POISON', close='POISON')
        for state in changed['states'][index + 1:]:
            state.update(state='POISON', idx='POISON', phase_id={'future': True})
        assert_frame_equal(consolidations_table([changed], cutoff), expected, check_exact=True)
        truncated = deepcopy(case)
        truncated['bars'] = truncated['bars'][:index + 1]
        truncated['states'] = truncated['states'][:index + 1]
        assert_frame_equal(consolidations_table([truncated], cutoff), expected, check_exact=True)
        assert 'FORBIDDEN' not in expected.to_json()


def test_calculation_gaps_export_separate_censored_fragments_without_stitching():
    case = fixture(length=12)
    case['coverage']['calculated_ranges'] = [dict(start_idx=40, end_idx=46), dict(start_idx=48, end_idx=59)]
    result = table(case, 53)
    assert len(result) == 2 and result.id.nunique() == 2
    first, second = result.iloc[0], result.iloc[1]
    assert (first.source_start_idx, first.source_end_idx) == (42, 46)
    assert first.censored and not first.completed and first.censor_reason == 'calculation_gap'
    assert first.ended_known_at is None
    assert second.source_start_idx == 48 and second.left_censored
    assert second.detected_at == case['bars'][42]['available_at']
    assert second.frame_known_at == case['bars'][50]['available_at']


def test_custom_green_age_controls_export_without_changing_source_states():
    case = fixture(length=4)
    original = deepcopy(case)
    default = table(case, 45)
    assert len(default) == 1
    assert default.iloc[0].frame_known_at == case['bars'][44]['available_at']
    assert table(case, 46, yellow_from=3, green_from=5).empty
    changed = table(case, 45, yellow_from=2, green_from=4, price_mode='continuous')
    assert len(changed) == 1
    assert changed.iloc[0].frame_known_at == case['bars'][45]['available_at']
    assert changed.iloc[0].price_mode == 'continuous'
    assert changed.iloc[0].green_from == 4 and changed.iloc[0].yellow_from == 2
    assert case == original
    json.dumps(changed.to_dict('records'), allow_nan=False)
