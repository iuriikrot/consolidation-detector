"""Public continuous-input contract: carry prices/history, restart observations."""
from copy import deepcopy
import numpy as np
import pandas as pd
import pytest

from consolidation_detector import analyze
from consolidation_detector.ui import build_traffic, compose_view
from tests.test_api import bars


def roll_bars(count=110):
    data = bars(count).assign(symbol='ES', contract='ESU5')
    data.loc[70:, 'contract'] = 'ESZ5'
    return data


@pytest.fixture(scope='module')
def run():
    data = roll_bars()
    return data, analyze(data, price_mode='continuous')


def test_public_continuous_mode_keeps_full_score_history_and_actual_labels(run):
    data, result = run
    assert result.metadata['price_mode'] == 'continuous'
    assert len(result.cases) == 1
    assert result.measurement['actual_call_count'] == result.measurement['expected_calls'] == 340
    on_roll = result.scores.query('decision_idx == 70')
    assert len(on_roll) == 5
    assert set(on_roll.contract) == {'ESZ5'}
    assert set(result.scores.query('decision_idx < 70').contract) == {'ESU5'}
    assert result.to_frame().contract.tolist() == data.contract.tolist()
    cutoff = result.cases[0]['bars'][-1]['available_at']
    selected = compose_view(result.cases, cutoff, contract='ESZ5', history_limit=None)
    assert len(selected['bars']) == 40
    assert selected['coverage'] == ['calculated'] * 40
    assert all(row['source_index'] >= 70 for row in selected['bars'])


def test_roll_starts_new_observation_without_inheriting_phase_or_support(run):
    _, result = run
    states = result.cases[0]['states']
    assert states[70]['phase_id'] is None
    assert not states[70]['anchor_alive']
    assert states[70]['raw_supported_lookbacks'] == []
    boundary = pd.Timestamp(result.cases[0]['bars'][70]['available_at'])
    for state in states[70:]:
        if state['anchor_alive']:
            assert pd.Timestamp(state['candidate_known_at']) >= boundary
        if state['phase_id'] is not None:
            assert pd.Timestamp(state['phase_known_at']) >= boundary
    view = compose_view(result.cases, result.cases[0]['bars'][-1]['available_at'], history_limit=None)
    phases = build_traffic(result.cases, view['bars'][-1]['available_at'], view)['phases']
    assert all(not (phase['source_start_idx'] < 70 <= phase['source_end_idx']) for phase in phases)


def test_default_raw_mode_still_resets_both_contract_histories(run):
    data, _ = run
    raw = analyze(data)
    assert raw.metadata['price_mode'] == 'raw'
    assert len(raw.cases) == 2
    assert raw.measurement['actual_call_count'] == 140
    assert not raw.cases[1]['coverage']['calculated_ranges']


def test_continuous_prefix_never_inspects_future_prices_or_contract_values(run):
    data, whole = run
    future = data.astype({'high': object}).copy()
    future.loc[76:, 'high'] = 'UNAVAILABLE FUTURE'
    future.loc[76:, 'contract'] = None
    cutoff = data.available_at.iloc[75]
    prefix = analyze(future, as_of=cutoff, price_mode='continuous')
    assert prefix.cases[0]['states'] == whole.cases[0]['states'][:76]
    expected = whole.scores.query('decision_idx < 76').reset_index(drop=True)
    pd.testing.assert_frame_equal(prefix.scores, expected, check_exact=True)


@pytest.mark.parametrize('barrier', ['segment', 'valid'])
def test_hard_barriers_reset_even_a_continuous_series(barrier):
    data = roll_bars(80)
    if barrier == 'segment':
        data['segment'] = [0] * 40 + [1] * 40
    else:
        data['valid'] = True
        data.loc[39, 'valid'] = False
    result = analyze(data, price_mode='continuous')
    assert len(result.cases) == 2
    assert result.measurement['actual_call_count'] == 0


def test_continuous_mode_requires_real_contract_labels_and_rejects_unknown_mode():
    data = roll_bars(2)
    with pytest.raises(ValueError, match='real contract'):
        analyze(data.drop(columns='contract'), price_mode='continuous')
    with pytest.raises(ValueError, match='price_mode'):
        analyze(data, price_mode='automatic')
