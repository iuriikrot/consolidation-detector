"""Causal full-price blocks; the original v12 detector is never rescored."""
from copy import deepcopy
from datetime import timedelta
import gzip
import json
from pathlib import Path

import numpy as np
import pandas as pd

from consolidation_detector.core.blocks import assemble_blocks


def sample(n=64, *, stop=52):
    clocks = pd.date_range('2025-01-01', periods=n, freq='15min', tz='UTC')
    close = 100 + np.where(np.arange(n) % 2, 1., -1.)
    opening = np.r_[close[0], close[:-1]]
    bars = [dict(time=clocks[i].isoformat(), available_at=(clocks[i].to_pydatetime() + timedelta(minutes=15)).isoformat(),
                 contract='A', input_index=i, open=float(opening[i]), high=101.2, low=98.8,
                 close=float(close[i])) for i in range(n)]
    if stop is not None and stop < n:
        bars[stop].update(open=100., high=102.2, low=98.8, close=100.)
    states = [dict(idx=i, available_at=bars[i]['available_at'],
                   state='consolidating' if 42 <= i < (stop if stop is not None else n) else 'inactive',
                   witness_start_idx=i-7 if i>=42 else None) for i in range(n)]
    for i in (47,48):
        if i<n and (stop is None or i<stop):states[i]['state']='uncertain'
    return dict(id='synthetic-block-case', contract='A', bars=bars, states=states,
                evaluation_start_idx=40,
                coverage=dict(verified=True,warmup_end_idx=39,
                              calculated_ranges=[dict(start_idx=40,end_idx=n-1)]))


def result(case, index=None):
    return assemble_blocks([case],as_of=case['bars'][index if index is not None else -1]['available_at'])


def test_complete_witness_opens_after_detection_and_bridges_missing_confirmation():
    case=sample(); before=deepcopy(case)
    assert result(case,41)['blocks']==[]
    first=result(case,42)['blocks'][0]
    assert (first['start_idx'],first['detected_idx'],first['end_idx'])==(35,42,42)
    assert first['start_available_at']==case['bars'][35]['available_at']
    assert first['detected_at']==case['bars'][42]['available_at']
    assert first['status']=='active' and first['censored']
    assert not first['completed'] and not first['training_eligible']
    assert first['end_known_at'] is None and first['censor_reason']=='right_edge'
    complete=result(case,52)['blocks'][0]
    assert (complete['start_idx'],complete['end_idx'],complete['detected_idx'],complete['updated_idx'])==(35,51,42,52)
    assert complete['end_available_at']==case['bars'][51]['available_at']
    assert complete['end_known_at']==case['bars'][52]['available_at']
    assert complete['status']=='accepted' and complete['training_eligible']
    assert complete['completed'] and not complete['censored']
    assert complete['end_reason']=='range_breakout_up'
    assert (complete['low'],complete['high'])==(complete['reference_low'],complete['reference_high'])==(98.8,101.2)
    assert complete['observed_bars']==17
    assert complete['formation_bars']==7 and complete['confirmed_closes']==8 and complete['bridge_closes']==2
    assert complete['spans']==[
        dict(start_idx=35,end_idx=41,role='formation'),dict(start_idx=42,end_idx=46,role='confirmed'),
        dict(start_idx=47,end_idx=48,role='bridge'),dict(start_idx=49,end_idx=51,role='confirmed')]
    assert complete['id']==complete['block_id']
    assert case==before


def test_wicks_stop_the_new_block_with_inside_close_and_trigger_is_excluded():
    case=sample()
    case['bars'][52].update(high=10000.,low=1.,close=100.)
    block=result(case,52)['blocks'][0]
    assert block['end_reason']=='range_breakout_both'
    assert block['end_idx']==51 and block['updated_idx']==52
    assert block['low']==98.8 and block['high']==101.2
    assert block['geometry']['n_bars']==17
    assert block==result(case,63)['blocks'][0]  # Later data cannot revise a finished object.
    case['bars'][52].update(high=101.2,low=98.8)
    still=result(case,52)['blocks'][0]
    assert still['status']=='active' and still['end_idx']==52  # Exact touches are accepted.
    assert still['end_known_at'] is None


def test_final_geometry_can_reject_but_does_not_cut_an_ongoing_block():
    case=sample(stop=45)
    # Ten alternating closes have a drifting first/last-third median in this
    # fixture. This is a final-object veto, not an exit at an interior candle.
    active=result(case,44)['blocks'][0]
    assert active['status']=='active' and not active['geometry_valid_now']
    assert not active['geometry_finalized'] and active['rejection_reasons']==[]
    finished=result(case,45)['blocks'][0]
    assert finished['status']=='rejected'
    assert finished['completed'] and not finished['censored']
    assert finished['geometry_finalized'] and not finished['training_eligible']
    assert 'shifting_price_center' in finished['rejection_reasons']
    assert finished['end_idx']==44 and finished['end_known_at']==case['bars'][45]['available_at']


def test_prefix_truncation_and_future_price_state_poison_are_exactly_equivalent():
    case=sample()
    for cutoff in (41,42,48,51,52):
        expected=result(case,cutoff)
        truncated=deepcopy(case)
        truncated['bars']=truncated['bars'][:cutoff+1]
        truncated['states']=truncated['states'][:cutoff+1]
        assert result(truncated)==expected
        poisoned=deepcopy(case)
        for bar in poisoned['bars'][cutoff+1:]:
            bar.update(open='FUTURE_POISON',high='FUTURE_POISON',low='FUTURE_POISON',
                       close='FUTURE_POISON',contract={'future':True},time='FUTURE_POISON')
        for state in poisoned['states'][cutoff+1:]:
            state.update(state={'future':True},idx='FUTURE_POISON',witness_start_idx='FUTURE_POISON')
        assert result(poisoned,cutoff)==expected


def test_real_roll_censors_and_new_opening_witness_must_stay_after_roll():
    case=sample(stop=None)
    for bar in case['bars'][49:]:bar['contract']='B'
    r=result(case,59)
    first=r['blocks'][0]
    assert first['status']=='censored' and first['censor_reason']=='contract_change'
    assert first['end_idx']==48 and first['end_known_at'] is None
    assert first['censored_at']==case['bars'][49]['available_at']
    assert not first['training_eligible']
    assert any(item['reason']=='witness_crosses_boundary' for item in r['rejections'])
    assert len(r['blocks'])==2
    second=r['blocks'][1]
    assert second['contract']=='B' and second['start_idx']>=49
    assert second['detected_idx']==56 and second['start_idx']==49
    # If no block existed before the roll, its floor still applies.
    for state in case['states'][:49]:state['state']='inactive'
    fresh=result(case,59)['blocks'][0]
    assert fresh['start_idx']==49 and fresh['detected_idx']==56


def test_calculation_gap_censors_without_reading_gap_prices_and_warmup_is_usable():
    case=sample(stop=None)
    case['coverage']['calculated_ranges']=[dict(start_idx=40,end_idx=46),dict(start_idx=48,end_idx=63)]
    case['bars'][47].update(open='UNKNOWN',high='UNKNOWN',low='UNKNOWN',close='UNKNOWN')
    r=result(case,60)
    first=r['blocks'][0]
    assert first['start_idx']==35  # Known warmup OHLC is part of the initial witness.
    assert first['censor_reason']=='calculation_gap' and first['end_idx']==46
    assert first['end_known_at'] is None and not first['training_eligible']
    assert r['blocks'][1]['start_idx']>=48


def test_source_coordinate_gap_and_case_boundary_censor_instead_of_completing():
    case=sample(stop=None)
    for i,bar in enumerate(case['bars'][49:],49):bar['input_index']=i+1
    r=result(case,58)
    assert r['blocks'][0]['censor_reason']=='source_index_gap'
    assert r['blocks'][0]['end_idx']==48
    assert not r['blocks'][0]['completed']
    assert r['blocks'][1]['start_idx']>=49
    first=sample(n=49,stop=None)
    second=sample(stop=None);second['id']='case-b'
    for bar in second['bars']:
        for field in ('time','available_at'):bar[field]=(pd.Timestamp(bar[field]).to_pydatetime()+timedelta(days=2)).isoformat()
    for state,bar in zip(second['states'],second['bars']):state['available_at']=bar['available_at']
    r=assemble_blocks([first,second],as_of=second['bars'][45]['available_at'])
    assert r['blocks'][0]['censor_reason']=='case_boundary'
    assert r['blocks'][0]['censored_at']==second['bars'][0]['available_at']
    assert r['blocks'][1]['case_id']=='case-b' and r['blocks'][1]['start_idx']==35


def test_a_new_block_requires_a_disjoint_complete_witness():
    case=sample()
    case['states'][53].update(state='consolidating',witness_start_idx=46)
    case['states'][60].update(state='consolidating',witness_start_idx=53)
    r=result(case,60)
    assert any(item['detected_idx']==53 and item['reason']=='overlapping_witness' for item in r['rejections'])
    assert len(r['blocks'])==2
    assert r['blocks'][1]['start_idx']==53 and r['blocks'][1]['detected_idx']==60
    assert r['blocks'][1]['start_idx']>r['blocks'][0]['end_idx']


def test_aapl_full_block_excludes_old_impulse_and_next_sessions_new_impulse():
    path=Path(__file__).parents[1]/'examples/results/AAPL_15min.json.gz'
    payload=json.load(gzip.open(path,'rt'))
    case=payload['cases'][0]
    before=assemble_blocks([case],as_of=case['bars'][51]['available_at'])['blocks'][0]
    assert (before['start_idx'],before['detected_idx'],before['end_idx'])==(33,42,51)
    assert before['status']=='active' and before['end_known_at'] is None
    complete=assemble_blocks([case],as_of=case['bars'][52]['available_at'])['blocks'][0]
    assert complete['start_time']=='2025-10-02T15:15:00+00:00'
    assert complete['detected_at']=='2025-10-02T17:45:00+00:00'
    assert complete['end_available_at']=='2025-10-02T20:00:00+00:00'
    assert complete['end_known_at']=='2025-10-03T13:45:00+00:00'
    assert complete['end_idx']==51 and complete['updated_idx']==52
    assert (complete['low'],complete['high'])==(256.09,258.18)
    assert complete['bridge_closes']==2 and complete['observed_bars']==19
    assert complete['training_eligible'] and complete['status']=='accepted'
    assert complete['geometry']['n_bars']==19
