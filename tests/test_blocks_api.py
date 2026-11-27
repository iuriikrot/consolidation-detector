"""Public full-block and training exports never read later decisions."""

from copy import deepcopy
import gzip
import json
from pathlib import Path
import subprocess
import sys

import pandas as pd

from consolidation_detector import AnalysisResult, __version__

ROOT = Path(__file__).resolve().parents[1]


def bundled():
    payload = json.loads(gzip.decompress((ROOT / 'examples/results/AAPL_15min.json.gz').read_bytes()))
    cases = payload['cases']
    return AnalysisResult(pd.DataFrame(cases[0]['bars']), pd.DataFrame(payload['scores']),
        [state for case in cases for state in case['states']], pd.DataFrame(), pd.DataFrame(),
        payload['measurement'], cases, payload['metadata'])


def test_full_export_separates_historical_start_detection_and_known_end():
    result = bundled()
    bars = result.cases[0]['bars']
    assert result.export_blocks(bars[41]['available_at'])['blocks'] == []
    first = result.export_blocks(bars[42]['available_at'])['blocks'][0]
    assert first['start_idx'] == 33 and first['detected_idx'] == 42
    assert first['start_time'] == '2025-10-02T15:15:00+00:00'
    assert first['detected_at'] == '2025-10-02T17:45:00+00:00'
    assert first['end_known_at'] is None and not first['training_eligible']
    assert result.export_blocks(bars[51]['available_at'], training_only=True)['blocks'] == []
    accepted = result.export_blocks(bars[52]['available_at'], training_only=True)['blocks']
    assert len(accepted) == 1
    assert (accepted[0]['start_idx'], accepted[0]['end_idx']) == (33, 51)
    assert accepted[0]['end_known_at'] == bars[52]['available_at']
    assert (accepted[0]['low'], accepted[0]['high']) == (256.09, 258.18)
    assert accepted[0]['bridge_closes'] == 2


def test_export_does_not_use_final_outcome_from_saved_or_poisoned_future():
    result = bundled()
    cutoff = result.cases[0]['bars'][48]['available_at']
    expected = result.export_blocks(cutoff)
    poisoned = deepcopy(result)
    for bar in poisoned.cases[0]['bars'][49:]:
        bar.update(open='FUTURE_POISON', low='FUTURE_POISON', high='FUTURE_POISON')
    for state in poisoned.cases[0]['states'][49:]:
        state.update(state='FUTURE_POISON', witness_start_idx='FUTURE_POISON')
    assert poisoned.export_blocks(cutoff) == expected
    assert expected['blocks'][0]['status'] == 'active'
    assert expected['blocks'][0]['end_known_at'] is None
    assert expected['blocks'][0]['low'] == 256.09
    assert expected['blocks'][0]['high'] == 258.18


def test_analysis_and_training_share_version_and_identifiers():
    result = bundled()
    exported = result.to_dict()
    assert exported['kind'] == 'consolidation-detector-v12.1'
    assert exported['metadata']['version'] == __version__ == '12.1.0'
    assert result.blocks == exported['blocks']
    assert len({block['block_id'] for block in result.blocks}) == len(result.blocks)
    training = result.export_blocks(training_only=True)
    assert training['version'] == __version__
    assert training['base_profile'] == '12.0.0'
    assert all(block['training_eligible'] and block['status'] == 'accepted'
               and block['end_known_at'] is not None for block in training['blocks'])
    json.dumps(training, allow_nan=False)


def test_cli_training_export_does_not_require_chart_imports(tmp_path):
    source = tmp_path / 'sample.csv'
    source.write_text('time,available_at,open,high,low,close\n'
                      '2025-01-01T00:00:00Z,2025-01-01T00:15:00Z,100,101,99,100\n')
    target = tmp_path / 'training.json'
    subprocess.run([sys.executable, '-m', 'consolidation_detector', str(source),
                    '--output', str(target), '--export', 'training'], check=True, capture_output=True)
    payload = json.loads(target.read_text())
    assert payload['kind'] == 'training-consolidation-blocks'
    assert payload['version'] == '12.1.0' and payload['blocks'] == []
