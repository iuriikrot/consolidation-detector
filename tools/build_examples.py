"""Recalculate bundled examples in their declared price modes; no network."""
import argparse
import gzip
import hashlib
import json
from pathlib import Path

import pandas as pd

from consolidation_detector import AnalysisResult, __version__, analyze, load_csv
from consolidation_detector.api import (_closed_frame, _matrix_values, base_calculation_hash,
                                       implementation_hash, json_safe)

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'examples' / 'results'


def reuse_ledger(path, data, record, mode):
    """Replay pinned v12 states exactly; derive new blocks without CDF calls."""
    if record['input_sha256'] != hashlib.sha256(path.read_bytes()).hexdigest():
        raise ValueError('Changed input requires a fresh calculation.')
    encoded = (OUT / record['result']).read_bytes()
    if hashlib.sha256(encoded).hexdigest() != record['result_sha256']:
        raise ValueError('Saved calculation checksum changed.')
    saved = json.loads(gzip.decompress(encoded))
    metadata = dict(saved['metadata'])
    if metadata.get('price_mode', 'raw') != mode:
        raise ValueError('Saved price mode differs from the declared input mode.')
    normalized, _cutoff, product = _closed_frame(data, as_of=metadata['as_of'], interval=None)
    fields = ['time', 'available_at', 'contract', 'input_index', 'open', 'high', 'low', 'close']
    expected = json_safe(normalized.loc[normalized.valid, fields].to_dict('records'))
    actual = [bar for case in saved['cases'] for bar in case['bars']]
    if len(normalized) != len(data) or expected != actual or metadata.get('product') != product:
        raise ValueError('Saved case candles are not the declared input dataset.')
    for case in saved['cases']:
        identity = json.dumps(case['bars'], sort_keys=True, separators=(',', ':'), allow_nan=False)
        if hashlib.sha256(identity.encode()).hexdigest() != case['input_sha256']:
            raise ValueError('Saved case input identity changed.')
    current_base = base_calculation_hash()
    # This pair identifies the public v12.0.0 extraction before split hashes
    # existed. It cannot authorize reuse after a score/state source change.
    legacy = (metadata.get('version') == '12.0.0'
              and metadata.get('implementation_sha256') == '2cfc77fd6d6fc6ce3dc0ac582697a8a853247c472617064636acdfac3a944ed6'
              and current_base == 'ed761ab5b49368fe399727d160bf13d3b2dddab70fc8f777a1aa7ff4fe15ed46')
    if not legacy and metadata.get('base_calculation_sha256') != current_base:
        raise ValueError('Pinned base calculation changed; rescore instead of reusing the ledger.')
    from consolidation_detector.core.policy import derive_product_policy
    matrix = pd.DataFrame(saved['scores'])
    for case in saved['cases']:
        frame = pd.DataFrame(case['bars'])
        frame['available_at'] = pd.to_datetime(frame['available_at'], utc=True)
        values = _matrix_values(frame, matrix.loc[matrix.case_id == case['id']])
        derived = derive_product_policy(frame, values, frame.available_at,
            as_of=metadata['as_of'], stream_id=case['stream_id'], preserve_history=mode == 'continuous')
        for field in ('states', 'events', 'transitions'):
            if json_safe(derived[field]) != case[field]:
                raise RuntimeError('Replayed v12 ' + field + ' changed; do not silently migrate it.')
    code_hash = implementation_hash()
    metadata.update(version=__version__, base_profile='12.0.0',
                    base_calculation_sha256=current_base, implementation_sha256=code_hash,
                    block_profile='confirmed-witness-fixed-reference-ohlc-exit',
                    block_refresh_new_cdf_calls=0)
    metadata['run_id'] = hashlib.sha256(json.dumps([code_hash, metadata['product'], mode,
        [(c['stream_id'], c['input_sha256']) for c in saved['cases']]]).encode()).hexdigest()
    cases = saved['cases']
    return AnalysisResult(data, matrix, [s for c in cases for s in c['states']],
        pd.DataFrame([e for c in cases for e in c['events']]), pd.DataFrame(),
        saved['measurement'], cases, metadata)


def main():
    paths = sorted((ROOT / 'examples').glob('*.csv'))
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--only', action='append', choices=[path.name for path in paths],
                        help='Recalculate only this file; may be repeated. Other results are retained.')
    parser.add_argument('--reuse-ledger', action='store_true',
                        help='Verify and reuse unchanged pinned v12 scores/states; assemble 12.1 blocks only.')
    args = parser.parse_args()
    inputs = json.loads((ROOT / 'examples' / 'manifest.json').read_text())
    modes = {row['file']: row.get('price_mode', 'raw') for row in inputs['files']}
    OUT.mkdir(exist_ok=True)
    manifest_path = OUT / 'manifest.json'
    previous = json.loads(manifest_path.read_text())['examples'] if manifest_path.exists() else []
    records = {record['file']: record for record in previous}
    for path in paths:
        if args.only and path.name not in args.only:
            continue
        mode = modes[path.name]
        print(path.name, mode, flush=True)
        data = load_csv(path)
        if args.reuse_ledger:
            result = reuse_ledger(path, data, records[path.name], mode)
        else:
            result = analyze(data, as_of=data.available_at.iloc[-1], price_mode=mode,
                             progress=lambda n, t: print(f'  {n}/{t}', flush=True) if n % 512 == 0 or n == t else None)
        payload = result.to_dict()
        # Keep the lossless original ledger. Geometry can be replayed without rescoring.
        payload['scores'] = json_safe(result.scores)
        encoded = gzip.compress(json.dumps(payload, ensure_ascii=False, separators=(',', ':'), allow_nan=False).encode(), mtime=0)
        target = OUT / (path.stem + '.json.gz')
        target.write_bytes(encoded)
        records[path.name] = {'file': path.name, 'price_mode': mode,
                             'input_sha256': hashlib.sha256(path.read_bytes()).hexdigest(),
                             'result': target.name, 'result_sha256': hashlib.sha256(encoded).hexdigest(),
                             'implementation_sha256': result.metadata['implementation_sha256'],
                             'closed_rows': len(result.bars), 'actual_calls': result.measurement['actual_call_count'],
                             'confirmed_closes': sum(s['state']=='consolidating' for s in result.states),
                             'phases': len(result.export_phases()['phases']),
                             'version': __version__, 'base_calculation_sha256': base_calculation_hash(),
                             'blocks': len(result.blocks),
                             'training_blocks': len(result.export_blocks(training_only=True)['blocks'])}
        print(records[path.name], flush=True)
    manifest_path.write_text(json.dumps({'kind': 'bundled-v12.1-calculations',
                                        'examples': [records[key] for key in sorted(records)]}, indent=2)+'\n')


if __name__ == '__main__':
    main()
