"""Recalculate bundled examples in their declared price modes; no network."""
import argparse
import gzip
import hashlib
import json
from pathlib import Path

from consolidation_detector import __version__, analyze, load_csv
from consolidation_detector.api import json_safe

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'examples' / 'results'


def main():
    paths = sorted((ROOT / 'examples').glob('*.csv'))
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--only', action='append', choices=[path.name for path in paths],
                        help='Recalculate only this file; may be repeated. Other results are retained.')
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
                             'phases': len(result.export_phases()['phases'])}
        print(records[path.name], flush=True)
    manifest_path.write_text(json.dumps({'kind': 'bundled-calculations', 'version': __version__,
                                        'examples': [records[key] for key in sorted(records)]}, indent=2)+'\n')


if __name__ == '__main__':
    main()
