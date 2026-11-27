"""Recalculate the four bundled examples; no network or external service."""
import gzip
import hashlib
import json
from pathlib import Path

from consolidation_detector import analyze, load_csv

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'examples' / 'results'


def main():
    OUT.mkdir(exist_ok=True)
    records = []
    for path in sorted((ROOT / 'examples').glob('*.csv')):
        print(path.name, flush=True)
        data = load_csv(path)
        result = analyze(data, as_of=data.available_at.iloc[-1],
                         progress=lambda n, t: print(f'  {n}/{t}', flush=True) if n % 512 == 0 or n == t else None)
        payload = result.to_dict()
        # Detailed geometry is recreated locally from this lossless score ledger.
        # Retain binary64 values without Pandas' 15-digit JSON truncation.
        from consolidation_detector.api import json_safe
        payload['scores'] = json_safe(result.scores)
        encoded = gzip.compress(json.dumps(payload, ensure_ascii=False, separators=(',', ':'), allow_nan=False).encode(), mtime=0)
        target = OUT / (path.stem + '.json.gz')
        target.write_bytes(encoded)
        records.append({'file': path.name, 'input_sha256': hashlib.sha256(path.read_bytes()).hexdigest(),
                        'result': target.name, 'result_sha256': hashlib.sha256(encoded).hexdigest(),
                        'implementation_sha256': result.metadata['implementation_sha256'],
                        'closed_rows': len(result.bars), 'actual_calls': result.measurement['actual_call_count'],
                        'confirmed_closes': sum(s['state']=='consolidating' for s in result.states),
                        'phases': len(result.export_phases()['phases'])})
        print(records[-1], flush=True)
    (OUT / 'manifest.json').write_text(json.dumps({'kind':'bundled-v12-calculations','examples': records}, indent=2)+'\n')


if __name__ == '__main__':
    main()
