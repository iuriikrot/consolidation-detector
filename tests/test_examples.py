"""Bundled market inputs and precomputed ledgers are bound to exact bytes."""
import gzip
import hashlib
import json
from pathlib import Path

import pandas as pd
import pytest

from consolidation_detector import load_csv
from consolidation_detector.api import _matrix_values, implementation_hash
from tools.build_examples import reuse_ledger

ROOT = Path(__file__).resolve().parents[1]


def test_five_examples_have_complete_versioned_ledgers():
    directory = ROOT / "examples" / "results"
    manifest = json.loads((directory / "manifest.json").read_text())
    assert len(manifest["examples"]) == 5
    for record in manifest["examples"]:
        source = ROOT / "examples" / record["file"]
        assert hashlib.sha256(source.read_bytes()).hexdigest() == record["input_sha256"]
        frame = load_csv(source)
        frame["available_at"] = pd.to_datetime(frame["available_at"], utc=True)
        assert len(frame) == 600
        payload = (directory / record["result"]).read_bytes()
        assert hashlib.sha256(payload).hexdigest() == record["result_sha256"]
        saved = json.loads(gzip.decompress(payload))
        assert saved["metadata"]["implementation_sha256"] == implementation_hash()
        assert len(saved["cases"]) == 1
        case = saved["cases"][0]
        assert len(case["states"]) == len(case["bars"]) == len(frame)
        values = _matrix_values(frame, pd.DataFrame(saved["scores"]))
        assert values.shape == (600, 5)
        assert saved["measurement"]["actual_call_count"] == 2790
        assert len(saved["scores"]) == 2790
        assert saved["metadata"]["price_mode"] == record["price_mode"]
        assert saved["metadata"]["version"] == record["version"] == "12.1.0"
        assert len(saved["blocks"]) == record["blocks"]
        assert sum(block["training_eligible"] for block in saved["blocks"]) == record["training_blocks"]
        if record["price_mode"] == "continuous":
            assert frame.contract.nunique() == 2
            assert len(pd.DataFrame(saved["scores"]).query("decision_idx == 520")) == 5
            assert case['coverage']['warmup_end_idx'] == 39


def test_reuse_ledger_rejects_misbound_input_result_and_price_mode():
    manifest = json.loads((ROOT / 'examples/results/manifest.json').read_text())['examples']
    aapl = next(row for row in manifest if row['file'] == 'AAPL_15min.csv')
    msft = next(row for row in manifest if row['file'] == 'MSFT_15min.csv')
    source = ROOT / 'examples' / aapl['file']
    data = load_csv(source)
    misbound = {**aapl, 'result': msft['result'], 'result_sha256': msft['result_sha256']}
    with pytest.raises(ValueError, match='dataset'):
        reuse_ledger(source, data, misbound, 'raw')
    with pytest.raises(ValueError, match='price mode'):
        reuse_ledger(source, data, aapl, 'continuous')
