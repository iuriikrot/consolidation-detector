"""Bundled market inputs and precomputed ledgers are bound to exact bytes."""
import gzip
import hashlib
import json
from pathlib import Path

import pandas as pd

from consolidation_detector import __version__, load_csv
from consolidation_detector.api import _matrix_values, implementation_hash

ROOT = Path(__file__).resolve().parents[1]


def test_five_examples_have_complete_versioned_ledgers():
    directory = ROOT / "examples" / "results"
    manifest = json.loads((directory / "manifest.json").read_text())
    assert manifest["kind"] == "bundled-calculations"
    assert manifest["version"] == __version__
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
        assert saved["kind"] == "consolidation-detector"
        assert saved["metadata"]["version"] == __version__
        assert saved["metadata"]["implementation_sha256"] == implementation_hash()
        assert len(saved["cases"]) == 1
        case = saved["cases"][0]
        assert len(case["states"]) == len(case["bars"]) == len(frame)
        values = _matrix_values(frame, pd.DataFrame(saved["scores"]))
        assert values.shape == (600, 5)
        assert saved["measurement"]["actual_call_count"] == 2790
        assert len(saved["scores"]) == 2790
        assert saved["metadata"]["price_mode"] == record["price_mode"]
        if record["price_mode"] == "continuous":
            assert frame.contract.nunique() == 2
            assert len(pd.DataFrame(saved["scores"]).query("decision_idx == 520")) == 5
            assert case['coverage']['warmup_end_idx'] == 39
