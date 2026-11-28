"""Public input, reset, causal-prefix and packaging contract checks."""
from io import StringIO
import json

import numpy as np
import pandas as pd
import pytest

from consolidation_detector import __version__, analyze, load_csv


def bars(n=62):
    clock = pd.date_range("2025-01-01", periods=n, freq="15min", tz="UTC")
    close = 100 + .2 * np.sin(np.arange(n) * 1.3)
    return pd.DataFrame({"time": clock, "available_at": clock + pd.Timedelta("15min"),
                         "open": close - .01, "high": close + .1, "low": close - .1,
                         "close": close, "symbol": "TEST", "contract": "TESTH5"})


def test_closed_prefix_excludes_future_poison():
    data = bars()
    cutoff = data.available_at.iloc[54]
    original = analyze(data.iloc[:55], as_of=cutoff)
    poisoned = data.copy().astype({"high": object})
    poisoned.loc[55:, "high"] = "FUTURE-INVALID"
    future = analyze(poisoned, as_of=cutoff)
    pd.testing.assert_frame_equal(original.scores, future.scores, check_exact=True)
    assert original.states == future.states
    assert len(future.bars) == 55
    assert json.loads(json.dumps(future.to_dict(), allow_nan=False))["kind"] == "consolidation-detector"


def test_analysis_and_phase_exports_share_the_package_version():
    result = analyze(bars(2))
    assert result.cases and all(case["id"].startswith("case-") for case in result.cases)
    assert result.metadata["version"] == __version__
    assert result.to_dict()["metadata"]["version"] == __version__
    assert result.export_phases()["version"] == __version__


def test_as_of_includes_exact_close_but_not_one_nanosecond_before():
    data = bars(42)
    exact = analyze(data, as_of=data.available_at.iloc[40])
    before = analyze(data, as_of=data.available_at.iloc[40] - pd.Timedelta(1, "ns"))
    assert exact.measurement["actual_call_count"] == 4
    assert before.measurement["actual_call_count"] == 0


@pytest.mark.parametrize("barrier", ["contract", "segment", "valid"])
def test_explicit_barriers_reset_scoring_history(barrier):
    data = bars(80)
    if barrier == "contract":
        data.loc[40:, "contract"] = "TESTM5"
    elif barrier == "segment":
        data["segment"] = np.r_[np.zeros(40), np.ones(40)]
    else:
        data["valid"] = True
        data.loc[39, "valid"] = False
        data = data.astype({"high": object})
        data.loc[39, "high"] = "KNOWN INVALID"
    result = analyze(data)
    assert len(result.cases) == 2
    assert result.measurement["actual_call_count"] == 0
    assert len(result.to_frame()) == (79 if barrier == "valid" else 80)
    assert all(s["state"] == "inactive" for s in result.states)


@pytest.mark.parametrize("mutation,match", [
    (lambda d: d.assign(available_at=d.time), "later"),
    (lambda d: d.assign(time=d.time.dt.tz_localize(None)), "timezone-aware"),
    (lambda d: d.assign(high=0), "positive"),
    (lambda d: d.assign(high=d.low), "bounds"),
    (lambda d: d.assign(available_at=d.available_at.iloc[0]), "strictly"),
    (lambda d: d.assign(valid="false"), "boolean"),
    (lambda d: d.assign(symbol=["A", "B"]), "one symbol"),
])
def test_invalid_inputs_fail_before_scoring(mutation, match):
    with pytest.raises(ValueError, match=match):
        analyze(mutation(bars(2)))


def test_csv_requires_explicit_interval_and_preserves_float64():
    value = np.nextafter(100., 101.)
    csv = StringIO(f"time,open,high,low,close\n2025-01-01T00:00:00Z,{value!r},101,99,100\n".replace("np.float64(", "").replace(")", ""))
    with pytest.raises(ValueError, match="explicit interval"):
        load_csv(csv)
    csv.seek(0)
    frame = load_csv(csv, interval="15min")
    assert frame.open.iloc[0] == value
    assert frame.available_at.iloc[0] == pd.Timestamp("2025-01-01T00:15Z")


def test_progress_reports_complete_original_call_ledger():
    notifications = []
    result = analyze(bars(55), progress=lambda n, total: notifications.append((n, total)))
    assert notifications[0] == (0, 65)
    assert notifications[-1] == (65, 65)
    assert len(result.scores) == 65
    assert not result.scores.duplicated(["case_id", "decision_idx", "lookback"]).any()
    assert result.scores.query("lookback == 50").decision_idx.min() == 50


def test_empty_closed_prefix_is_valid_and_has_no_cases():
    result = analyze(bars(10), as_of="2024-01-01T00:00Z")
    assert result.cases == []
    assert result.measurement["actual_call_count"] == 0


def test_display_export_is_prefix_bounded():
    result = analyze(bars(65))
    early = result.export_phases(result.bars.available_at.iloc[40])
    assert early["phases"] == []


def test_mixed_dst_offsets_are_normalized_without_localizing_naive_clocks():
    data = bars(2)
    data["time"] = ["2025-10-26T02:00:00+02:00", "2025-10-26T02:00:00+01:00"]
    data["available_at"] = ["2025-10-26T02:15:00+02:00", "2025-10-26T02:15:00+01:00"]
    result = analyze(data)
    assert str(result.bars.time.dt.tz) == "UTC"
    assert result.bars.time.iloc[1] - result.bars.time.iloc[0] == pd.Timedelta("1h")
    csv = StringIO(data.drop(columns="available_at").to_csv(index=False))
    loaded = load_csv(csv, interval="15min")
    assert loaded.available_at.iloc[1] == pd.Timestamp("2025-10-26T01:15:00Z")


def test_run_identity_includes_symbol():
    one = analyze(bars(2).assign(symbol="ONE"))
    two = analyze(bars(2).assign(symbol="TWO"))
    assert one.metadata["run_id"] != two.metadata["run_id"]


def test_delayed_availability_is_not_mistaken_for_overlapping_bars():
    data = bars(42)
    data["available_at"] += pd.Timedelta(seconds=1)
    result = analyze(data, as_of=data.available_at.iloc[-1])
    assert len(result.states) == 42
    assert result.measurement["actual_call_count"] == 8
