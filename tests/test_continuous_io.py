"""Explicit session-part merging of supplied continuous Parquet prices."""
import numpy as np
import pandas as pd
from pandas.testing import assert_frame_equal
import pytest

pytest.importorskip("pyarrow")

from consolidation_detector.io import load_parquet


def fixture():
    return pd.DataFrame({
        "time": pd.to_datetime(["2025-01-01T15:00Z", "2025-01-01T15:00Z", "2025-01-01T18:00Z"]),
        # Deliberately reversed within the first bar: sorting must follow sessions.
        "session_end_date": ["2025-01-02", "2025-01-01", "2025-01-02"],
        "contract": ["A", "A", "B"],
        "open": [102., 100., 103.], "high": [104., 103., 105.],
        "low": [101., 99., 102.], "close": [103., 102., 104.],
        "volume": [5, 3, 7], "transactions": [2, 1, 4], "factor": [1.25, 1.25, 1.],
    })


def write(tmp_path, frame):
    path = tmp_path / "continuous.parquet"
    frame.to_parquet(path, index=False)
    return path


def test_default_reader_retains_original_rows_values_and_duplicate_clocks(tmp_path):
    frame = fixture()
    expected = frame.copy()
    expected["available_at"] = expected["time"] + pd.Timedelta(hours=1)
    loaded = load_parquet(write(tmp_path, frame), interval="1h")
    assert_frame_equal(loaded, expected, check_exact=True)
    assert loaded.time.duplicated().sum() == 1


def test_explicit_merge_sorts_parts_preserves_adjusted_prices_factor_and_real_contract(tmp_path):
    frame = fixture()
    loaded = load_parquet(write(tmp_path, frame), interval="1h", merge_session_parts=True)
    assert len(loaded) == 2
    first = loaded.iloc[0]
    assert tuple(first[["open", "high", "low", "close"]]) == (100., 104., 99., 103.)
    assert first.factor == 1.25  # Already adjusted prices are not divided or multiplied.
    assert first.volume == 8
    assert first.transactions == 3
    assert first.session_end_date == "2025-01-02"
    assert loaded.contract.tolist() == ["A", "B"]
    assert loaded.time.tolist() == pd.to_datetime(["2025-01-01T15:00Z", "2025-01-01T18:00Z"]).tolist()
    assert first.available_at == pd.Timestamp("2025-01-01T16:00Z")
    assert loaded.attrs["session_part_merge"]["merged_bars"] == 1
    assert loaded.attrs["session_part_merge"]["input_rows"] == 3
    assert loaded.attrs["session_part_merge"]["output_rows"] == 2


def test_full_window_close_and_later_actual_publication_are_both_respected(tmp_path):
    frame = fixture()
    frame["available_at"] = pd.to_datetime(["2025-01-01T16:00:02Z", "2025-01-01T15:20:00Z", "2025-01-01T18:30:00Z"])
    loaded = load_parquet(write(tmp_path, frame), interval="1h", merge_session_parts=True)
    assert loaded.available_at.tolist() == pd.to_datetime(["2025-01-01T16:00:02Z", "2025-01-01T19:00:00Z"]).tolist()
    without_activity = frame.drop(columns=["volume", "transactions", "factor"])
    loaded = load_parquet(write(tmp_path, without_activity), interval="1h", merge_session_parts=True)
    assert not {"volume", "transactions", "factor"}.intersection(loaded.columns)


def test_ambiguous_invalid_or_incomplete_parts_are_rejected(tmp_path):
    base = fixture()
    cases = []
    cases.append((pd.concat([base, base.iloc[[0]]], ignore_index=True), "Duplicate"))
    wrong_contract = base.copy()
    wrong_contract.loc[0, "contract"] = "OTHER"
    cases.append((wrong_contract, "different contracts"))
    wrong_factor = base.copy()
    wrong_factor.loc[0, "factor"] = 1.25000001
    cases.append((wrong_factor, "differing adjustment factors"))
    for column in ("open", "high", "low", "close", "volume", "transactions", "factor"):
        invalid = base.astype({column: float}).copy()
        invalid.loc[0, column] = np.nan
        cases.append((invalid, "complete finite numbers"))
    wrong_bounds = base.copy()
    wrong_bounds.loc[0, "high"] = 101.
    cases.append((wrong_bounds, "OHLC bounds"))
    for invalid, message in cases:
        with pytest.raises(ValueError, match=message):
            load_parquet(write(tmp_path, invalid), interval="1h", merge_session_parts=True)


def test_merge_requires_explicit_duration_and_aware_clocks(tmp_path):
    frame = fixture()
    path = write(tmp_path, frame)
    with pytest.raises(ValueError, match="explicit interval"):
        load_parquet(path, merge_session_parts=True)
    for invalid in ("0h", "-1h"):
        with pytest.raises(ValueError, match="positive fixed duration"):
            load_parquet(path, interval=invalid, merge_session_parts=True)
    naive = frame.copy()
    naive["time"] = naive.time.dt.tz_localize(None)
    with pytest.raises(ValueError, match="timezone-aware"):
        load_parquet(write(tmp_path, naive), interval="1h", merge_session_parts=True)
    naive = frame.copy()
    naive["available_at"] = naive.time.dt.tz_localize(None) + pd.Timedelta(hours=1)
    with pytest.raises(ValueError, match="timezone-aware"):
        load_parquet(write(tmp_path, naive), interval="1h", merge_session_parts=True)


def test_large_mostly_unique_input_groups_only_duplicated_clocks(tmp_path, monkeypatch):
    count = 5000
    clocks = pd.date_range("2025-01-01", periods=count, freq="15min", tz="UTC")
    base = pd.DataFrame({"time": clocks, "session_end_date": clocks.strftime("%Y-%m-%d"),
                         "contract": np.where(np.arange(count) < 2500, "A", "B"),
                         "open": 100., "high": 102., "low": 99., "close": 101.,
                         "volume": 1, "transactions": 2, "factor": 1.25})
    extra = base.iloc[[2500, 4000]].copy()
    extra["session_end_date"] = (extra["time"] + pd.Timedelta(days=1)).dt.strftime("%Y-%m-%d")
    extra[["open", "high", "low", "close"]] = [101., 103., 100., 102.]
    extra[["volume", "transactions"]] = [3, 4]
    expected = base.copy()
    expected.loc[[2500, 4000], ["high", "close", "volume", "transactions"]] = [103., 102., 4, 6]
    expected.loc[[2500, 4000], "session_end_date"] = extra["session_end_date"].to_numpy()
    expected["available_at"] = expected.time + pd.Timedelta(minutes=15)
    source = pd.concat([extra.iloc[[1]], base, extra.iloc[[0]]], ignore_index=True)
    path = write(tmp_path, source)
    original = pd.DataFrame.groupby
    grouped_rows = []

    def observe(frame, *args, **kwargs):
        grouped_rows.append(len(frame))
        return original(frame, *args, **kwargs)

    monkeypatch.setattr(pd.DataFrame, "groupby", observe)
    actual = load_parquet(path, interval="15min", merge_session_parts=True)
    assert grouped_rows == [4]  # 4998 ordinary bars never enter a Python group loop.
    assert_frame_equal(actual, expected, check_exact=True)
    assert actual.attrs["session_part_merge"] == {
        "input_rows": 5002, "output_rows": 5000, "merged_bars": 2,
        "prices": "supplied prices retained; factor not applied",
    }
