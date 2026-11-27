"""Thin file readers. No downloader, account or data service is required."""

from pathlib import Path

import pandas as pd


def _with_close(frame: pd.DataFrame, interval=None) -> pd.DataFrame:
    if "available_at" not in frame:
        if interval is None:
            raise ValueError("Provide available_at or an explicit interval, e.g. interval='15min'.")
        duration = pd.Timedelta(interval)
        if pd.isna(duration) or duration <= pd.Timedelta(0):
            raise ValueError("interval must be a positive fixed duration.")
        if "time" not in frame:
            raise ValueError("Missing column: time")
        # Never silently localize a naive exchange-local clock to UTC.
        times = [pd.Timestamp(value) for value in frame["time"]]
        if any(pd.isna(value) or value.tzinfo is None for value in times):
            raise ValueError("time must contain timezone-aware timestamps.")
        frame["available_at"] = pd.DatetimeIndex(pd.to_datetime(times, utc=True)) + duration
    return frame


def load_csv(path_or_buffer, *, interval=None) -> pd.DataFrame:
    """Read OHLC without rounding binary64 prices; validate on analyze().

    ``time`` is the bar start. If the file omits ``available_at``, the caller
    must supply its nominal interval explicitly; gaps never infer an interval.
    """
    return _with_close(pd.read_csv(path_or_buffer, float_precision="round_trip"), interval)


def load_parquet(path: str | Path, *, interval=None) -> pd.DataFrame:
    """Optional local Parquet reader (install the parquet extra)."""
    return _with_close(pd.read_parquet(path), interval)
