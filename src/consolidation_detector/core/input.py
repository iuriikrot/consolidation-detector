"""Closed-prefix validation and stable ledger schemas."""
from __future__ import annotations

import numpy as np
import pandas as pd
from .adapter import OHLC


DEFAULT_LOOKBACKS = (8, 12, 20, 32, 50)


EPISODE_COLUMNS = (
    "episode_id", "event_type", "start_idx", "end_idx", "detected_idx",
    "available_at", "high", "low", "lookback", "support_lookbacks",
    "original_score", "reason", "segment_idx", "duration",
)


def _empty(columns) -> pd.DataFrame:
    integers = {"duration", "start_idx", "end_idx", "detected_idx", "lookback",
                "segment_idx", "support_count"}
    floats = {"high", "low", "original_score"}
    times = {"start_time", "end_time", "detected_time", "available_at"}
    return pd.DataFrame({
        name: pd.Series(dtype=("int64" if name in integers else
                              "float64" if name in floats else
                              "datetime64[ns, UTC]" if name in times else "object"))
        for name in columns
    })


def _closed_input(bars, available_at, as_of):
    """Validate only the closed OHLC prefix; future prices are never inspected."""
    missing = {"time", *OHLC}.difference(bars.columns)
    if missing:
        raise ValueError(f"Missing bar columns: {', '.join(sorted(missing))}")
    if len(available_at) != len(bars):
        raise ValueError("available_at must contain exactly one actual close time per input bar.")
    try:
        closes = pd.DatetimeIndex(available_at)
    except (TypeError, ValueError) as exc:
        raise ValueError("available_at must contain timezone-aware timestamps.") from exc
    if closes.tz is None and len(closes):
        raise ValueError("available_at must be timezone-aware.")
    closes = closes.tz_localize("UTC") if closes.tz is None else closes.tz_convert("UTC")
    if closes.hasnans or not closes.is_monotonic_increasing:
        raise ValueError("available_at must be complete and sorted in increasing order.")
    cutoff = pd.Timestamp.now(tz="UTC") if as_of is None else pd.Timestamp(as_of)
    if pd.isna(cutoff) or cutoff.tzinfo is None:
        raise ValueError("as_of must be a timezone-aware timestamp.")
    count = int(closes.searchsorted(cutoff.tz_convert("UTC"), side="right"))
    frame = bars.iloc[:count].reset_index(drop=True).copy()
    frame["time"] = pd.to_datetime(frame["time"], utc=True)
    if (frame["time"].isna().any() or not frame["time"].is_monotonic_increasing
            or frame["time"].duplicated().any()):
        raise ValueError("Bar time must be complete, strictly increasing, and unique.")
    prices = frame.loc[:, list(OHLC)].to_numpy(dtype=np.float64)
    if not np.isfinite(prices).all() or (prices <= 0).any():
        raise ValueError("CDF requires finite, positive OHLC prices.")
    if ((frame["high"] < frame[["open", "close"]].max(axis=1)).any()
            or (frame["low"] > frame[["open", "close"]].min(axis=1)).any()
            or (frame["low"] > frame["high"]).any()):
        raise ValueError("OHLC candle bounds are inconsistent.")
    if "contract" in frame:
        if frame["contract"].isna().any():
            raise ValueError("contract must be complete when provided.")
        segments = frame["contract"].ne(frame["contract"].shift()).cumsum().to_numpy(dtype=int) - 1
    else:
        segments = np.zeros(count, dtype=int)
    return frame, closes[:count], segments

