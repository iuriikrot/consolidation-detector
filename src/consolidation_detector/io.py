"""Thin file readers. No downloader, account or data service is required."""

from pathlib import Path

import numpy as np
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


def _aware_times(values, name):
    try:
        times = [pd.Timestamp(value) for value in values]
        if any(pd.isna(value) or value.tzinfo is None for value in times):
            raise ValueError
        return pd.DatetimeIndex(pd.to_datetime(times, utc=True)) if times else pd.DatetimeIndex([], tz="UTC")
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError(f"{name} must contain complete timezone-aware timestamps.") from exc


def _merge_session_parts(frame, interval):
    if interval is None:
        raise ValueError("Merging session parts requires an explicit interval, e.g. interval='15min'.")
    duration = pd.Timedelta(interval)
    if pd.isna(duration) or duration <= pd.Timedelta(0):
        raise ValueError("interval must be a positive fixed duration.")
    required = {"time", "session_end_date", "contract", "open", "high", "low", "close"}
    missing = required.difference(frame.columns)
    if missing:
        raise ValueError("Missing session-part columns: " + ", ".join(sorted(missing)))
    frame = frame.copy()
    columns = list(frame.columns)
    if "available_at" not in columns:
        columns.append("available_at")
    frame["time"] = _aware_times(frame["time"], "time")
    if "available_at" in frame:
        frame["available_at"] = _aware_times(frame["available_at"], "available_at")
        if (frame["available_at"] <= frame["time"]).any():
            raise ValueError("Session-part available_at must be later than its window start.")
    try:
        frame["_merge_session_order"] = pd.to_datetime(frame["session_end_date"], errors="raise").dt.normalize()
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError("session_end_date must contain valid session dates.") from exc
    if frame["_merge_session_order"].isna().any():
        raise ValueError("session_end_date must contain complete session dates.")
    if frame["contract"].isna().any() or frame["contract"].astype(str).str.strip().eq("").any():
        raise ValueError("Session parts require a complete contract identifier.")
    if frame.duplicated(["time", "_merge_session_order", "contract"]).any():
        raise ValueError("Duplicate time, session_end_date and contract session part.")
    numeric = [name for name in ("open", "high", "low", "close", "volume", "transactions", "factor")
               if name in frame]
    for name in numeric:
        try:
            frame[name] = pd.to_numeric(frame[name], errors="raise")
            finite = np.isfinite(frame[name].to_numpy(dtype=np.float64)).all()
        except (TypeError, ValueError, OverflowError) as exc:
            raise ValueError(f"Session-part {name} must contain complete finite numbers.") from exc
        if not finite:
            raise ValueError(f"Session-part {name} must contain complete finite numbers.")
        if ((frame[name] < 0).any() if name in ("volume", "transactions") else (frame[name] <= 0).any()):
            raise ValueError(f"Session-part {name} has invalid nonpositive values.")
    if ((frame["high"] < frame[["open", "close"]].max(axis=1)).any()
            or (frame["low"] > frame[["open", "close"]].min(axis=1)).any()
            or (frame["low"] > frame["high"]).any()):
        raise ValueError("Session-part OHLC bounds are inconsistent.")
    frame = frame.sort_values(["time", "_merge_session_order"], kind="stable")
    nominal = frame["time"] + duration
    frame["available_at"] = (frame["available_at"].where(frame["available_at"] > nominal, nominal)
                             if "available_at" in frame else nominal)
    metadata = set(frame.columns).difference({"time", "session_end_date", "_merge_session_order",
                                              "available_at", *numeric})
    # Most continuous files have only isolated session splits. Keep their
    # ordinary bars vectorized instead of building a DataFrame group per bar.
    duplicated = frame["time"].duplicated(keep=False)
    singletons = frame.loc[~duplicated, columns]
    duplicate_parts = frame.loc[duplicated]
    rows, merged_bars = [], 0
    for time, parts in duplicate_parts.groupby("time", sort=False):
        if parts["contract"].nunique() != 1:
            raise ValueError("Cannot merge different contracts within one bar.")
        if "factor" in parts and parts["factor"].nunique() != 1:
            raise ValueError("Cannot merge differing adjustment factors within one bar.")
        for name in metadata:
            if parts[name].nunique(dropna=False) > 1:
                raise ValueError(f"Conflicting session-part metadata: {name}.")
        row = parts.iloc[-1].drop(labels="_merge_session_order").to_dict()
        row.update(time=time, open=parts["open"].iloc[0], high=parts["high"].max(),
                   low=parts["low"].min(), close=parts["close"].iloc[-1])
        row["available_at"] = parts["available_at"].max()
        for name in ("volume", "transactions"):
            if name in parts:
                row[name] = parts[name].sum()
        rows.append(row)
        merged_bars += int(len(parts) > 1)
    if not rows:
        result = singletons.reset_index(drop=True).copy()
    else:
        merged = pd.DataFrame.from_records(rows, columns=columns)
        result = (merged if singletons.empty else pd.concat([singletons, merged], ignore_index=True))
        result = result.sort_values("time", kind="stable").reset_index(drop=True)
    result["time"] = _aware_times(result["time"], "time")
    result["available_at"] = _aware_times(result["available_at"], "available_at")
    result.attrs = {}
    result.attrs["session_part_merge"] = {"input_rows": len(frame), "output_rows": len(result),
                                           "merged_bars": merged_bars,
                                           "prices": "supplied prices retained; factor not applied"}
    return result


def load_parquet(path: str | Path, *, interval=None, merge_session_parts=False) -> pd.DataFrame:
    """Read local Parquet, optionally joining explicitly labelled session parts.

    Install the ``parquet`` extra. The default path is unchanged. Opting into
    merging requires ``interval`` and the time/session_end_date/contract keys.
    Parts sharing a UTC time must have one contract and adjustment factor;
    they are ordered by session date, then merged as first open, maximum high,
    minimum low, last close. Activity is summed when present. Other metadata
    must agree, and the final session label is retained. Availability is at
    least the full nominal window close and any later supplied availability.
    Already adjusted prices and factor values are never transformed.
    """
    if not isinstance(merge_session_parts, bool):
        raise ValueError("merge_session_parts must be boolean.")
    frame = pd.read_parquet(path)
    return _merge_session_parts(frame, interval) if merge_session_parts else _with_close(frame, interval)
