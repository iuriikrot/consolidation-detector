"""Downloadable observations of green-qualified v12 phases.

This table describes exactly the same confirmed candles as display frames,
including still-active or censored phases. It is not a collection of new
training positives, historical seed windows, or merged consolidation blocks.
"""
from __future__ import annotations

import hashlib
import json

import pandas as pd

from .chart import compose_view
from .traffic import DEFAULT_GREEN_FROM, DEFAULT_YELLOW_FROM, build_traffic
from .validation import _utc


CONSOLIDATION_COLUMNS = (
    "id", "case_id", "contract", "episode_id", "phase_id",
    "source_start_idx", "source_end_idx",
    "start_time", "start_available_at", "end_time", "end_available_at",
    "detected_at", "frame_known_at", "ended_known_at",
    "completed", "censored", "censor_reason", "left_censored",
    "price_basis", "close_low", "close_high", "ohlc_low", "ohlc_high",
    "confirmed_closes", "as_of", "price_mode", "yellow_from", "green_from",
)


def consolidations_table(cases, as_of, *, price_mode="raw",
                         yellow_from=DEFAULT_YELLOW_FROM, green_from=DEFAULT_GREEN_FROM):
    """Return every phase whose frame is already known at the chosen cutoff.

    Construction always uses the full known prefix, independent of viewport,
    price-chart style, and display cropping. Source indices are local to each
    case. Detection is the phase's actual publication, while frame_known_at
    is the later close reaching green_from. The last included candle and the
    later close proving completion are separate clocks. Empty results retain
    the same CSV headers. Original OHLC data and detector states are unchanged.
    """
    if price_mode not in ("raw", "continuous"):
        raise ValueError("price_mode must be 'raw' or 'continuous'.")
    cases = list(cases)
    cutoff = _utc(as_of)
    view = compose_view(cases, cutoff, history_limit=None)
    traffic = build_traffic(cases, cutoff, view, yellow_from=yellow_from, green_from=green_from)
    records = []
    for box in traffic["boxes"]:
        identity = json.dumps(box["display_phase_id"], ensure_ascii=False, separators=(",", ":"))
        records.append({
            "id": "observed-v12-" + hashlib.sha256(identity.encode()).hexdigest()[:24],
            "case_id": box["case_id"], "contract": box["contract"],
            "episode_id": box["episode_id"], "phase_id": box["phase_id"],
            "source_start_idx": box["source_start_idx"], "source_end_idx": box["source_end_idx"],
            "start_time": box["true_start_time"], "start_available_at": box["true_start_available_at"],
            "end_time": box["true_end_time"], "end_available_at": box["true_end_available_at"],
            "detected_at": box["phase_known_at"], "frame_known_at": box["box_known_at"],
            "ended_known_at": box["ended_known_at"],
            "completed": box["completed"], "censored": box["censored"],
            "censor_reason": box["censor_reason"], "left_censored": box["left_censored"],
            "price_basis": "close", "close_low": box["close_low"], "close_high": box["close_high"],
            "ohlc_low": box["ohlc_low"], "ohlc_high": box["ohlc_high"],
            "confirmed_closes": box["confirmed_closes"], "as_of": cutoff.isoformat(),
            "price_mode": price_mode, "yellow_from": yellow_from, "green_from": green_from,
        })
    return pd.DataFrame.from_records(records, columns=CONSOLIDATION_COLUMNS)
