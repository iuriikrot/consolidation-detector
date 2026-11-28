"""Downloadable observations of green-qualified consolidation phases.

This table describes exactly the same confirmed candles as display frames,
including still-active or censored phases. It is not a collection of new
training positives, historical seed windows, or merged consolidation blocks.
"""
from __future__ import annotations

import hashlib
import json

import pandas as pd

from .chart import compose_view
from .. import __version__
from ..api import json_safe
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
            "id": "observed-" + hashlib.sha256(identity.encode()).hexdigest()[:24],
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


def export_consolidations(result, as_of=None, *, yellow_from=DEFAULT_YELLOW_FROM,
                          green_from=DEFAULT_GREEN_FROM, contract=None,
                          visible_start=None, visible_end=None):
    """Return full intersecting phases and provenance for one export snapshot.

    ``id`` identifies a phase within its calculation context. Use
    (run_id, as_of, green_from, id) to identify a row when combining snapshots.
    Nominal bar size is supplied by the caller, never inferred from gaps or
    delivery clocks. Missing provenance remains empty rather than invented.
    """
    cutoff = _utc(result.metadata["as_of"] if as_of is None else as_of)
    calculated_at = result.metadata.get("as_of")
    if calculated_at is not None and cutoff > _utc(calculated_at):
        raise ValueError("Export cutoff exceeds the calculated history.")
    # Match the chart's nanosecond-precise half-open period bounds.
    if visible_start is not None:
        _utc(visible_start)
    if visible_end is not None:
        _utc(visible_end)
    start = pd.Timestamp(visible_start).tz_convert("UTC") if visible_start is not None else None
    end = pd.Timestamp(visible_end).tz_convert("UTC") if visible_end is not None else None
    if start is not None and end is not None and start >= end:
        raise ValueError("Export start must precede end.")
    mode = result.metadata.get("price_mode", "raw")
    table = consolidations_table(result.cases, cutoff, price_mode=mode,
                                 yellow_from=yellow_from, green_from=green_from)
    if contract is not None:
        table = table.loc[table.contract == contract]
    if start is not None:
        table = table.loc[pd.to_datetime(table.end_available_at, utc=True) >= start]
    if end is not None:
        table = table.loc[pd.to_datetime(table.start_available_at, utc=True) < end]
    table = table.reset_index(drop=True)
    source = result.metadata.get("project_source", result.metadata.get("source", {}))
    provenance = {
        "symbol": source.get("symbol", result.metadata.get("product")),
        "bar_size": source.get("bar_size"),
        "run_id": result.metadata.get("run_id"),
        "implementation_sha256": result.metadata.get("implementation_sha256"),
        "input_sha256": source.get("input_sha256"),
        "source_sha256": source.get("source_fingerprint", {}).get("sha256"),
        "adapter_version": source.get("adapter_version"),
        "source_revision": result.metadata.get("source_revision"),
    }
    for name, value in provenance.items():
        table[name] = value
    payload = json_safe({
        "kind": "observed-consolidations", "version": __version__,
        "as_of": cutoff.isoformat(), "price_mode": mode, "price_basis": "close",
        "yellow_from": yellow_from, "green_from": green_from,
        "metadata": result.metadata,
        "input_cases": [{"case_id": case["id"], "input_sha256": case.get("input_sha256")}
                        for case in result.cases],
        "scope": {"contract": contract,
                  "visible_start": start.isoformat() if start is not None else None,
                  "visible_end": end.isoformat() if end is not None else None,
                  "period_policy": "full intersecting phases; start inclusive, end exclusive"},
        "consolidations": table.to_dict("records"),
    })
    return table, payload
