"""Causal v12.1 price blocks over unchanged v12 confirmation states.

A discovered block starts at the complete accepted current witness, rather
than the older raw CDF seed. Its initial OHLC band stays fixed: the first
closed candle whose wick leaves that band terminates the block and is not
included. Repetition is checked on the finished block, never used as a
per-candle timeout. Right-censored observations are never training labels.
"""
from __future__ import annotations

from copy import deepcopy
import hashlib
import json
from numbers import Integral

import numpy as np
import pandas as pd

from .geometry import evaluate_range_gate, range_geometry


PROTOCOL_ID = "consolidation-block-v12.1-fixed-witness-ohlc"
OHLC = ("open", "high", "low", "close")


def _utc(value, name="timestamp"):
    try:
        result = pd.Timestamp(value)
        if pd.isna(result) or result.tzinfo is None:
            raise ValueError
        return result.tz_convert("UTC")
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError(f"{name} must be a complete timezone-aware timestamp.") from exc


def _integer(value, name):
    if isinstance(value, bool) or not isinstance(value, Integral) or value < 0:
        raise ValueError(f"{name} must be a nonnegative integer.")
    return int(value)


def _prices(bar):
    try:
        values = {name: float(bar[name]) for name in OHLC}
    except (TypeError, ValueError, KeyError, OverflowError) as exc:
        raise ValueError("Known block candles require complete numeric OHLC.") from exc
    if not np.isfinite(list(values.values())).all() or min(values.values()) <= 0:
        raise ValueError("Known block candles require finite positive OHLC.")
    if not values["low"] <= min(values["open"], values["close"]) <= max(values["open"], values["close"]) <= values["high"]:
        raise ValueError("Known block candle OHLC bounds are inconsistent.")
    return values


def _contract(bar, case):
    value = bar.get("contract", case.get("contract", "stream"))
    if value is None or not isinstance(value, (str, Integral)) or not str(value).strip():
        raise ValueError("Known block candles require a complete contract.")
    return str(value)


def _span(block, index, role):
    if block["spans"] and block["spans"][-1]["role"] == role and block["spans"][-1]["end_idx"] + 1 == index:
        block["spans"][-1]["end_idx"] = index
    else:
        block["spans"].append({"start_idx": index, "end_idx": index, "role": role})


def _snapshot(block, *, status, end_known_at=None, end_reason=None,
              censor_reason=None, censored_at=None, updated_idx=None, updated_at=None):
    result = {key: deepcopy(value) for key, value in block.items() if not key.startswith("_")}
    geometry = range_geometry(pd.DataFrame.from_records(block["_prices"], columns=OHLC))
    gate = evaluate_range_gate(geometry, "repeated")
    completed = status == "completed"
    result.update(
        status=("accepted" if gate["accepted"] else "rejected") if completed else status,
        completed=completed, censored=not completed,
        end_known_at=end_known_at, end_reason=end_reason,
        censor_reason=censor_reason, censored_at=censored_at,
        geometry=geometry, geometry_valid_now=bool(gate["accepted"]),
        geometry_finalized=completed,
        rejection_reasons=list(gate["reasons"]) if completed and not gate["accepted"] else [],
        training_eligible=bool(completed and gate["accepted"]),
        observed_bars=len(block["_prices"]),
    )
    if updated_idx is not None:
        result["updated_idx"] = updated_idx
    if updated_at is not None:
        result["updated_at"] = updated_at
    return result


def _covered(case, index, state):
    coverage = case.get("coverage", {})
    warmup = coverage.get("warmup_end_idx", case.get("evaluation_start_idx", 0) - 1)
    if index <= warmup:
        return "warmup"
    if state is None or not coverage.get("verified", True):
        return "gap"
    ranges = coverage.get("calculated_ranges")
    if ranges is not None and not any(item["start_idx"] <= index <= item["end_idx"] for item in ranges):
        return "gap"
    return "calculated"


def assemble_blocks(cases, as_of=None):
    """Return local-index price blocks using only the requested closed prefix.

    Cases contain original ``bars`` and v12 ``states`` (local ``idx``), with
    optional calculation coverage. ``input_index`` or ``source_index`` on
    bars also identifies missing source observations. Warmup OHLC may belong
    to an opening witness. Rolls and observed gaps censor old blocks and
    prevent new witnesses from reaching across that boundary.

    A completed record is accepted/rejected only on its excluded breakout
    candle. ``updated_idx`` then identifies that decision, while ``end_idx``
    remains the last included candle. The open right edge is always active
    and censored, regardless of whether any later source rows exist. This
    keeps explicit replay and an independently truncated input equivalent.
    No source data, future prices, or future state payloads are modified.
    """
    cases = list(cases)
    if as_of is None:
        clocks = [_utc(case["bars"][-1]["available_at"]) for case in cases if case.get("bars")]
        cutoff = max(clocks) if clocks else pd.Timestamp.now(tz="UTC")
    else:
        cutoff = _utc(as_of, "as_of")
    cutoff_text = cutoff.isoformat()
    prepared = []
    for case in cases:
        closed = []
        for index, bar in enumerate(case.get("bars", [])):
            published = _utc(bar["available_at"], "available_at")
            if published > cutoff:
                break
            if closed and published <= closed[-1][2]:
                raise ValueError("Known block closes must be strictly increasing.")
            closed.append((index, bar, published))
        if not closed:
            continue
        states = {}
        # Read only the state prefix which could correspond to known bars.
        # Filtering uses publication metadata before any state payload.
        for raw in case.get("states", [])[:closed[-1][0] + 1]:
            published = _utc(raw["available_at"], "state available_at")
            if published > cutoff:
                continue
            index = _integer(raw["idx"], "state idx")
            if index > closed[-1][0] or index in states:
                raise ValueError("Known block state indices are missing or duplicated.")
            if published != closed[index][2]:
                raise ValueError("Known block state does not match its candle close.")
            states[index] = raw
        prepared.append((case, closed, states))
    prepared.sort(key=lambda item: (item[1][0][2], str(item[0].get("id", "stream"))))
    for left, right in zip(prepared, prepared[1:]):
        if left[1][-1][2] >= right[1][0][2]:
            raise ValueError("Block cases must describe disjoint chronological streams.")

    blocks, rejections = [], []
    for number, (case, closed, states) in enumerate(prepared):
        case_id = str(case.get("id", "stream"))
        active = None
        floor, previous_end = 0, -1
        previous_contract = previous_source = None
        for index, bar, published in closed:
            clock = published.isoformat()
            contract = _contract(bar, case)
            source = _integer(bar.get("source_index", bar.get("input_index", index)), "source index")
            rolled = previous_contract is not None and contract != previous_contract
            source_gap = previous_source is not None and source != previous_source + 1
            state = states.get(index)
            coverage = _covered(case, index, state)
            boundary = "contract_change" if rolled else "source_index_gap" if source_gap else None
            if boundary is not None:
                if active is not None:
                    blocks.append(_snapshot(active, status="censored", censor_reason=boundary,
                                            censored_at=clock, updated_idx=index, updated_at=clock))
                    previous_end, active = active["end_idx"], None
                floor = index
            previous_contract, previous_source = contract, source
            if coverage == "gap":
                if active is not None:
                    blocks.append(_snapshot(active, status="censored", censor_reason="calculation_gap",
                                            censored_at=clock, updated_idx=index, updated_at=clock))
                    previous_end, active = active["end_idx"], None
                floor = index + 1
                continue
            if coverage == "warmup":
                continue

            if active is not None:
                prices = _prices(bar)
                above = prices["high"] > active["reference_high"]
                below = prices["low"] < active["reference_low"]
                if above or below:
                    reason = "range_breakout_both" if above and below else "range_breakout_up" if above else "range_breakout_down"
                    blocks.append(_snapshot(active, status="completed", end_known_at=clock,
                                            end_reason=reason, updated_idx=index, updated_at=clock))
                    previous_end, active = active["end_idx"], None
                    # The breaking close does not reopen another block.
                    continue
                active["_prices"].append(prices)
                active.update(end_idx=index, end_time=_utc(bar["time"]).isoformat(),
                              end_available_at=clock, updated_idx=index, updated_at=clock,
                              low=min(active["low"], prices["low"]), high=max(active["high"], prices["high"]))
                confirmed = state["state"] == "consolidating"
                active["confirmed_closes" if confirmed else "bridge_closes"] += 1
                _span(active, index, "confirmed" if confirmed else "bridge")
                continue

            if state["state"] != "consolidating":
                continue
            start = state.get("witness_start_idx")
            reason = None
            if isinstance(start, bool) or not isinstance(start, Integral) or not 0 <= start <= index:
                reason = "witness_unavailable"
            elif index - start + 1 < 8:
                reason = "witness_too_short"
            elif start < floor:
                reason = "witness_crosses_boundary"
            elif start <= previous_end:
                reason = "overlapping_witness"
            if reason is not None:
                rejections.append({"case_id": case_id, "contract": contract, "detected_idx": index,
                                   "detected_at": clock, "reason": reason})
                continue
            start = int(start)
            prices = [_prices(closed[position][1]) for position in range(start, index + 1)]
            gate = evaluate_range_gate(range_geometry(pd.DataFrame.from_records(prices, columns=OHLC)), "repeated")
            if not gate["accepted"]:
                rejections.append({"case_id": case_id, "contract": contract, "detected_idx": index,
                                   "detected_at": clock, "reason": "witness_geometry_not_repeated",
                                   "rejection_reasons": list(gate["reasons"])})
                continue
            low, high = min(item["low"] for item in prices), max(item["high"] for item in prices)
            identity = json.dumps([case_id, contract, start, index], separators=(",", ":"))
            identifier = "block-v12.1-" + hashlib.sha256(identity.encode()).hexdigest()[:24]
            active = {"id": identifier, "block_id": identifier,
                      "case_id": case_id, "contract": contract,
                      "start_idx": start, "end_idx": index, "detected_idx": index, "updated_idx": index,
                      "start_time": _utc(closed[start][1]["time"]).isoformat(),
                      "start_available_at": closed[start][2].isoformat(),
                      "end_time": _utc(bar["time"]).isoformat(), "end_available_at": clock,
                      "detected_at": clock, "updated_at": clock,
                      "reference_low": low, "reference_high": high, "low": low, "high": high,
                      "initial_lookback": index - start + 1,
                      "confirmed_closes": 1, "bridge_closes": 0,
                      "formation_bars": index - start, "spans": [], "_prices": prices}
            if start < index:
                active["spans"].append({"start_idx": start, "end_idx": index - 1, "role": "formation"})
            _span(active, index, "confirmed")
        if active is not None:
            if number + 1 < len(prepared):
                blocks.append(_snapshot(active, status="censored", censor_reason="case_boundary",
                                        censored_at=prepared[number + 1][1][0][2].isoformat()))
            else:
                blocks.append(_snapshot(active, status="active", censor_reason="right_edge",
                                        censored_at=cutoff_text))
    return {"schema_version": 1, "kind": "consolidation_blocks", "version": "12.1",
            "protocol_id": PROTOCOL_ID, "as_of": cutoff_text,
            "blocks": blocks, "rejections": rejections,
            "training_eligible_count": sum(item["training_eligible"] for item in blocks)}
