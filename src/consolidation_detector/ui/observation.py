"""Read-only facts for the product's current-observation card.

The inputs are already validated, causal display projections. This helper
neither runs the detector nor infers events from the drawn left edge. In
particular, a phase starts at ``phase_known_at`` and its frame first becomes
available at the traffic projection's actual ``box_known_at``. Display
cropping changes neither of those clocks nor the full-prefix maturity age.
"""


def _owner(item):
    return item.get("case_id"), item.get("episode_id"), item.get("phase_id")


def _unique(items, predicate):
    matches = [item for item in items if predicate(item)]
    return matches[0] if len(matches) == 1 else None


def _range(item, low, high, lookback=None, known_at=None, *, price_basis=None):
    if item is None or item.get(low) is None or item.get(high) is None:
        return None
    result = {"low": item[low], "high": item[high]}
    if price_basis is not None:
        result["price_basis"] = price_basis
    if lookback is not None:
        result["lookback"] = item.get(lookback)
    if known_at is not None:
        result["known_at"] = item.get(known_at)
    return result


def observation_summary(view, traffic):
    """Describe the last visible close using only its published owner facts.

    ``None`` means that a fact was not published/identified; it is never a
    sideways-market label. ``has_market_observation`` is false during warmup,
    unavailable coverage, and an empty view. The three range objects have
    intentionally different meanings: the phase's initial witness, the
    current witness, and the close envelope of actual confirmed candles.
    Witnesses and the raw CDF anchor retain their original OHLC basis; the
    separate confirmed_ohlc_envelope preserves those candles' complete range.

    The product policies evaluate ``local_direction`` on their eight-bar local
    window, using Close and body-midpoint paths independently of the possibly
    wider current witness.
    Historical episode clocks may remain present outside consolidation, but
    current phase clocks, maturity, and the envelope do not carry forward.
    """
    summary = {
        "available_at": None, "case_id": None, "contract": None,
        "coverage": None, "state": None, "has_market_observation": False,
        "episode_id": None, "phase_id": None, "display_phase_id": None,
        "candidate_known_at": None, "first_confirmation_at": None,
        "phase_known_at": None, "box_known_at": None,
        "phase_age": None, "maturity_stage": None,
        "phase_range": None, "current_range": None,
        "display_price_basis": "close",
        "confirmed_envelope": None, "confirmed_ohlc_envelope": None, "raw_anchor": None,
        "broad_range_supported": None, "local_direction": None,
        "local_direction_lookback": None, "scale_conflict": None,
    }
    if not view.get("bars"):
        return summary

    bar, state, coverage = view["bars"][-1], view["states"][-1], view["coverage"][-1]
    summary.update(available_at=bar["available_at"], case_id=bar["case_id"],
                   contract=bar.get("contract", ""), coverage=coverage,
                   state=state["state"])
    if coverage != "calculated":
        return summary

    summary.update(
        has_market_observation=True, episode_id=state.get("episode_id"),
        candidate_known_at=state.get("candidate_known_at"),
        first_confirmation_at=state.get("first_confirmation_at"),
        current_range=_range(state, "current_low", "current_high", "current_lookback", price_basis="ohlc"),
        broad_range_supported=state.get("broad_range_supported"),
        local_direction=state.get("local_direction"),
        local_direction_lookback=8 if state.get("current_lookback") is not None else None,
        scale_conflict=state.get("scale_conflict"),
    )
    if state.get("episode_id") is not None:
        summary["raw_anchor"] = _range(
            state, "anchor_low", "anchor_high", "anchor_lookback", "candidate_known_at", price_basis="ohlc")
        if "anchor_contract" in state:
            summary["raw_anchor_contract"] = state["anchor_contract"]
    if state["state"] != "consolidating":
        return summary

    owner = _owner(state)
    if any(part is None for part in owner):
        return summary
    summary.update(phase_id=state["phase_id"], phase_known_at=state.get("phase_known_at"))
    phase = _unique(view.get("phases", []), lambda item:
                    _owner(item) == owner and item["start_idx"] <= bar["index"] <= item["end_idx"])
    summary["phase_range"] = _range(
        phase, "phase_band_low", "phase_band_high", "phase_lookback", "phase_known_at", price_basis="ohlc")

    row = _unique(traffic.get("rows", []), lambda item:
                  _owner(item) == owner and all(item.get(key) == bar.get(key)
                  for key in ("index", "source_index", "available_at")))
    if row is None:
        return summary
    display_id = row.get("display_phase_id")
    if display_id is None:
        return summary
    # A source/calculation gap can split the same detector owner into distinct
    # display phases. The full display ID prevents joining their clocks/ranges.
    traffic_phase = _unique(traffic.get("phases", []), lambda item:
                            _owner(item) == owner and item.get("display_phase_id") == display_id
                            and item["source_start_idx"] <= bar["source_index"] <= item["source_end_idx"])
    summary.update(display_phase_id=list(display_id), phase_age=row.get("phase_age"),
                   maturity_stage=row.get("maturity_stage"))
    if traffic_phase is not None:
        envelope = _range(traffic_phase, "close_low", "close_high", price_basis="close")
        if envelope is not None:
            envelope["confirmed_closes"] = traffic_phase["confirmed_closes"]
        summary["confirmed_envelope"] = envelope
        ohlc_envelope = _range(traffic_phase, "ohlc_low", "ohlc_high", price_basis="ohlc")
        if ohlc_envelope is not None:
            ohlc_envelope["confirmed_closes"] = traffic_phase["confirmed_closes"]
        summary["confirmed_ohlc_envelope"] = ohlc_envelope
        if row.get("maturity_stage") == "green":
            summary["box_known_at"] = traffic_phase.get("box_known_at")
    return summary
