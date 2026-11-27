"""Causal display maturity of consecutive, already confirmed CDF closes.

This module never changes detector states, scores or the base phase export.
Maturity measures observed persistence; it is neither a probability nor the
age of the historical price range which preceded the first confirmation.
"""

from .validation import _utc
from .chart import compose_view


COLORS = {"red": "#dc2626", "yellow": "#d97706", "green": "#0f766e"}
DEFAULT_YELLOW_FROM = 2
DEFAULT_GREEN_FROM = 3


def _settings(yellow_from, green_from):
    if (isinstance(yellow_from, bool) or not isinstance(yellow_from, int)
            or yellow_from < 2 or isinstance(green_from, bool)
            or not isinstance(green_from, int) or green_from <= yellow_from):
        raise ValueError("Жёлтая стадия должна начинаться не раньше 2-й свечи, зелёная — позже жёлтой.")
    return {"yellow_from": yellow_from, "green_from": green_from,
            "semantics": "consecutive_confirmed_closes"}


def _stage(age, settings):
    return ("green" if age >= settings["green_from"] else
            "yellow" if age >= settings["yellow_from"] else "red")


def _row_key(bar):
    return bar["case_id"], bar["source_index"]


def build_traffic(cases, as_of, visible_view, *,
                  yellow_from=DEFAULT_YELLOW_FROM, green_from=DEFAULT_GREEN_FROM):
    """Project persistence and green-qualified frames over a validated view.

    ``rows`` align exactly with ``visible_view['bars']``. Every row retains the
    stage known at that close, including after later confirmations. ``boxes``
    contains only phases which have already reached green; ``phases`` also
    includes shorter phases for a descriptive table. Their coordinates are
    clipped to the visible bars, while true coordinates and full observed age
    remain separate. Display bounds use min/max close of those same confirmed
    candles. Their complete OHLC envelope remains in separate ohlc_low/high
    fields; changing the display does not change detection or phase ownership.

    A frame is completed only on the next calculated, contiguous source close
    in the same case which no longer confirms that phase. Missing coverage,
    a source-index gap or a contract boundary censors the frame. Merely reaching
    the end of the selected/displayed/loaded period never completes a phase.
    """
    settings = _settings(yellow_from, green_from)
    cutoff = _utc(as_of)
    # Sanitize the entire known prefix BEFORE either visible-start or history
    # cropping. Frozen validators skip future prices and state payloads first.
    full = compose_view(cases, cutoff, history_limit=None)
    records = list(zip(full["bars"], full["states"], full["coverage"]))
    full_by_key, maturity, phases = {}, {}, []
    case_records = {}
    for bar, state, coverage in records:
        key = _row_key(bar)
        if key in full_by_key:
            raise ValueError("Повторная координата свечи в проекции светофора.")
        full_by_key[key] = (bar, state, coverage)
        case_records.setdefault(bar["case_id"], []).append((bar, state, coverage))
        maturity[key] = {
            "index": bar["index"], "source_index": bar["source_index"],
            "case_id": bar["case_id"], "available_at": bar["available_at"],
            "time": bar["time"], "episode_id": state["episode_id"],
            "phase_id": state["phase_id"], "display_phase_id": None,
            "phase_age": None, "maturity_stage": None, "maturity_color": None,
        }

    last_case = records[-1][0]["case_id"] if records else None
    for case_id, history in case_records.items():
        active, previous = None, None

        def finish(*, completed=False, ended_known_at=None, reason=None):
            nonlocal active
            if active is not None:
                active.update(completed=completed, ended_known_at=ended_known_at,
                              censored=not completed, censor_reason=reason)
                phases.append(active)
                active = None

        for bar, state, coverage in history:
            source = bar["source_index"]
            consecutive = previous is not None and previous["source_index"] + 1 == source
            contract_changed = (previous is not None
                                and previous.get("contract", "") != bar.get("contract", ""))
            if active is not None and contract_changed:
                finish(reason="contract_change")
            elif active is not None and not consecutive:
                finish(reason="source_index_gap")
            if coverage != "calculated":
                finish(reason="calculation_gap")
                previous = bar
                continue
            confirmed = state["state"] == "consolidating"
            owner = (state["episode_id"], state["phase_id"])
            if active is not None and (not confirmed or active["owner"] != owner):
                finish(completed=True, ended_known_at=bar["available_at"])
            if confirmed:
                if active is None:
                    display_id = (case_id, state["episode_id"], state["phase_id"], source)
                    active = {
                        "owner": owner, "display_phase_id": list(display_id),
                        "case_id": case_id, "contract": bar.get("contract", ""),
                        "episode_id": state["episode_id"], "phase_id": state["phase_id"],
                        "phase_known_at": state["phase_known_at"],
                        "first_confirmation_at": state["first_confirmation_at"],
                        "true_start_idx": bar["index"], "true_end_idx": bar["index"],
                        "source_start_idx": source, "source_end_idx": source,
                        "true_start_available_at": bar["available_at"],
                        "true_end_available_at": bar["available_at"],
                        "true_start_time": bar["time"], "true_end_time": bar["time"],
                        "confirmed_closes": 0, "price_basis": "close",
                        "low": bar["close"], "high": bar["close"],
                        "close_low": bar["close"], "close_high": bar["close"],
                        "ohlc_low": bar["low"], "ohlc_high": bar["high"],
                        "left_censored": state["phase_known_at"] != bar["available_at"],
                        "box_known_at": None,
                    }
                active["confirmed_closes"] += 1
                age = active["confirmed_closes"]
                stage = _stage(age, settings)
                active.update(true_end_idx=bar["index"], source_end_idx=source,
                              true_end_available_at=bar["available_at"], true_end_time=bar["time"],
                              low=min(active["low"], bar["close"]), high=max(active["high"], bar["close"]),
                              close_low=min(active["close_low"], bar["close"]),
                              close_high=max(active["close_high"], bar["close"]),
                              ohlc_low=min(active["ohlc_low"], bar["low"]),
                              ohlc_high=max(active["ohlc_high"], bar["high"]),
                              stage=stage, color=COLORS[stage])
                if age == settings["green_from"]:
                    active["box_known_at"] = bar["available_at"]
                maturity[_row_key(bar)].update(
                    display_phase_id=active["display_phase_id"], phase_age=age,
                    maturity_stage=stage, maturity_color=COLORS[stage])
            previous = bar
        finish(reason="active_right_edge" if case_id == last_case else "case_boundary")

    visible, visible_by_case = [], {}
    for bar in visible_view["bars"]:
        # Reject stale or hand-assembled view coordinates, rather than shifting
        # colors onto another bar. Validate its close before any price fields.
        if _utc(bar["available_at"]) > cutoff:
            raise ValueError("Видимая свеча ещё не закрыта на выбранный момент.")
        key = _row_key(bar)
        if key not in full_by_key:
            raise ValueError("Видимая свеча отсутствует в закрытой истории.")
        full_bar = full_by_key[key][0]
        if any(bar[field] != full_bar[field] for field in
               ("index", "time", "available_at", "open", "high", "low", "close")):
            raise ValueError("Видимая свеча не соответствует исходной закрытой истории.")
        if bar.get("contract", "") != full_bar.get("contract", ""):
            raise ValueError("Контракт видимой свечи не соответствует исходной истории.")
        visible.append(dict(maturity[key]))
        visible_by_case.setdefault(bar["case_id"], []).append(bar)

    clipped_phases = []
    for phase in phases:
        included = [bar for bar in visible_by_case.get(phase["case_id"], [])
                    if phase["source_start_idx"] <= bar["source_index"] <= phase["source_end_idx"]]
        if not included:
            continue
        first, last = included[0], included[-1]
        item = {key: value for key, value in phase.items() if key != "owner"}
        item.update(start_idx=first["index"], end_idx=last["index"],
                    start_available_at=first["available_at"], end_available_at=last["available_at"],
                    start_time=first["time"], end_time=last["time"],
                    clipped_left=first["source_index"] > phase["source_start_idx"],
                    clipped_right=last["source_index"] < phase["source_end_idx"],
                    visible_confirmed_closes=len(included))
        clipped_phases.append(item)
    clipped_phases.sort(key=lambda item: _utc(item["start_available_at"]))
    return {"rows": visible, "phases": clipped_phases,
            "boxes": [dict(phase) for phase in clipped_phases if phase["stage"] == "green"],
            "settings": settings}
