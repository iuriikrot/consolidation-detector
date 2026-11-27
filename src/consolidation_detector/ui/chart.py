"""Causal product projections over real, fully calculated contract prefixes.

Display cropping never changes detector coverage or the original bar indices.
The historical anchor is optional; only published consolidating closes are green.
"""

from decimal import Decimal
from html import escape

import altair as alt
import pandas as pd

from .validation import _coverage_states, _utc, closed_bars, coverage_for_case
from .validation import COLORS, STATES
from .projection import indexed_visible_states as visible_states


def _transition_record(previous, bar):
    """Keep the bar start separate from the close which made a roll observable."""
    old, new = previous.get("contract", ""), bar.get("contract", "")
    return {"index": bar["index"], "time": bar["time"],
            "available_at": bar["available_at"],
            "time_label": str(bar["time"]), "available_at_label": str(bar["available_at"]),
            "prev_contract": old, "contract": new,
            "transition_label": f"{old} → {new}" if old != new else f"Новый участок: {new}"}


def _contract_transitions(bars):
    """Actual already-closed roll bars, never a replacement at a cropped left edge."""
    return [_transition_record(previous, bar) for previous, bar in zip(bars, bars[1:])
            if previous.get("contract", "") != bar.get("contract", "")]


def project_case(case, as_of, *, visible_start=None, visible_end=None, history_limit=300):
    """Whitelist the closed prefix first, then crop prices and published states."""
    if history_limit is not None and (isinstance(history_limit, bool)
                                     or not isinstance(history_limit, int) or history_limit < 1):
        raise ValueError("Число показываемых свечей должно быть положительным.")
    past = visible_states(case["states"], case["bars"], as_of)
    by_index = {item["idx"]: item for item in past}
    phase_origins = {}
    for item in past:
        if item["state"] == "consolidating":
            phase_origins.setdefault(item["phase_id"], item)
    # Preserve exclusive API bounds finer than one microsecond. The frozen
    # display helper returns Python datetimes, which would truncate end=close+1ns.
    if visible_start is not None: _utc(visible_start)
    if visible_end is not None: _utc(visible_end)
    start = pd.Timestamp(visible_start).tz_convert("UTC") if visible_start is not None else None
    end = pd.Timestamp(visible_end).tz_convert("UTC") if visible_end is not None else None
    closed = closed_bars(case["bars"], as_of)
    all_by_index = {bar["index"]: bar for bar in closed}
    bars = [bar for bar in closed
            if (start is None or pd.Timestamp(bar["available_at"]) >= start)
            and (end is None or pd.Timestamp(bar["available_at"]) < end)]
    if history_limit is not None:
        bars = bars[-history_limit:]
    states = [by_index[bar["index"]] for bar in bars]
    by_close = {bar["available_at"]: bar for bar in closed}
    states = [({**state, "anchor_contract": by_close[state["candidate_known_at"]]["contract"]}
               if state["episode_id"] is not None
               and "contract" in by_close[state["candidate_known_at"]] else state)
              for state in states]
    statuses = _coverage_states(bars, coverage_for_case(case))
    phases = []
    for state, status in zip(states, statuses):
        if state["state"] != "consolidating" or status != "calculated":
            continue
        contract = all_by_index[state["idx"]].get("contract", case.get("contract", ""))
        if (phases and phases[-1]["phase_id"] == state["phase_id"]
                and phases[-1]["episode_id"] == state["episode_id"]
                and phases[-1]["contract"] == contract
                and phases[-1]["end_idx"] + 1 == state["idx"]):
            phases[-1].update(end_idx=state["idx"], end_available_at=state["available_at"])
        else:
            origin = phase_origins[state["phase_id"]]
            lookback = origin["current_lookback"]
            witness_index = origin["idx"] - lookback + 1
            phases.append({
                "product": case["product"],
                "contract": all_by_index[origin["idx"]].get("contract", case.get("contract", "")),
                "case_id": case["id"], "stream_id": case.get("stream_id", case["id"]),
                "episode_id": state["episode_id"], "phase_id": state["phase_id"],
                "candidate_known_at": state["candidate_known_at"],
                "first_confirmation_at": state["first_confirmation_at"],
                "phase_known_at": state["phase_known_at"],
                "start_idx": state["idx"], "end_idx": state["idx"],
                "start_available_at": state["available_at"], "end_available_at": state["available_at"],
                "anchor_low": state["anchor_low"], "anchor_high": state["anchor_high"],
                "phase_band_low": origin["current_low"], "phase_band_high": origin["current_high"],
                "phase_lookback": lookback,
                "witness_start_time": all_by_index[witness_index]["time"],
            })
    for phase in phases:
        phase["confirmed_closes"] = phase["end_idx"] - phase["start_idx"] + 1
    result = {"bars": bars, "states": states, "phases": phases, "coverage": statuses,
              "current": states[-1] if states else None}
    if case.get("price_mode") == "continuous":
        result["price_mode"] = "continuous"
        visible_indices = {bar["index"] for bar in bars}
        result["contract_transitions"] = [row for row in _contract_transitions(closed)
                                          if row["index"] in visible_indices]
    return result


def compose_view(cases, as_of, *, visible_start=None, visible_end=None, history_limit=300,
                 contract=None):
    """Compose the causal prefix, then optionally filter actual displayed contracts.

    A continuous-price case retains each candle's real contract. Filtering and
    display cropping preserve its original calculation coverage and phase clocks.
    """
    if history_limit is not None and (isinstance(history_limit, bool)
                                     or not isinstance(history_limit, int) or history_limit < 1):
        raise ValueError("Число показываемых свечей должно быть положительным.")
    rows, phases, transitions, offset, continuous = [], [], [], 0, False
    for case in sorted(cases, key=lambda item: (_utc(item["bars"][0]["available_at"]), item["id"])):
        continuous |= case.get("price_mode") == "continuous"
        projected = project_case(case, as_of, visible_start=visible_start,
                                 visible_end=visible_end, history_limit=None)
        for bar, state, status in zip(projected["bars"], projected["states"], projected["coverage"]):
            actual_contract = bar.get("contract", case.get("contract", ""))
            bar = {**bar, "index": bar["index"] + offset, "source_index": bar["index"],
                   "case_id": case["id"], "contract": actual_contract}
            state = {**state, "idx": state["idx"] + offset, "case_id": case["id"],
                     "contract": actual_contract}
            for key in ("seed_start_idx", "seed_end_idx"):
                if state.get(key) is not None:
                    state[key] += offset
            rows.append((bar, state, status))
        for phase in projected["phases"]:
            phases.append({**phase, "source_start_idx": phase["start_idx"],
                           "source_end_idx": phase["end_idx"],
                           "start_idx": phase["start_idx"] + offset,
                           "end_idx": phase["end_idx"] + offset})
        transitions.extend({**row, "index": row["index"] + offset}
                           for row in projected.get("contract_transitions", []))
        offset += len(case["bars"])
    rows.sort(key=lambda row: _utc(row[0]["available_at"]))
    if any(_utc(left[0]["available_at"]) >= _utc(right[0]["available_at"])
           for left, right in zip(rows, rows[1:])):
        raise ValueError("Контрактные участки содержат повторяющиеся закрытия.")
    result = {"bars": [row[0] for row in rows], "states": [row[1] for row in rows],
              "coverage": [row[2] for row in rows], "phases": phases,
              "current": rows[-1][1] if rows else None}
    if continuous:
        result["price_mode"] = "continuous"
        by_index = {row["index"]: row for row in transitions}
        for row in _contract_transitions(result["bars"]):
            by_index.setdefault(row["index"], row)
        result["contract_transitions"] = sorted(by_index.values(), key=lambda row: row["index"])
    return crop_view(result, history_limit, contract=contract)


def crop_view(view, history_limit, *, contract=None):
    """Filter and crop validated rows without changing their history or clocks."""
    if history_limit is not None and (isinstance(history_limit, bool)
                                     or not isinstance(history_limit, int) or history_limit < 1):
        raise ValueError("Число показываемых свечей должно быть положительным.")
    rows = list(zip(view["bars"], view["states"], view["coverage"]))
    if contract is not None:
        if not isinstance(contract, str) or not contract.strip():
            raise ValueError("Фильтр контракта должен быть непустой строкой.")
        rows = [row for row in rows if row[0].get("contract", "") == contract]
    if history_limit is not None:
        rows = rows[-history_limit:]
    by_index = {bar["index"]: bar for bar, _, _ in rows}
    clipped = []
    for phase in view["phases"]:
        indices = [index for index in by_index if phase["start_idx"] <= index <= phase["end_idx"]]
        if not indices:
            continue
        first, last = min(indices), max(indices)
        clipped.append({**phase, "start_idx": first, "end_idx": last,
                        "source_start_idx": by_index[first]["source_index"],
                        "source_end_idx": by_index[last]["source_index"],
                        "start_available_at": by_index[first]["available_at"],
                        "end_available_at": by_index[last]["available_at"],
                        "confirmed_closes": len(indices)})
    clipped.sort(key=lambda phase: _utc(phase["start_available_at"]))
    result = {"bars": [row[0] for row in rows], "states": [row[1] for row in rows],
              "coverage": [row[2] for row in rows], "phases": clipped,
              "current": rows[-1][1] if rows else None}
    if view.get("price_mode") == "continuous":
        result["price_mode"] = "continuous"
        result["contract_transitions"] = [row for row in view.get("contract_transitions", [])
                                          if row["index"] in by_index]
    return result


def price_precision(view):
    precision = max(2, min(10, max(-Decimal(str(bar[key])).as_tuple().exponent
                                 for bar in view["bars"] for key in ("open", "high", "low", "close"))))
    if view.get("price_mode") != "continuous":
        return precision
    # Adjustment arithmetic can introduce long binary64 decimal tails. Keep
    # continuous-price labels within the fixed chart gutter; source values and
    # exports retain their full precision. Small FX prices need more decimals.
    largest = max(bar[key] for bar in view["bars"] for key in ("open", "high", "low", "close"))
    integer_digits = max(1, Decimal(str(largest)).adjusted() + 1)
    cap = 9 if largest < 1 else max(2, 8 - integer_digits)
    return min(precision, cap)


def interactive_chart(view, *, show_candidates=False):
    """A local Vega-Lite chart over whitelisted causal rows, with x pan/zoom."""
    if not view["bars"]:
        raise ValueError("Нет закрытых свечей.")
    precision = price_precision(view)
    number_format = f".{precision}f"
    continuous = view.get("price_mode") == "continuous"
    price_title = "Скорректированная цена" if continuous else "Исходная цена"
    cell_width = max(.05, min(12., 900 / len(view["bars"])))
    rows, confirmed, anchors, boundaries = [], [], [], []
    if continuous:
        boundaries.extend(view.get("contract_transitions", _contract_transitions(view["bars"])))
    boundary_indices = {row["index"] for row in boundaries}
    for position, (bar, state, status) in enumerate(zip(view["bars"], view["states"], view["coverage"])):
        row = {key: bar[key] for key in ("open", "high", "low", "close", "time", "available_at")}
        # Vega converts the temporal x field to milliseconds. Keep a separate
        # nominal label so hover text preserves the real readable UTC clock.
        row["available_at_label"] = str(bar["available_at"])
        row.update(contract=bar.get("contract", ""), state=STATES[state["state"]],
                   state_code=state["state"], calculated=status == "calculated",
                   body_low=min(bar["open"], bar["close"]), body_high=max(bar["open"], bar["close"]),
                   up=bar["close"] >= bar["open"],
                   first_confirmation_at=state["first_confirmation_at"],
                   phase_known_at=state["phase_known_at"], phase_id=state["phase_id"],
                   state_color=(COLORS[state["state"]] if status == "calculated" and
                                (show_candidates or state["state"] == "consolidating") else "#eef2f6"))
        rows.append(row)
        if state["state"] == "consolidating" and status == "calculated":
            confirmed.append({"available_at": bar["available_at"], "available_at_label": str(bar["available_at"]),
                              "phase_known_at": state["phase_known_at"],
                              "first_confirmation_at": state["first_confirmation_at"],
                              "phase_id": state["phase_id"], "contract": bar.get("contract", "")})
        if (show_candidates and state["episode_id"] is not None
                and state.get("anchor_contract", bar.get("contract", "")) == bar.get("contract", "")):
            anchors.append({"available_at": bar["available_at"],
                            "anchor_low": state["anchor_low"], "anchor_high": state["anchor_high"],
                            "candidate_known_at": state["candidate_known_at"]})
        if position and (bar.get("case_id") != view["bars"][position - 1].get("case_id")
                         or bar.get("contract", "") != view["bars"][position - 1].get("contract", "")):
            if not continuous:
                boundaries.append({"available_at": bar["available_at"], "contract": bar.get("contract", "")})
            elif bar["index"] not in boundary_indices:
                boundaries.append(_transition_record(view["bars"][position - 1], bar))
    tooltip = [alt.Tooltip("contract:N", title="Контракт"),
               alt.Tooltip("available_at_label:N", title="Закрытие UTC"),
               *[alt.Tooltip(f"{key}:Q", title=key.upper(), format=number_format)
                 for key in ("open", "high", "low", "close")],
               alt.Tooltip("state:N", title="Состояние"),
               alt.Tooltip("first_confirmation_at:N", title="Первое подтверждение UTC"),
               alt.Tooltip("phase_known_at:N", title="Фаза известна с UTC")]
    base = alt.Chart().encode(
        x=alt.X("available_at:T", title="Закрытие свечи · UTC", scale=alt.Scale(type="utc"),
                axis=alt.Axis(format="%d.%m %H:%M", labelOverlap=True)), tooltip=tooltip)
    colors = alt.condition(alt.datum.up, alt.value("#334155"), alt.value("#9f1239"))
    wick = base.mark_rule().encode(y=alt.Y("low:Q", title=price_title, scale=alt.Scale(zero=False),
                                          axis=alt.Axis(format=number_format)),
                                   y2="high:Q", color=colors)
    bodies = base.mark_bar(size=max(.4, min(12., 800 / len(rows)))).encode(
        y=alt.Y("body_low:Q", title=price_title, scale=alt.Scale(zero=False),
                axis=alt.Axis(format=number_format)), y2="body_high:Q", color=colors)
    green = alt.Chart(alt.Data(values=confirmed)).mark_rect(color="#0f766e", opacity=.12, width=cell_width).encode(
        x=alt.X("available_at:T", scale=alt.Scale(type="utc")),
        tooltip=[alt.Tooltip("available_at_label:N", title="Подтверждённое закрытие UTC"),
                 alt.Tooltip("phase_known_at:N", title="Фаза известна с UTC")])
    layers = [green]
    if anchors:
        layers.append(alt.Chart(alt.Data(values=anchors)).mark_rect(
            fillOpacity=0, stroke="#64748b", strokeDash=[4, 3], strokeOpacity=.5, width=cell_width).encode(
                x=alt.X("available_at:T", scale=alt.Scale(type="utc")),
                y=alt.Y("anchor_low:Q", scale=alt.Scale(zero=False)), y2="anchor_high:Q",
                tooltip=[alt.Tooltip("candidate_known_at:N", title="CDF-кандидат опубликован UTC")]))
    layers.extend([wick, bodies])
    if boundaries:
        boundary_tooltip = ([alt.Tooltip("prev_contract:N", title="Предыдущий контракт"),
                             alt.Tooltip("contract:N", title="Новый контракт"),
                             alt.Tooltip("time_label:N", title="Начало первой новой свечи UTC"),
                             alt.Tooltip("available_at_label:N", title="Первое закрытие · переход виден с UTC")]
                            if continuous else [alt.Tooltip("contract:N", title="Новый контрактный участок")])
        layers.append(alt.Chart(alt.Data(values=boundaries)).mark_rule(
            color="#64748b", strokeDash=[3, 4]).encode(
                x=alt.X("available_at:T", scale=alt.Scale(type="utc")),
                tooltip=boundary_tooltip))
        if continuous:
            positions = {bar["index"]: position for position, bar in enumerate(view["bars"])}
            transitions = [row for row in boundaries if row["prev_contract"] != row["contract"]]
            for align, dx, right_half in (("left", 6, False), ("right", -6, True)):
                labels = [row for row in transitions
                          if (positions[row["index"]] >= len(view["bars"]) / 2) == right_half]
                if labels:
                    layers.append(alt.Chart(alt.Data(values=labels)).mark_text(
                        align=align, baseline="top", dx=dx, dy=5, fontSize=11,
                        fontWeight=600, color="#475569", clip=True).encode(
                            x=alt.X("available_at:T", scale=alt.Scale(type="utc")),
                            y=alt.value(0), text=alt.Text("transition_label:N"), tooltip=boundary_tooltip))
    pan_zoom = alt.selection_interval(name="cdf_pan_zoom", bind="scales", encodings=["x"])
    candles = alt.layer(*layers).properties(height=380).add_params(pan_zoom)
    timeline = alt.Chart().mark_rect(width=cell_width).encode(
        x=alt.X("available_at:T", title="UTC", scale=alt.Scale(type="utc")),
        color=alt.Color("state_color:N", scale=None, legend=None), tooltip=tooltip).properties(height=24)
    # Streamlit's generic nested-composition fallback uses ``pad`` and assigns
    # the full container width to each plotting area. Axes then overflow that
    # width. Our two vertically stacked views share one x scale and have no
    # horizontal/faceted composition: native fit-x includes those decorations
    # in the available width while retaining both views and the x interaction.
    return alt.vconcat(candles, timeline, spacing=4, data=alt.Data(values=rows)).properties(
        autosize=alt.AutoSizeParams(type="fit-x", contains="padding", resize=True),
    ).resolve_scale(x="shared").configure_view(stroke=None)


def render_product_chart(view, *, show_candidates=False):
    """Render every requested close, including an uncapped all-history view."""
    bars, states = view["bars"], view["states"]
    if not bars:
        raise ValueError("На выбранный момент в интервале нет закрытых свечей.")
    low, high = min(bar["low"] for bar in bars), max(bar["high"] for bar in bars)
    padding = max((high - low) * .06, abs(high) * .0001, .00001)
    precision = price_precision(view)
    low, high = low - padding, high + padding
    y = lambda price: 412 - (price - low) / (high - low) * 382
    step = 1086 / len(bars)
    offsets = {bar["index"]: position for position, bar in enumerate(bars)}
    continuous = view.get("price_mode") == "continuous"
    transition_by_index = ({row["index"]: row for row in
                            view.get("contract_transitions", _contract_transitions(bars))}
                           if continuous else {})
    aria = "Скорректированные OHLC и подтверждённые состояния" if continuous else "Исходные OHLC и подтверждённые состояния"
    markup = [
        '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 1200 480" '
        f'role="img" aria-label="{aria}" '
        'style="width:100%;height:auto;background:#f8fafc;border-radius:8px">',
        '<style>text{font-family:system-ui,sans-serif;fill:#475569;font-size:12px}</style>',
    ]
    for level in range(5):
        price = low + (high - low) * level / 4
        position = y(price)
        markup.append(f'<line x1="90" x2="1176" y1="{position:.2f}" y2="{position:.2f}" '
                      'stroke="#e2e8f0"/>')
        markup.append(f'<text x="82" y="{position + 4:.2f}" text-anchor="end">{price:.{precision}f}</text>')
    for position, status in enumerate(view["coverage"]):
        if status != "calculated":
            label = "Прогрев" if status == "warmup" else "Не рассчитано"
            markup.append(f'<g class="coverage-{status}"><title>{label}</title>'
                          f'<rect x="{90 + position * step:.2f}" y="30" width="{step + .02:.2f}" '
                          'height="382" fill="#cbd5e1" fill-opacity="0.22"/></g>')
    if show_candidates:
        anchors = {}
        anchor_states = [state for bar, state in zip(bars, states)
                         if state["episode_id"] is not None
                         and state.get("anchor_contract", bar.get("contract", "")) == bar.get("contract", "")]
        for state in anchor_states:
            anchors.setdefault((state.get("case_id"), state["episode_id"]), state)
        for identifier, state in anchors.items():
            positions = [offsets[item["idx"]] for item in anchor_states
                         if (item.get("case_id"), item["episode_id"]) == identifier]
            # The gray band starts at the first published state in this view;
            # its historical seed does not become a signal in the past.
            left, right = min(positions), max(positions)
            title = f"Исходный CDF-якорь; опубликован {state['candidate_known_at']}"
            markup.append(f'<g class="raw-anchor"><title>{escape(title)}</title>'
                          f'<rect x="{90 + left * step:.2f}" y="{y(state["anchor_high"]):.2f}" '
                          f'width="{(right - left + 1) * step:.2f}" '
                          f'height="{max(y(state["anchor_low"]) - y(state["anchor_high"]), .5):.2f}" '
                          'fill="none" stroke="#64748b" stroke-dasharray="4 3"/></g>')
    for phase in view["phases"]:
        title = (f"Подтверждено: {phase['start_available_at']} — {phase['end_available_at']} | "
                 f"Фаза известна с {phase['phase_known_at']}")
        markup.append(f'<g class="confirmed-phase" data-start-idx="{phase["start_idx"]}" '
                      f'data-end-idx="{phase["end_idx"]}"><title>{escape(title)}</title>'
                      f'<rect x="{90 + offsets[phase["start_idx"]] * step:.2f}" y="30" '
                      f'width="{(phase["end_idx"] - phase["start_idx"] + 1) * step:.2f}" '
                      'height="382" fill="#0f766e" fill-opacity="0.12"/></g>')
    for position, bar in enumerate(bars):
        x = 90 + (position + .5) * step
        color = "#334155" if bar["close"] >= bar["open"] else "#9f1239"
        title = (f"{bar.get('contract', '')} | {bar['time']} | закрытие {bar['available_at']} | "
                 f"O {bar['open']} H {bar['high']} L {bar['low']} C {bar['close']}")
        top, bottom = sorted((y(bar["open"]), y(bar["close"])))
        width = max(step * .65, .2)
        markup.append(f'<g class="candle"><title>{escape(title)}</title>'
                      f'<line x1="{x:.2f}" x2="{x:.2f}" y1="{y(bar["high"]):.2f}" '
                      f'y2="{y(bar["low"]):.2f}" stroke="{color}" stroke-width="0.8"/>'
                      f'<rect x="{x - width / 2:.2f}" y="{top:.2f}" width="{width:.2f}" '
                      f'height="{max(bottom - top, .7):.2f}" fill="{color}"/></g>')
        adjacent_boundary = position and (bar.get("case_id") != bars[position - 1].get("case_id")
                                          or bar.get("contract", "") != bars[position - 1].get("contract", ""))
        if adjacent_boundary or bar["index"] in transition_by_index:
            if continuous:
                transition = transition_by_index.get(bar["index"])
                if transition is None:
                    transition = _transition_record(bars[position - 1], bar)
                title = (f"{transition['transition_label']} | Начало первой новой свечи UTC: "
                         f"{transition['time']} | Первое закрытие; переход виден с UTC: "
                         f"{transition['available_at']}")
                boundary_x = 90 + (position + .5) * step
                markup.append(f'<g class="contract-boundary" data-known-at="{escape(str(transition["available_at"]))}">'
                              f'<title>{escape(title)}</title><line x1="{boundary_x:.2f}" x2="{boundary_x:.2f}" '
                              'y1="30" y2="412" stroke="#64748b" stroke-dasharray="3 4"/>')
                if transition["prev_contract"] != transition["contract"]:
                    right_half = position >= len(bars) / 2
                    label_x = boundary_x - 6 if right_half else boundary_x + 6
                    anchor = "end" if right_half else "start"
                    markup.append(f'<text class="contract-transition-label" x="{label_x:.2f}" y="38" '
                                  f'text-anchor="{anchor}" dominant-baseline="hanging" '
                                  'style="font-size:11px;font-weight:600">'
                                  f'{escape(transition["transition_label"])}</text>')
                markup.append('</g>')
            else:
                markup.append(f'<g class="contract-boundary"><title>Новый контрактный участок: '
                              f'{escape(str(bar.get("contract", "")))}</title>'
                              f'<line x1="{90 + position * step:.2f}" x2="{90 + position * step:.2f}" '
                              'y1="30" y2="412" stroke="#64748b" stroke-dasharray="3 4"/></g>')
    for position in sorted({0, len(bars) // 2, len(bars) - 1}):
        stamp = _utc(bars[position]["available_at"])
        anchor = "start" if position == 0 else "end" if position == len(bars) - 1 else "middle"
        markup.append(f'<text x="{90 + (position + .5) * step:.2f}" y="438" '
                      f'text-anchor="{anchor}">{stamp:%d.%m.%Y %H:%M}</text>')
    price_label = "скорректированные OHLC" if continuous else "исходные цены OHLC"
    markup.append(f'<text x="90" y="464">UTC · {price_label} · зелёный: подтверждённые закрытия</text></svg>')
    return "".join(markup)


def render_product_timeline(view, *, show_candidates=False):
    bars, states = view["bars"], view["states"]
    if not bars:
        raise ValueError("Нет закрытых свечей.")
    step = 1086 / len(bars)
    markup = ['<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 1200 104" '
              'role="img" aria-label="Опубликованные состояния по закрытиям" '
              'style="width:100%;height:auto;background:#f8fafc;border-radius:8px">',
              '<style>text{font-family:system-ui,sans-serif;fill:#475569;font-size:12px}</style>',
              '<text x="90" y="18">Подтверждённые состояния на закрытиях</text>']
    for position, (state, status) in enumerate(zip(states, view["coverage"])):
        color = (COLORS[state["state"]] if status == "calculated" and
                 (show_candidates or state["state"] == "consolidating") else "#eef2f6")
        title = f"{state['available_at']} | {STATES[state['state']]}"
        markup.append(f'<g class="state-cell state-{state["state"]}"><title>{escape(title)}</title>'
                      f'<rect x="{90 + position * step:.2f}" y="28" width="{step + .02:.2f}" '
                      f'height="26" fill="{color}"/></g>')
    dates = {bar["available_at"]: position for position, bar in enumerate(bars)}
    markers = set()
    for state in states:
        for field, label, color in (("first_confirmation_at", "Первое подтверждение", "#0f766e"),
                                    ("candidate_known_at", "CDF-кандидат", "#64748b")):
            if field == "candidate_known_at" and not show_candidates:
                continue
            stamp = state[field]
            key = state["episode_id"], field
            if stamp not in dates or key in markers:
                continue
            markers.add(key)
            x = 90 + (dates[stamp] + .5) * step
            markup.append(f'<g class="state-marker {field}"><title>{label}: {escape(stamp)}</title>'
                          f'<line x1="{x:.2f}" x2="{x:.2f}" y1="24" y2="82" '
                          f'stroke="{color}" stroke-width="2"/></g>')
    markup.append('</svg>')
    return "".join(markup)
