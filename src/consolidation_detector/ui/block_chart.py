"""One causal 12.1 full-block outline over unchanged v12 candle colours.

Historical formation and unconfirmed bridges occupy a separate subtle strip.
Their later membership never rewrites the state published on an earlier close.
SVG export uses the dense trading axis, as in the existing standalone viewer.
"""

from copy import deepcopy
from xml.etree import ElementTree as ET

import altair as alt
import pandas as pd

from .chart import price_precision
from .traffic_chart import (
    _plot_clip, _retain_inline, _svg, _tag,
    interactive_traffic_chart, render_traffic_chart,
)


BLUE = "#2563eb"
STATUS_LABELS = {"active": "Наблюдается", "accepted": "Принят",
                 "rejected": "Отклонён", "censored": "Наблюдение прервано"}
ROLE_LABELS = {"formation": "Историческая часть до обнаружения",
               "bridge": "Пауза подтверждения внутри блока"}
ROLE_COLORS = {"formation": "#cbd5e1", "bridge": "#64748b"}


def _domain(view):
    low = min(bar["low"] for bar in view["bars"])
    high = max(bar["high"] for bar in view["bars"])
    padding = max((high - low) * .06, abs(high) * .0001, .00001)
    return low - padding, high + padding


def _coordinates(view, calendar_axis):
    positions = {bar["index"]: i for i, bar in enumerate(view["bars"])}
    clocks = [pd.Timestamp(bar["available_at"]) for bar in view["bars"]]
    half = None
    if calendar_axis:
        durations = [b - a for a, b in zip(clocks, clocks[1:]) if b > a]
        durations += [pd.Timestamp(bar["available_at"]) - pd.Timestamp(bar["time"])
                      for bar in view["bars"]]
        half = min(value for value in durations if value > pd.Timedelta(0)) / 2

    def edges(start, end):
        a, b = positions[start], positions[end]
        return ((clocks[a] - half).isoformat(), (clocks[b] + half).isoformat()) if calendar_axis else (a - .5, b + .5)

    def clock(index):
        position = positions[index]
        return clocks[position].isoformat() if calendar_axis else position

    return positions, edges, clock


def _values(box):
    reasons = box.get("rejection_reasons") or []
    return {
        "block_id": box["block_id"], "contract": box["contract"],
        "status": box["status"], "status_label": STATUS_LABELS[box["status"]],
        "full_start_utc": str(box["start_time"]),
        "first_close_utc": str(box["start_available_at"]),
        "full_end_utc": str(box["end_available_at"]),
        "detected_at": str(box["detected_at"]), "end_known_at": box.get("end_known_at"),
        "block_low": box["low"], "block_high": box["high"],
        "reference_low": box["reference_low"], "reference_high": box["reference_high"],
        "observed_bars": box["observed_bars"], "visible_bars": box["visible_bars"],
        "confirmed_closes": box["confirmed_closes"], "bridge_closes": box["bridge_closes"],
        "formation_closes": box["formation_closes"],
        "clipped_left_label": "Да" if box["clipped_left"] else "Нет",
        "clipped_right_label": "Да" if box["clipped_right"] else "Нет",
        "rejection_reasons": ", ".join(str(value) for value in reasons),
        "end_reason": box.get("end_reason") or box.get("censor_reason"),
    }


def _tooltip(precision):
    fields = (
        ("contract", "nominal", "Контракт"), ("status_label", "nominal", "Полный блок"),
        ("full_start_utc", "nominal", "Начало первой свечи UTC"),
        ("first_close_utc", "nominal", "Первое закрытие блока UTC"),
        ("detected_at", "nominal", "Обнаружен на закрытии UTC"),
        ("full_end_utc", "nominal", "Последняя включённая свеча UTC"),
        ("end_known_at", "nominal", "Окончание стало известно UTC"),
        ("block_low", "quantitative", "Низ полной рамки"),
        ("block_high", "quantitative", "Верх полной рамки"),
        ("observed_bars", "quantitative", "Свечей в полном блоке"),
        ("visible_bars", "quantitative", "Свечей показано"),
        ("formation_closes", "quantitative", "Историческая часть"),
        ("confirmed_closes", "quantitative", "Подтверждённых закрытий v12"),
        ("bridge_closes", "quantitative", "Свечей паузы"),
        ("clipped_left_label", "nominal", "Начало за левым краем"),
        ("clipped_right_label", "nominal", "Конец за правым краем"),
        ("end_reason", "nominal", "Причина остановки наблюдения"),
        ("rejection_reasons", "nominal", "Причины отклонения"),
    )
    return [{"field": field, "type": kind, "title": title,
             **({"format": f".{precision}f"} if field in
                ("block_low", "block_high", "reference_low", "reference_high") else {})}
            for field, kind, title in fields]


def _svg_tooltip(box, precision):
    text = (f"Полный блок | {box['contract']} | {STATUS_LABELS[box['status']]} | "
            f"Начало первой свечи UTC: {box['start_time']} | "
            f"Первое закрытие блока UTC: {box['start_available_at']} | "
            f"Обнаружен на закрытии UTC: {box['detected_at']} | "
            f"Последняя включённая свеча UTC: {box['end_available_at']} | "
            f"Рамка: {box['low']:.{precision}f} — {box['high']:.{precision}f} | "
            f"Свечей: {box['observed_bars']}; показано: {box['visible_bars']}; "
            f"история: {box['formation_closes']}; подтверждено v12: {box['confirmed_closes']}; "
            f"пауза: {box['bridge_closes']} | Начало за левым краем: {'да' if box['clipped_left'] else 'нет'}")
    if box.get("end_known_at") is not None:
        text += f" | Окончание стало известно UTC: {box['end_known_at']}"
    if box.get("rejection_reasons"):
        text += " | Причины отклонения: " + ", ".join(str(value) for value in box["rejection_reasons"])
    if box.get("end_reason") or box.get("censor_reason"):
        text += f" | Причина остановки наблюдения: {box.get('end_reason') or box.get('censor_reason')}"
    return text


def _style(status):
    return ({"color": "#94a3b8", "opacity": .65} if status == "rejected" else
            {"color": "#64748b"} if status == "censored" else {"color": BLUE})


def interactive_block_chart(view, traffic, blocks, *, calendar_axis=False,
                            show_candidates=False, candidates=None):
    """Render full blocks once, with discovery clocks and unchanged v12 colours."""
    base = interactive_traffic_chart(view, traffic, calendar_axis=calendar_axis,
                                     show_candidates=show_candidates, candidates=candidates,
                                     phase_frames=False)
    spec = base.to_dict()
    layers = spec["vconcat"][0]["layer"]
    wick = next(layer["encoding"] for layer in layers
                if layer.get("encoding", {}).get("y", {}).get("field") == "low")
    positions, edges, clock = _coordinates(view, calendar_axis)
    price_domain = list(_domain(view))
    # The same visible-price domain is used by SVG. A cropped historical range
    # keeps its true bounds and is clipped rather than silently recomputed.
    price_scale = {"zero": False, "nice": False, "domain": price_domain}
    for layer in layers:
        y = layer.get("encoding", {}).get("y")
        if isinstance(y, dict) and y.get("type") == "quantitative":
            y["scale"] = deepcopy(price_scale)
    x = deepcopy(wick["x"])
    x.update(field="block_left", type="temporal" if calendar_axis else "quantitative")
    x["scale"] = ({"type": "utc"} if calendar_axis else
                  {"type": "linear", "domain": [-.5, len(view["bars"]) - .5],
                   "zero": False, "nice": False})
    tooltip = _tooltip(price_precision(view))
    for status in ("active", "accepted", "rejected", "censored"):
        selected = [box for box in blocks["boxes"] if box["status"] == status]
        if not selected:
            continue
        rows = []
        for box in selected:
            left, right = edges(box["start_idx"], box["end_idx"])
            rows.append({**_values(box), "block_left": left, "block_right": right})
        mark = {"type": "rect", "fillOpacity": 0, "strokeWidth": 1.7, "clip": True,
                "stroke": _style(status)["color"]}
        if status in ("active", "censored"):
            mark["strokeDash"] = [5, 3]
        if status == "rejected":
            mark["strokeOpacity"] = .65
        layers.append({"data": {"values": rows}, "mark": mark, "encoding": {
            "x": deepcopy(x), "x2": {"field": "block_right"},
            "y": {**deepcopy(wick["y"]), "field": "block_low", "scale": deepcopy(price_scale)},
            "y2": {"field": "block_high"}, "tooltip": deepcopy(tooltip)}})
    if blocks["markers"]:
        rows = [{**_values(marker), "block_discovery_x": clock(marker["index"]),
                 "marker_price": marker["marker_price"]} for marker in blocks["markers"]]
        layers.append({"data": {"values": rows},
            "mark": {"type": "point", "shape": "diamond", "filled": True, "size": 65,
                     "color": BLUE, "stroke": "white", "strokeWidth": 1, "clip": True},
            "encoding": {"x": {**deepcopy(x), "field": "block_discovery_x"},
                         "y": {**deepcopy(wick["y"]), "field": "marker_price", "scale": deepcopy(price_scale)},
                         "tooltip": deepcopy(tooltip)}})
    span_rows = []
    for span in blocks["spans"]:
        if span["role"] not in ROLE_LABELS:
            continue
        left, right = edges(span["start_idx"], span["end_idx"])
        span_rows.append({**span, "span_left": left, "span_right": right,
                          "role_label": ROLE_LABELS[span["role"]], "role_color": ROLE_COLORS[span["role"]]})
    if span_rows:
        strip_x = {**deepcopy(x), "field": "span_left", "axis": None, "title": None}
        spec["vconcat"].append({"height": 10, "data": {"values": span_rows},
            "mark": {"type": "rect", "opacity": .55, "clip": True},
            "encoding": {"x": strip_x, "x2": {"field": "span_right"},
                "color": {"field": "role_color", "type": "nominal", "scale": None, "legend": None},
                "tooltip": [{"field": "role_label", "type": "nominal", "title": "Часть полного блока"},
                            {"field": "detected_at", "type": "nominal", "title": "Блок обнаружен UTC"}]}})
    result = alt.VConcatChart.from_dict(spec)
    _retain_inline(result, spec)
    return result


def render_block_chart(view, traffic, blocks, *, show_candidates=False, candidates=None):
    """Dense-axis SVG with the same half-cell edges as the interactive chart."""
    root = ET.fromstring(render_traffic_chart(view, traffic, show_candidates=show_candidates,
                                             candidates=candidates, phase_frames=False))
    for text in root.findall(_tag("text")):
        if text.get("y") == "464":
            text.text = ("UTC · синяя рамка — полный блок · ромб — обнаружение · "
                         "цвет свечей — длительность подтверждения")
    if not blocks["boxes"]:
        return _svg(root)
    clip = _plot_clip(root)
    positions, edges, _clock = _coordinates(view, False)
    low, high = _domain(view)
    step = 1086 / len(view["bars"])
    x = lambda position: 90 + (position + .5) * step
    y = lambda price: 412 - (price - low) / (high - low) * 382
    precision = price_precision(view)
    for box in blocks["boxes"]:
        left, right = edges(box["start_idx"], box["end_idx"])
        group = ET.SubElement(root, _tag("g"), {
            "class": "full-block-frame", "data-block-id": str(box["block_id"]),
            "data-start-idx": str(box["start_idx"]), "data-end-idx": str(box["end_idx"]),
            "data-detected-at": str(box["detected_at"]), "clip-path": clip})
        ET.SubElement(group, _tag("title")).text = _svg_tooltip(box, precision)
        rectangle = {"x": f"{x(left):.2f}", "y": f"{y(box['high']):.2f}",
                     "width": f"{x(right) - x(left):.2f}",
                     "height": f"{max(y(box['low']) - y(box['high']), .7):.2f}",
                     "fill": "none", "stroke": _style(box["status"])["color"], "stroke-width": "1.7"}
        if box["status"] in ("active", "censored"):
            rectangle["stroke-dasharray"] = "5 3"
        if box["status"] == "rejected":
            rectangle["stroke-opacity"] = ".65"
        ET.SubElement(group, _tag("rect"), rectangle)
    for marker in blocks["markers"]:
        px, py = x(positions[marker["index"]]), y(marker["marker_price"])
        group = ET.SubElement(root, _tag("g"), {
            "class": "full-block-discovery", "data-block-id": str(marker["block_id"]),
            "data-known-at": str(marker["detected_at"]), "data-index": str(marker["index"]),
            "clip-path": clip})
        ET.SubElement(group, _tag("title")).text = _svg_tooltip(marker, precision)
        ET.SubElement(group, _tag("polygon"), {
            "points": f"{px:.2f},{py-5:.2f} {px+5:.2f},{py:.2f} {px:.2f},{py+5:.2f} {px-5:.2f},{py:.2f}",
            "fill": BLUE, "stroke": "white", "stroke-width": "1"})
    for span in blocks["spans"]:
        if span["role"] not in ROLE_LABELS:
            continue
        left, right = edges(span["start_idx"], span["end_idx"])
        group = ET.SubElement(root, _tag("g"), {
            "class": "full-block-part " + span["role"], "data-block-id": str(span["block_id"])})
        ET.SubElement(group, _tag("title")).text = (
            f"{ROLE_LABELS[span['role']]} | Блок обнаружен UTC: {span['detected_at']}")
        ET.SubElement(group, _tag("rect"), {
            "x": f"{x(left):.2f}", "y": "448", "width": f"{x(right) - x(left):.2f}",
            "height": "6", "fill": ROLE_COLORS[span["role"]], "fill-opacity": ".55"})
    root.set("aria-label", "Полные блоки, момент обнаружения и исторические состояния v12")
    return _svg(root)
