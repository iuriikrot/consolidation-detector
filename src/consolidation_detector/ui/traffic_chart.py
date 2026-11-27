"""Display-only maturity colours and causal green-phase outlines.

The detector and its original projections remain untouched. Maturity is supplied
by the full-prefix projection; renderers never count the cropped visible rows.
"""

from copy import deepcopy
from xml.etree import ElementTree as ET

import altair as alt
import pandas as pd

from .chart import (
    interactive_chart, render_product_chart, render_product_timeline,
)
from .trading_chart import interactive_trading_chart


STAGE_LABELS = {"red": "Раннее наблюдение", "yellow": "Подтверждение сохраняется",
                "green": "Достигнута выбранная длительность"}
SVG_NS = "http://www.w3.org/2000/svg"


def _rows(view, traffic):
    rows = traffic["rows"]
    if len(rows) != len(view["bars"]):
        raise ValueError("Светофор должен соответствовать показанным свечам.")
    for bar, row in zip(view["bars"], rows):
        if row["index"] != bar["index"] or pd.Timestamp(row["available_at"]) != pd.Timestamp(bar["available_at"]):
            raise ValueError("Координаты светофора не соответствуют свечам.")
    return rows


def _is_confirmed(state, status):
    return state["state"] == "consolidating" and status == "calculated"


def _green_boxes(view, traffic):
    indices = {bar["index"] for bar in view["bars"]}
    return [box for box in traffic["boxes"] if box["stage"] == "green"
            and box["start_idx"] in indices and box["end_idx"] in indices]


def _box_status(box):
    if box["completed"]:
        return "Подтверждение завершено"
    if box.get("censor_reason") not in (None, "active_right_edge"):
        return "Окончание фазы неизвестно: наблюдение прервано"
    return "Фаза наблюдается"


def _retain_inline(chart_node, spec_node):
    # Avoid Altair's global transformer and its 5,000-row limit after from_dict.
    if isinstance(spec_node.get("data"), dict) and "values" in spec_node["data"]:
        chart_node.data = alt.Data(values=spec_node["data"]["values"])
    for composition in ("vconcat", "hconcat", "concat", "layer"):
        if composition in spec_node:
            for child, child_spec in zip(getattr(chart_node, composition), spec_node[composition]):
                _retain_inline(child, child_spec)


def interactive_traffic_chart(view, traffic, *, show_candidates=False, calendar_axis=False):
    """Keep the existing interactive candles; change only maturity decoration."""
    maturity = _rows(view, traffic)
    original = interactive_chart if calendar_axis else interactive_trading_chart
    spec = original(view, show_candidates=show_candidates).to_dict()
    rows = spec["data"]["values"]
    by_clock = {}
    for row, state, status, item in zip(rows, view["states"], view["coverage"], maturity):
        confirmed = _is_confirmed(state, status)
        stage = item["maturity_stage"] if confirmed else None
        row.update(phase_age=item["phase_age"] if confirmed else None,
                   maturity_stage=stage, maturity_label=STAGE_LABELS.get(stage),
                   maturity_color=item["maturity_color"] if confirmed else None)
        if confirmed:
            row["state_color"] = item["maturity_color"]
        by_clock[str(row["available_at"])] = row

    layers = spec["vconcat"][0]["layer"]
    wick_encoding = next(layer["encoding"] for layer in layers
                         if layer.get("encoding", {}).get("y", {}).get("field") == "low")
    # The frozen chart's first layer consists solely of confirmed close cells.
    green = layers[0]
    green["mark"].pop("color", None)
    green["encoding"]["color"] = {"field": "maturity_color", "type": "nominal", "scale": None,
                                   "legend": None}
    for row in green["data"]["values"]:
        item = by_clock[str(row["available_at"])]
        row.update({key: item[key] for key in ("phase_age", "maturity_stage", "maturity_label", "maturity_color")})
    extra_tooltip = [{"field": "phase_age", "type": "quantitative", "title": "Подтверждённых закрытий"},
                     {"field": "maturity_label", "type": "nominal", "title": "Длительность подтверждения"}]
    green["encoding"].setdefault("tooltip", []).extend(deepcopy(extra_tooltip))
    # Preserve OHLC and true UTC tooltips on both original candle layers.
    for layer in layers[1:]:
        if "data" not in layer:
            layer["encoding"].setdefault("tooltip", []).extend(deepcopy(extra_tooltip))
    spec["vconcat"][1]["encoding"]["tooltip"].extend(deepcopy(extra_tooltip))

    positions = {bar["index"]: index for index, bar in enumerate(view["bars"])}
    clocks = [pd.Timestamp(bar["available_at"]) for bar in view["bars"]]
    if calendar_axis:
        durations = [(right - left).total_seconds() for left, right in zip(clocks, clocks[1:])]
        durations.extend((pd.Timestamp(bar["available_at"]) - pd.Timestamp(bar["time"])).total_seconds()
                         for bar in view["bars"])
        half_step = pd.Timedelta(float(min(value for value in durations if value > 0) * .46), unit="s")
    box_rows = []
    clock_rows = []
    positions_by_clock = {str(bar["available_at"]): position for position, bar in enumerate(view["bars"])}
    for box in _green_boxes(view, traffic):
        start, end = positions[box["start_idx"]], positions[box["end_idx"]]
        box_rows.append({
            "box_left": (clocks[start] - half_step).isoformat() if calendar_axis else start - .46,
            "box_right": (clocks[end] + half_step).isoformat() if calendar_axis else end + .46,
            "phase_low": box["low"], "phase_high": box["high"], "box_color": box["color"],
            "completed": box["completed"], "confirmed_closes": box["confirmed_closes"],
            "phase_id": box.get("phase_id"),
            "phase_start_utc": str(box["true_start_available_at"]),
            "last_confirmation_utc": str(box["true_end_available_at"]),
            "ended_known_at": box.get("ended_known_at"),
            "box_known_at": box["box_known_at"],
            "visible_confirmed_closes": box["visible_confirmed_closes"],
            "clipped_left_label": "Да" if box["clipped_left"] else "Нет",
            "box_status": _box_status(box),
        })
        known_position = positions_by_clock.get(str(box["box_known_at"]))
        if known_position is not None:
            clock_rows.append({"box_clock_x": str(box["box_known_at"]) if calendar_axis else known_position,
                               "phase_high": box["high"], "box_known_at": str(box["box_known_at"]),
                               "phase_start_utc": str(box["true_start_available_at"]),
                               "green_from": traffic["settings"]["green_from"]})
    coordinate = {"field": "box_left", "type": "temporal" if calendar_axis else "quantitative",
                  "scale": {"type": "utc"} if calendar_axis else
                  {"type": "linear", "domain": [-.5, len(rows) - .5], "zero": False, "nice": False},
                  "title": wick_encoding["x"].get("title"),
                  "axis": deepcopy(wick_encoding["x"].get("axis", {}))}
    if clock_rows:
        layers.append({"data": {"values": clock_rows},
            "mark": {"type": "point", "shape": "diamond", "filled": True, "size": 55,
                     "color": "#0f766e", "stroke": "white", "strokeWidth": 1},
            "encoding": {
                "x": {**deepcopy(coordinate), "field": "box_clock_x"},
                "y": {**deepcopy(wick_encoding["y"]), "field": "phase_high"},
                "tooltip": [{"field": field, "type": kind, "title": title} for field, kind, title in (
                    ("box_known_at", "nominal", "Зелёная рамка появилась UTC"),
                    ("phase_start_utc", "nominal", "Первое подтверждение фазы UTC"),
                    ("green_from", "quantitative", "Зелёный начиная с подтверждения №"))]}})
    for completed in (False, True):
        matching = [row for row in box_rows if row["completed"] == completed]
        if not matching:
            continue
        mark = {"type": "rect", "fillOpacity": 0, "strokeWidth": 1.6}
        if not completed:
            mark["strokeDash"] = [5, 3]
        layers.append({"data": {"values": matching}, "mark": mark, "encoding": {
            "x": deepcopy(coordinate), "x2": {"field": "box_right"},
            "y": {**deepcopy(wick_encoding["y"]), "field": "phase_low"},
            "y2": {"field": "phase_high"},
            "stroke": {"field": "box_color", "type": "nominal", "scale": None, "legend": None},
            "tooltip": [{"field": field, "type": kind, "title": title} for field, kind, title in (
                ("box_status", "nominal", "Фаза"), ("phase_start_utc", "nominal", "Первое подтверждение UTC"),
                ("box_known_at", "nominal", "Зелёная рамка появилась UTC"),
                ("last_confirmation_utc", "nominal", "Последнее подтверждение UTC"),
                ("ended_known_at", "nominal", "Завершение стало известно UTC"),
                ("clipped_left_label", "nominal", "Начало за левым краем"),
                ("visible_confirmed_closes", "quantitative", "Видимых подтверждений"),
                ("confirmed_closes", "quantitative", "Подтверждённых закрытий"))]}})
    chart = alt.VConcatChart.from_dict(spec)
    _retain_inline(chart, spec)
    return chart


def _tag(name):
    return f"{{{SVG_NS}}}{name}"


def _svg(root):
    ET.register_namespace("", SVG_NS)
    return ET.tostring(root, encoding="unicode")


def render_traffic_chart(view, traffic, *, show_candidates=False):
    """Standalone dense-axis SVG with the same per-close maturity colours."""
    maturity = _rows(view, traffic)
    root = ET.fromstring(render_product_chart(view, show_candidates=show_candidates))
    for child in list(root):
        if child.attrib.get("class") == "confirmed-phase":
            root.remove(child)
    step = 1086 / len(view["bars"])
    position_by_index = {bar["index"]: position for position, bar in enumerate(view["bars"])}
    insert_at = next((index for index, child in enumerate(root) if child.attrib.get("class") == "candle"), len(root))
    for position, (state, status, item) in enumerate(zip(view["states"], view["coverage"], maturity)):
        if not _is_confirmed(state, status):
            continue
        group = ET.Element(_tag("g"), {"class": f"traffic-confirmation traffic-{item['maturity_stage']}",
                                      "data-index": str(item["index"]), "data-age": str(item["phase_age"])})
        ET.SubElement(group, _tag("title")).text = (f"{item['available_at']} | {STAGE_LABELS[item['maturity_stage']]} | "
                                                     f"Подтверждённых закрытий: {item['phase_age']}")
        ET.SubElement(group, _tag("rect"), {"x": f"{90 + position * step:.2f}", "y": "30",
                                          "width": f"{step + .02:.2f}", "height": "382",
                                          "fill": item["maturity_color"], "fill-opacity": "0.12"})
        root.insert(insert_at, group)
        insert_at += 1
    low, high = min(bar["low"] for bar in view["bars"]), max(bar["high"] for bar in view["bars"])
    padding = max((high - low) * .06, abs(high) * .0001, .00001)
    low, high = low - padding, high + padding
    y = lambda price: 412 - (price - low) / (high - low) * 382
    if _green_boxes(view, traffic):
        definitions = ET.SubElement(root, _tag("defs"))
        clipping = ET.SubElement(definitions, _tag("clipPath"), {"id": "cdf-traffic-phase-plot"})
        ET.SubElement(clipping, _tag("rect"), {"x": "90", "y": "30", "width": "1086", "height": "382"})
    for box in _green_boxes(view, traffic):
        left, right = position_by_index[box["start_idx"]], position_by_index[box["end_idx"]]
        group = ET.SubElement(root, _tag("g"), {"class": "traffic-phase-frame",
                            "data-start-idx": str(box["start_idx"]), "data-end-idx": str(box["end_idx"]),
                            "data-completed": str(box["completed"]).lower(),
                            "clip-path": "url(#cdf-traffic-phase-plot)"})
        ET.SubElement(group, _tag("title")).text = (
            f"Подтверждение: {box['true_start_available_at']} — {box['true_end_available_at']} | "
            f"Зелёная рамка появилась UTC: {box['box_known_at']} | "
            f"Начало за левым краем: {'да' if box['clipped_left'] else 'нет'} | "
            f"Видимых подтверждений: {box['visible_confirmed_closes']} | "
            f"Подтверждённых закрытий: {box['confirmed_closes']} | "
            + (f"Завершение стало известно: {box['ended_known_at']}" if box["completed"] else _box_status(box)))
        rectangle = {"x": f"{90 + left * step:.2f}", "y": f"{y(box['high']):.2f}",
                     "width": f"{(right - left + 1) * step:.2f}",
                     "height": f"{max(y(box['low']) - y(box['high']), .7):.2f}",
                     "fill": "none", "stroke": box["color"], "stroke-width": "1.6"}
        if not box["completed"]:
            rectangle["stroke-dasharray"] = "5 3"
        ET.SubElement(group, _tag("rect"), rectangle)
        known_position = next((position for position, bar in enumerate(view["bars"])
                               if str(bar["available_at"]) == str(box["box_known_at"])), None)
        if known_position is not None:
            x, top = 90 + (known_position + .5) * step, y(box["high"])
            marker = ET.SubElement(root, _tag("g"), {"class": "traffic-box-clock",
                "data-known-at": str(box["box_known_at"]),
                "clip-path": "url(#cdf-traffic-phase-plot)"})
            ET.SubElement(marker, _tag("title")).text = (
                f"Зелёная рамка появилась UTC: {box['box_known_at']} | "
                f"Первое подтверждение фазы UTC: {box['true_start_available_at']}")
            ET.SubElement(marker, _tag("polygon"), {
                "points": f"{x:.2f},{top-4:.2f} {x+4:.2f},{top:.2f} {x:.2f},{top+4:.2f} {x-4:.2f},{top:.2f}",
                "fill": "#0f766e", "stroke": "white", "stroke-width": "1"})
    for child in root.findall(_tag("text")):
        if child.attrib.get("y") == "464":
            child.text = "UTC · исходные цены OHLC · красный → жёлтый → зелёный: длительность подтверждения"
    root.set("aria-label", "Исходные OHLC, светофор длительности подтверждений и рамки зелёных фаз")
    return _svg(root)


def render_traffic_timeline(view, traffic, *, show_candidates=False):
    maturity = _rows(view, traffic)
    root = ET.fromstring(render_product_timeline(view, show_candidates=show_candidates))
    cells = [child for child in root if child.attrib.get("class", "").startswith("state-cell ")]
    for cell, state, status, item in zip(cells, view["states"], view["coverage"], maturity):
        if not _is_confirmed(state, status):
            continue
        cell.find(_tag("rect")).set("fill", item["maturity_color"])
        cell.find(_tag("title")).text += (f" | {STAGE_LABELS[item['maturity_stage']]} | "
                                            f"Подтверждённых закрытий: {item['phase_age']}")
    # A first-confirmation marker is a clock marker, not a green maturity signal.
    for child in root:
        if "first_confirmation_at" in child.attrib.get("class", ""):
            child.find(_tag("line")).set("stroke", "#64748b")
    root.set("aria-label", "Длительность подтверждения: красный, жёлтый, зелёный")
    return _svg(root)
