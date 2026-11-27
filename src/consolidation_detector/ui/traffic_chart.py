"""Display maturity, causal historical seed levels and confirmed green phases.

The detector and its original projections remain untouched. Maturity is supplied
by the full-prefix projection; renderers never count the cropped visible rows.
"""

from copy import deepcopy
from xml.etree import ElementTree as ET

import altair as alt
import pandas as pd

from .chart import (
    interactive_chart, price_precision, render_product_chart, render_product_timeline,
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


def _candidate_frames(view, candidates):
    if candidates is None:
        return []
    positions = {bar["index"] for bar in view["bars"]}
    cutoff = pd.Timestamp(view["bars"][-1]["available_at"])
    return [box for box in candidates["boxes"]
            if box["start_idx"] in positions and box["end_idx"] in positions
            and pd.Timestamp(box["candidate_known_at"]) <= cutoff]


def _candidate_markers(view, candidates):
    if candidates is None:
        return []
    by_index = {bar["index"]: bar for bar in view["bars"]}
    markers = []
    for marker in candidates["markers"]:
        bar = by_index.get(marker["index"])
        if bar is not None and pd.Timestamp(bar["available_at"]) == pd.Timestamp(marker["candidate_known_at"]):
            # A publication-clock marker belongs to the publication candle,
            # independently of whether the older seed high is still visible.
            markers.append({**marker, "marker_price": bar["high"]})
    return markers


def _known_confirmation(item, view):
    known = item.get("first_confirmation_at")
    return (str(known) if known is not None
            and pd.Timestamp(known) <= pd.Timestamp(view["bars"][-1]["available_at"]) else None)


def _candidate_tooltip(item, view, precision):
    text = (f"Исторический диапазон до сигнала | Контракт: {item.get('contract', '')} | "
            f"Нижняя граница: {item['low']:.{precision}f} | Верхняя граница: {item['high']:.{precision}f} | "
            f"Кандидат опубликован UTC: {item['candidate_known_at']}")
    for field, label in (("anchor_lookback", "Свечей в историческом окне"),
                         ("seed_start_available_at", "Первое закрытие исторического окна UTC"),
                         ("seed_end_available_at", "Последнее закрытие исторического окна UTC")):
        value = item.get(field)
        if value is not None:
            text += f" | {label}: {value}"
    confirmation = _known_confirmation(item, view)
    if confirmation is not None:
        text += f" | Первое подтверждение UTC: {confirmation}"
    return text


def _candidate_values(item, view):
    """Optional seed details explain fixed levels without requiring new fields."""
    return {"candidate_label": "Исторический диапазон до сигнала",
            "contract": item.get("contract", ""),
            "candidate_low": item.get("low"), "candidate_high": item.get("high"),
            "candidate_known_at": str(item["candidate_known_at"]),
            "first_confirmation_at": _known_confirmation(item, view),
            "anchor_lookback": item.get("anchor_lookback"),
            "seed_start_available_at": item.get("seed_start_available_at"),
            "seed_end_available_at": item.get("seed_end_available_at")}


def _plot_clip(root):
    """One plot clip shared by original green frames and raw candidates."""
    identifier = "cdf-traffic-phase-plot"
    if not any(item.attrib.get("id") == identifier for item in root.iter(_tag("clipPath"))):
        definitions = root.find(_tag("defs"))
        if definitions is None:
            definitions = ET.SubElement(root, _tag("defs"))
        clipping = ET.SubElement(definitions, _tag("clipPath"), {"id": identifier})
        ET.SubElement(clipping, _tag("rect"), {"x": "90", "y": "30", "width": "1086", "height": "382"})
    return f"url(#{identifier})"


def _retain_inline(chart_node, spec_node):
    # Avoid Altair's global transformer and its 5,000-row limit after from_dict.
    if isinstance(spec_node.get("data"), dict) and "values" in spec_node["data"]:
        chart_node.data = alt.Data(values=spec_node["data"]["values"])
    for composition in ("vconcat", "hconcat", "concat", "layer"):
        if composition in spec_node:
            for child, child_spec in zip(getattr(chart_node, composition), spec_node[composition]):
                _retain_inline(child, child_spec)


def _validate_chart_type(chart_type):
    if not isinstance(chart_type, str) or chart_type not in ("candles", "line"):
        raise ValueError("chart_type must be 'candles' or 'line'.")


def _close_segments(view):
    """Never draw a price connection across an unobserved interval or boundary."""
    segments, number, previous = [], 0, None
    previous_coverage = None
    for bar, coverage in zip(view["bars"], view["coverage"]):
        if previous is not None:
            changed = (bar.get("case_id") != previous.get("case_id")
                       or bar.get("contract", "") != previous.get("contract", "")
                       or bar.get("source_index", bar["index"]) != previous.get("source_index", previous["index"]) + 1
                       or pd.Timestamp(bar["time"]) > pd.Timestamp(previous["available_at"])
                       or coverage == "not_calculated" or previous_coverage == "not_calculated")
            if changed:
                number += 1
        segments.append(number)
        previous, previous_coverage = bar, coverage
    return segments


def _anchor_states(view):
    anchors = {}
    for bar, state in zip(view["bars"], view["states"]):
        if (state["episode_id"] is not None
                and state.get("anchor_contract", bar.get("contract", "")) == bar.get("contract", "")):
            anchors.setdefault((state.get("case_id"), state["episode_id"]), state)
    return list(anchors.values())


def _clock_label(value):
    """Compact UTC display only; original publication fields remain intact."""
    if value is None:
        return "Пока неизвестно"
    return pd.Timestamp(value).tz_convert("UTC").isoformat(sep=" ").removesuffix("+00:00")


def _line_domain(view, traffic, *, show_candidates=False, candidates=None):
    values = [bar["close"] for bar in view["bars"]]
    values.extend(box[key] for box in _green_boxes(view, traffic) for key in ("low", "high"))
    if show_candidates:
        values.extend(state[key] for state in _anchor_states(view) for key in ("anchor_low", "anchor_high"))
    if candidates is not None:
        values.extend(box[key] for box in _candidate_frames(view, candidates) for key in ("low", "high"))
        values.extend(item["marker_price"] for item in _candidate_markers(view, candidates))
    low, high = min(values), max(values)
    padding = max((high - low) * .06, abs(high) * .0001, .00001)
    return low - padding, high + padding


def interactive_traffic_chart(view, traffic, *, show_candidates=False, calendar_axis=False,
                              candidates=None, chart_type="candles"):
    """Render candles or a Close line with maturity and published candidates."""
    _validate_chart_type(chart_type)
    maturity = _rows(view, traffic)
    original = interactive_chart if calendar_axis else interactive_trading_chart
    spec = original(view, show_candidates=show_candidates).to_dict()
    rows = spec["data"]["values"]
    by_clock = {}
    for row, state, status, item in zip(rows, view["states"], view["coverage"], maturity):
        confirmed = _is_confirmed(state, status)
        stage = item["maturity_stage"] if confirmed else None
        row.update(phase_age=item["phase_age"] if confirmed else None,
                   phase_known_at_label=_clock_label(row.get("phase_known_at")),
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
        row["phase_known_at_label"] = item["phase_known_at_label"]
    for tooltip in green["encoding"].get("tooltip", []):
        if tooltip.get("field") == "phase_known_at":
            tooltip.update(field="phase_known_at_label", title="Фаза с · UTC")
    extra_tooltip = [{"field": "phase_age", "type": "quantitative", "title": "Подтверждений подряд"}]
    green["encoding"].setdefault("tooltip", []).extend(deepcopy(extra_tooltip))
    # Keep candle prices and UTC; phase details are in the frame/table instead.
    for layer in layers[1:]:
        if "data" not in layer:
            layer["encoding"]["tooltip"] = [field for field in layer["encoding"].get("tooltip", [])
                if field.get("field") not in ("state", "first_confirmation_at", "phase_known_at")]
            layer["encoding"].setdefault("tooltip", []).extend(deepcopy(extra_tooltip))
    spec["vconcat"][1]["encoding"]["tooltip"] = [
        field for field in spec["vconcat"][1]["encoding"]["tooltip"]
        if field.get("field") not in ("state", "first_confirmation_at", "phase_known_at")]
    spec["vconcat"][1]["encoding"]["tooltip"].extend(deepcopy(extra_tooltip))
    if chart_type == "line":
        for position, (row, segment) in enumerate(zip(rows, _close_segments(view))):
            row.update(close_segment=segment, close_order=position)
        first_price = next(i for i, layer in enumerate(layers)
                           if layer.get("encoding", {}).get("y", {}).get("field") == "low")
        layers[:] = [layer for layer in layers
                     if layer.get("encoding", {}).get("y", {}).get("field") not in ("low", "body_low")]
        line_encoding = deepcopy(wick_encoding)
        line_encoding.pop("y2", None)
        line_encoding["y"]["field"] = "close"
        line_encoding["color"] = {"value": "#334155"}
        line_encoding["detail"] = {"field": "close_segment", "type": "nominal"}
        line_encoding["order"] = {"field": "close_order", "type": "quantitative"}
        layers.insert(first_price, {"mark": {"type": "line", "interpolate": "linear", "clip": True,
                                            "strokeWidth": 1.4, "point": {"filled": True, "size": 12}},
                                    "encoding": line_encoding})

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
            "ohlc_low": box.get("ohlc_low"), "ohlc_high": box.get("ohlc_high"),
            "completed": box["completed"], "confirmed_closes": box["confirmed_closes"],
            "phase_id": box.get("phase_id"),
            "phase_start_utc": str(box["true_start_available_at"]),
            "last_confirmation_utc": str(box["true_end_available_at"]),
            "ended_known_at": box.get("ended_known_at"),
            "box_known_at": box["box_known_at"],
            "phase_start_label": _clock_label(box["true_start_available_at"]),
            "box_known_at_label": _clock_label(box["box_known_at"]),
            "ended_known_at_label": _clock_label(box.get("ended_known_at")),
            "visible_confirmed_closes": box["visible_confirmed_closes"],
            "clipped_left_label": "Да" if box["clipped_left"] else "Нет",
            "box_status": _box_status(box),
        })
        known_position = positions_by_clock.get(str(box["box_known_at"]))
        if known_position is not None:
            clock_rows.append({"box_clock_x": str(box["box_known_at"]) if calendar_axis else known_position,
                               "phase_high": box["high"], "box_known_at": str(box["box_known_at"]),
                               "phase_start_utc": str(box["true_start_available_at"]),
                               "box_known_at_label": _clock_label(box["box_known_at"]),
                               "phase_start_label": _clock_label(box["true_start_available_at"]),
                               "green_from": traffic["settings"]["green_from"]})
    coordinate = {"field": "box_left", "type": "temporal" if calendar_axis else "quantitative",
                  "scale": {"type": "utc"} if calendar_axis else
                  {"type": "linear", "domain": [-.5, len(rows) - .5], "zero": False, "nice": False},
                  "title": wick_encoding["x"].get("title"),
                  "axis": deepcopy(wick_encoding["x"].get("axis", {}))}
    candidate_frames = _candidate_frames(view, candidates)
    candidate_markers = _candidate_markers(view, candidates)
    candidate_layers = []
    if candidate_frames or candidate_markers:
        # Candidate anchors may reach far outside the cropped candle prices.
        # For candles, keep the existing price domain; clipping alone would
        # let an old anchor widen Vega-Lite's shared quantitative scale.
        # The line view applies its Close/debug domain to all layers below.
        prices = [bar[key] for bar in view["bars"] for key in ("low", "high")]
        prices.extend(box[key] for box in _green_boxes(view, traffic) for key in ("low", "high"))
        lower, upper = min(prices), max(prices)
        padding = max((upper - lower) * .06, abs(upper) * .0001, .00001)
        candidate_y = {**deepcopy(wick_encoding["y"]),
                       "scale": {"zero": False, "domain": [lower - padding, upper + padding]}}
        candidate_tooltips = [{"field": field, "type": kind, "title": title}
                              for field, kind, title in (
                                  ("candidate_label", "nominal", "Наблюдение"),
                                  ("contract", "nominal", "Контракт"),
                                  ("candidate_low", "quantitative", "Нижняя историческая граница"),
                                  ("candidate_high", "quantitative", "Верхняя историческая граница"),
                                  ("anchor_lookback", "quantitative", "Свечей в историческом окне"),
                                  ("seed_start_available_at", "nominal", "Первое закрытие исторического окна UTC"),
                                  ("seed_end_available_at", "nominal", "Последнее закрытие исторического окна UTC"),
                                  ("candidate_known_at", "nominal", "Кандидат опубликован UTC"),
                                  ("first_confirmation_at", "nominal", "Первое подтверждение UTC"))]
        number_format = f".{price_precision(view)}f"
        for tooltip in candidate_tooltips:
            if tooltip["field"] in ("candidate_low", "candidate_high"):
                tooltip["format"] = number_format
        candidate_rows = []
        for box in candidate_frames:
            left, right = positions[box["start_idx"]], positions[box["end_idx"]]
            for bound in ("low", "high"):
                candidate_rows.append({
                    **_candidate_values(box, view),
                    "candidate_left": clocks[left].isoformat() if calendar_axis else left,
                    "candidate_right": clocks[right].isoformat() if calendar_axis else right,
                    "candidate_price": box[bound], "candidate_bound": bound,
                    "episode_id": box["episode_id"], "clipped_left": box["clipped_left"],
                })
        if candidate_rows:
            candidate_layers.append({"data": {"values": candidate_rows},
                "mark": {"type": "rule", "color": "#64748b",
                         "strokeWidth": 1.1, "strokeDash": [3, 3], "clip": True},
                "encoding": {
                    "x": {**deepcopy(coordinate), "field": "candidate_left"},
                    "x2": {"field": "candidate_right"},
                    "y": {**deepcopy(candidate_y), "field": "candidate_price"},
                    "tooltip": deepcopy(candidate_tooltips)}})
        if candidate_markers:
            marker_rows = [{**_candidate_values(item, view),
                            "candidate_clock_x": str(item["candidate_known_at"]) if calendar_axis
                            else positions[item["index"]], "marker_price": item["marker_price"],
                            }
                           for item in candidate_markers]
            candidate_layers.append({"data": {"values": marker_rows},
                "mark": {"type": "point", "shape": "square", "filled": True, "size": 32,
                         "color": "#64748b", "stroke": "white", "strokeWidth": .8, "clip": True},
                "encoding": {
                    "x": {**deepcopy(coordinate), "field": "candidate_clock_x"},
                    "y": {**deepcopy(candidate_y), "field": "marker_price"},
                    "tooltip": deepcopy(candidate_tooltips)}})
        # Confirmed-close colour cells stay first. Historical seed levels and
        # square clocks are under the original candles and green-phase frames.
        layers[1:1] = candidate_layers
    if clock_rows:
        layers.append({"data": {"values": clock_rows},
            "mark": {"type": "point", "shape": "diamond", "filled": True, "size": 55,
                     "color": "#0f766e", "stroke": "white", "strokeWidth": 1},
            "encoding": {
                "x": {**deepcopy(coordinate), "field": "box_clock_x"},
                "y": {**deepcopy(wick_encoding["y"]), "field": "phase_high"},
                "tooltip": [{"field": field, "type": kind, "title": title} for field, kind, title in (
                    ("box_known_at_label", "nominal", "Рамка с · UTC"),
                    ("phase_start_label", "nominal", "Фаза с · UTC"),
                    ("green_from", "quantitative", "Подтверждение №"))]}})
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
            "tooltip": [{"field": field, "type": kind, "title": title,
                         **({"format": f".{price_precision(view)}f"} if kind == "quantitative" and field.startswith("phase_") else {})}
                        for field, kind, title in (
                ("box_status", "nominal", "Фаза"), ("phase_start_label", "nominal", "Фаза с · UTC"),
                ("box_known_at_label", "nominal", "Рамка с · UTC"),
                ("ended_known_at_label", "nominal", "Конец известен · UTC"),
                ("confirmed_closes", "quantitative", "Подтверждений"),
                ("phase_low", "quantitative", "Close min"),
                ("phase_high", "quantitative", "Close max"))]}})
    if chart_type == "line":
        domain = list(_line_domain(view, traffic, show_candidates=show_candidates, candidates=candidates))
        title = "Скорректированная цена Close" if view.get("price_mode") == "continuous" else "Цена закрытия Close"
        for layer in layers:
            y = layer.get("encoding", {}).get("y")
            if isinstance(y, dict) and y.get("type") == "quantitative":
                y.update(scale={"zero": False, "nice": False, "domain": domain}, title=title)
    chart = alt.VConcatChart.from_dict(spec)
    _retain_inline(chart, spec)
    return chart


def _tag(name):
    return f"{{{SVG_NS}}}{name}"


def _svg(root):
    ET.register_namespace("", SVG_NS)
    return ET.tostring(root, encoding="unicode")


def _svg_close_series(root, view, y, step, precision):
    first = next((i for i, node in enumerate(root) if node.get("class") == "candle"), len(root))
    for node in list(root):
        if node.get("class") == "candle":
            root.remove(node)
    clip = _plot_clip(root)
    runs = {}
    for position, (bar, segment) in enumerate(zip(view["bars"], _close_segments(view))):
        runs.setdefault(segment, []).append((position, bar))
    for offset, (segment, members) in enumerate(runs.items()):
        group = ET.Element(_tag("g"), {"class": "close-segment", "data-segment": str(segment),
                                      "clip-path": clip})
        if len(members) > 1:
            points = " ".join(f"{90 + (position + .5) * step:.2f},{y(bar['close']):.2f}"
                              for position, bar in members)
            ET.SubElement(group, _tag("polyline"), {"points": points, "fill": "none",
                "stroke": "#334155", "stroke-width": "1.4", "stroke-linejoin": "miter"})
        for position, bar in members:
            point = ET.SubElement(group, _tag("g"), {
                "class": "close-point", "data-index": str(bar["index"]),
                "data-known-at": str(bar["available_at"]), "data-close": str(bar["close"])})
            ET.SubElement(point, _tag("title")).text = (
                f"{bar.get('contract', '')} | Закрытие UTC: {bar['available_at']} | Close {bar['close']:.{precision}f}")
            ET.SubElement(point, _tag("circle"), {
                "cx": f"{90 + (position + .5) * step:.2f}", "cy": f"{y(bar['close']):.2f}",
                "r": "1.6", "fill": "#334155"})
        root.insert(first + offset, group)


def render_traffic_chart(view, traffic, *, show_candidates=False, candidates=None, chart_type="candles"):
    """Dense-axis SVG with causal candidates and per-close maturity colours."""
    _validate_chart_type(chart_type)
    maturity = _rows(view, traffic)
    precision = price_precision(view)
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
    if chart_type == "line":
        low, high = _line_domain(view, traffic, show_candidates=show_candidates, candidates=candidates)
    y = lambda price: 412 - (price - low) / (high - low) * 382
    if chart_type == "line":
        _svg_close_series(root, view, y, step, precision)
        labels = [node for node in root.findall(_tag("text"))
                  if node.get("x") == "82" and node.get("text-anchor") == "end"]
        for level, label in enumerate(labels):
            label.text = f"{low + (high - low) * level / 4:.{precision}f}"
        if show_candidates:
            anchors = [node for node in root.findall(_tag("g")) if node.get("class") == "raw-anchor"]
            for group, state in zip(anchors, _anchor_states(view)):
                rectangle = group.find(_tag("rect"))
                rectangle.set("y", f"{y(state['anchor_high']):.2f}")
                rectangle.set("height", f"{max(y(state['anchor_low']) - y(state['anchor_high']), .5):.2f}")
    candidate_frames = _candidate_frames(view, candidates)
    candidate_markers = _candidate_markers(view, candidates)
    if _green_boxes(view, traffic) or candidate_frames or candidate_markers:
        _plot_clip(root)
    candidate_insert_at = next((index for index, child in enumerate(root)
                                if child.attrib.get("class") in ("candle", "close-segment")), len(root))
    for box in candidate_frames:
        left, right = position_by_index[box["start_idx"]], position_by_index[box["end_idx"]]
        group = ET.Element(_tag("g"), {"class": "traffic-candidate-levels",
                          "data-start-idx": str(box["start_idx"]), "data-end-idx": str(box["end_idx"]),
                          "data-known-at": str(box["candidate_known_at"]),
                          "clip-path": "url(#cdf-traffic-phase-plot)"})
        ET.SubElement(group, _tag("title")).text = _candidate_tooltip(box, view, precision)
        for bound in ("low", "high"):
            level_y = f"{y(box[bound]):.2f}"
            ET.SubElement(group, _tag("line"), {
                "x1": f"{90 + (left + .5) * step:.2f}",
                "x2": f"{90 + (right + .5) * step:.2f}",
                "y1": level_y, "y2": level_y,
                "data-price": str(box[bound]), "data-bound": bound,
                "stroke": "#64748b", "stroke-width": "1.1", "stroke-dasharray": "3 3"})
        root.insert(candidate_insert_at, group)
        candidate_insert_at += 1
    for item in candidate_markers:
        position = position_by_index[item["index"]]
        x, top = 90 + (position + .5) * step, y(item["marker_price"])
        group = ET.Element(_tag("g"), {"class": "traffic-candidate-clock",
                          "data-known-at": str(item["candidate_known_at"]),
                          "data-index": str(item["index"]), "clip-path": "url(#cdf-traffic-phase-plot)"})
        ET.SubElement(group, _tag("title")).text = _candidate_tooltip(item, view, precision)
        ET.SubElement(group, _tag("rect"), {"x": f"{x - 3:.2f}", "y": f"{top - 3:.2f}",
                          "width": "6", "height": "6", "fill": "#64748b",
                          "stroke": "white", "stroke-width": ".8"})
        root.insert(candidate_insert_at, group)
        candidate_insert_at += 1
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
            f"Рамка Close: {box['low']:.{precision}f} — {box['high']:.{precision}f} | "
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
            if chart_type == "line":
                price_label = "линия скорректированных Close" if view.get("price_mode") == "continuous" else "линия цен закрытия Close"
            else:
                price_label = "скорректированные OHLC" if view.get("price_mode") == "continuous" else "исходные цены OHLC"
            child.text = f"UTC · {price_label} · красный → жёлтый → зелёный: длительность подтверждения"
    price_label = ("Линия Close" if chart_type == "line" else
                   "Скорректированные OHLC" if view.get("price_mode") == "continuous" else "Исходные OHLC")
    root.set("aria-label", f"{price_label}, светофор длительности подтверждений и рамки зелёных фаз")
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
