"""Annotations of already audited metadata intervals; no synthetic candles."""
from bisect import bisect_left
from copy import deepcopy

import altair as alt
import pandas as pd


def coverage_markers(view, audit):
    if not audit or "error" in audit or not view["bars"]:
        return []
    bars = view["bars"]
    clocks = [pd.Timestamp(bar["available_at"]) for bar in bars]
    first = pd.Timestamp(bars[0]["time"])
    cutoff = min(clocks[-1], pd.Timestamp(audit["as_of"]))
    markers = []
    for interval in audit["intervals"]:
        if interval["kind"] not in ("unobserved", "invalid_observation"):
            continue
        end = pd.Timestamp(interval["end"])
        if end <= first or end > cutoff or pd.Timestamp(interval["known_at"]) > cutoff:
            continue
        # On the compressed axis, absence occupies a boundary, never a new row.
        position = bisect_left(clocks, end)
        dense = position if interval["kind"] == "invalid_observation" and position < len(clocks) and clocks[position] == end else position - .5
        markers.append({"coverage_position": max(-.46, min(len(bars)-.54, dense)),
                        "coverage_close": end.isoformat(),
                        "gap_start": interval["start"], "gap_end": interval["end"],
                        "gap_label": interval["label"], "gap_windows": interval["windows"],
                        "checked_as_of": audit["as_of"]})
    return markers


def annotate_coverage(chart, view, audit, *, calendar_axis=False):
    markers = coverage_markers(view, audit)
    if not markers:
        return chart
    spec = chart.to_dict()
    layers = spec["vconcat"][0]["layer"]
    candle_x = next(layer["encoding"]["x"] for layer in layers
                    if layer.get("encoding", {}).get("y", {}).get("field") == "low")
    x = deepcopy(candle_x)
    x["field"] = "coverage_close" if calendar_axis else "coverage_position"
    layers.append({"data": {"values": markers},
                   "mark": {"type": "rule", "color": "#b45309", "strokeDash": [2, 4], "strokeWidth": 1.5},
                   "encoding": {"x": x,
                     "tooltip": [{"field": field, "type": kind, "title": title} for field, kind, title in (
                        ("gap_label", "nominal", "Покрытие наблюдений"),
                        ("gap_start", "nominal", "Начало окна UTC"),
                        ("gap_end", "nominal", "Конец окна UTC"),
                        ("gap_windows", "quantitative", "Окон без наблюдения"),
                        ("checked_as_of", "nominal", "Проверено по данным на UTC"))]}})
    from .traffic_chart import _retain_inline
    result = alt.VConcatChart.from_dict(spec)
    _retain_inline(result, spec)
    return result
