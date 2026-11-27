"""Product-only trading-bar axis over the frozen causal chart projection.

Only display coordinates change: real UTC closes, prices, published states and
exports retain their original values. No candles are inserted into market pauses.
"""

import json

import altair as alt
import pandas as pd

from .chart import interactive_chart


def interactive_trading_chart(view, *, show_candidates=False):
    """Keep adjacent observed candles adjacent, with real UTC labels and x zoom."""
    spec = interactive_chart(view, show_candidates=show_candidates).to_dict()
    clocks = [str(bar["available_at"]) for bar in view["bars"]]
    if len(set(clocks)) != len(clocks):
        raise ValueError("Закрытия свечей на графике должны быть уникальными.")
    positions = {clock: position for position, clock in enumerate(clocks)}
    labels = [pd.Timestamp(clock).tz_convert("UTC").strftime("%d.%m.%Y %H:%M")
              for clock in clocks]
    label_expression = (
        "abs(datum.value - round(datum.value)) < 0.000001 && "
        f"datum.value >= 0 && datum.value < {len(clocks)} ? "
        f"{json.dumps(labels, ensure_ascii=False)}[round(datum.value)] : ''"
    )

    def transform(node):
        if isinstance(node, dict):
            values = node.get("values")
            if isinstance(values, list):
                for row in values:
                    if isinstance(row, dict) and "available_at" in row:
                        row["bar_position"] = positions[str(row["available_at"])]
            x = node.get("encoding", {}).get("x")
            if isinstance(x, dict) and x.get("field") == "available_at":
                x.update(field="bar_position", type="quantitative",
                         title="Закрытие свечи · UTC",
                         scale={"type": "linear", "domain": [-.5, len(clocks) - .5],
                                "zero": False, "nice": False},
                         axis={"labelExpr": label_expression, "tickMinStep": 1,
                               "tickCount": 8, "labelOverlap": True})
            for value in node.values():
                transform(value)
        elif isinstance(node, list):
            for value in node:
                transform(value)

    transform(spec)
    chart = alt.VConcatChart.from_dict(spec)

    def retain_inline(chart_node, spec_node):
        # from_dict parses plain values as InlineData, which Altair normally
        # moves into named datasets on the next serialization. Explicit Data
        # retains the original inline-data contract, including >5,000 rows.
        if isinstance(spec_node.get("data"), dict) and "values" in spec_node["data"]:
            chart_node.data = alt.Data(values=spec_node["data"]["values"])
        for composition in ("vconcat", "hconcat", "concat", "layer"):
            if composition in spec_node:
                for child, child_spec in zip(getattr(chart_node, composition), spec_node[composition]):
                    retain_inline(child, child_spec)

    retain_inline(chart, spec)
    return chart
