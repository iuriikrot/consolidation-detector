"""Pure UTC, price and publication validators for consolidation chart projections.

Display context and detector calculation coverage remain distinct. Future
payloads are filtered by publication time before their values are inspected.
"""

from datetime import datetime, timezone
import math

def _utc(value) -> datetime:
    stamp = datetime.fromisoformat(str(value).replace("Z", "+00:00"))
    if stamp.tzinfo is None:
        raise ValueError("Время должно содержать часовой пояс.")
    return stamp.astimezone(timezone.utc)


def coverage_for_case(case: dict) -> dict:
    """Separate actual calculation coverage from displayed context and events."""
    if "coverage" in case:
        coverage = case["coverage"]
        return {key: coverage[key] for key in
                ("warmup_end_idx", "calculated_ranges", "verified")}
    # Earlier frozen packets calculated only their explicit evaluation period.
    # Forty initial bars are warmup; the remaining earlier context was not run.
    return {"warmup_end_idx": 39, "verified": True, "calculated_ranges": [
        {"start_idx": max(40, case.get("evaluation_start_idx", 0)),
         "end_idx": len(case["bars"])-1},
    ] if len(case["bars"]) > 40 else []}


def _coverage_states(visible: list[dict], coverage: dict) -> list[str]:
    """Classify only visible indices; ignore later ledger rows before reading payload."""
    warmup_end = coverage["warmup_end_idx"]
    if isinstance(warmup_end, bool) or not isinstance(warmup_end, int) or warmup_end < -1:
        raise ValueError("Некорректная граница разогрева.")
    if not isinstance(coverage["verified"], bool):
        raise ValueError("Не указан статус проверки покрытия расчётом.")
    if not isinstance(coverage["calculated_ranges"], list):
        raise ValueError("Не указаны периоды фактического расчёта.")
    last = visible[-1]["index"] if visible else -1
    ranges = []
    if coverage["verified"]:
        for interval in coverage["calculated_ranges"]:
            start = interval["start_idx"]
            if isinstance(start, bool) or not isinstance(start, int) or start < 0:
                raise ValueError("Некорректное начало периода расчёта.")
            if start > last:
                continue
            end = interval["end_idx"]
            if isinstance(end, bool) or not isinstance(end, int) or end < start:
                raise ValueError("Некорректный конец периода расчёта.")
            ranges.append((start, min(end, last)))
    return [
        "warmup" if bar["index"] <= warmup_end else
        "calculated" if any(start <= bar["index"] <= end for start, end in ranges) else
        "not_calculated"
        for bar in visible
    ]


def closed_bars(bars: list[dict], as_of) -> list[dict]:
    """Whitelist visible OHLC, ignoring future prices and arbitrary metadata.

    Indices refer to the original sequence, so slicing the displayed history
    does not change the episode's causal bar coordinates.
    """
    cutoff = _utc(as_of)
    visible = []
    for index, bar in enumerate(bars):
        available = _utc(bar["available_at"])
        if available > cutoff:
            continue
        stamp = _utc(bar["time"])
        if stamp >= available:
            raise ValueError("Закрытие свечи должно следовать за её началом.")
        prices = {key: float(bar[key]) for key in ("open", "high", "low", "close")}
        if not all(math.isfinite(value) and value > 0 for value in prices.values()):
            raise ValueError("OHLC должны быть положительными конечными числами.")
        if (
            prices["low"] > min(prices["open"], prices["close"])
            or prices["high"] < max(prices["open"], prices["close"])
            or prices["low"] > prices["high"]
        ):
            raise ValueError("Нарушены границы свечи OHLC.")
        item = {"index": index, "time": stamp.isoformat(),
                "available_at": available.isoformat(), **prices}
        if "contract" in bar:
            contract = bar["contract"]
            if not isinstance(contract, str) or not contract.strip():
                raise ValueError("Контракт свечи должен быть непустой строкой.")
            item["contract"] = contract
        visible.append(item)
    if any(
        _utc(left["time"]) >= _utc(right["time"])
        or _utc(left["available_at"]) >= _utc(right["available_at"])
        for left, right in zip(visible, visible[1:])
    ):
        raise ValueError("История закрытых свечей должна строго возрастать.")
    return visible


STATES = {
    "inactive": "Нет активного кандидата",
    "forming": "Кандидат формируется",
    "consolidating": "Повторные колебания подтверждены",
    "directional_inside": "Направленный ход внутри якоря",
    "uncertain": "Текущее состояние неясно",
    "ended": "Наблюдение якоря завершено",
}


COLORS = {
    "inactive": "#e2e8f0", "forming": "#94a3b8", "consolidating": "#0f766e",
    "directional_inside": "#d97706", "uncertain": "#8b5cf6", "ended": "#dc2626",
}


def _integer(value, name, minimum=0):
    if isinstance(value, bool) or not isinstance(value, int) or value < minimum:
        raise ValueError(f"Некорректное поле {name}.")
    return value


def _band(low, high, name):
    values = float(low), float(high)
    if not all(math.isfinite(value) for value in values) or not 0 < values[0] <= values[1]:
        raise ValueError(f"Некорректные границы {name}.")
    return values


def _known_time(value, published, name):
    if value is None:
        return None
    stamp = _utc(value)
    if stamp > published:
        raise ValueError(f"Поле {name} ещё не было известно при публикации.")
    return stamp.isoformat()

