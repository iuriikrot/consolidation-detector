"""Synthetic, deliberately labelled causal display fixtures; no market samples."""
from datetime import datetime, timedelta, timezone


def synthetic_case(product="ES", contract="ESH4", start=None, count=84):
    start = start or datetime(2024, 1, 1, tzinfo=timezone.utc)
    bars = [{"time": (start + timedelta(hours=i)).isoformat(),
             "available_at": (start + timedelta(hours=i + 1)).isoformat(),
             "open": 100., "high": 101., "low": 99., "close": 100.2,
             "private_future_outcome": "PRIVATE_FUTURE_VALUE"} for i in range(count)]
    identifier = f"synthetic-{product}-{contract}"
    states = []
    for i, bar in enumerate(bars):
        state = ("inactive" if i < 40 or i > 70 else "forming" if i < 42 else
                 "consolidating" if i < 50 or 65 <= i < 70 else
                 "directional_inside" if i < 60 else "uncertain" if i < 65 else "ended")
        anchored, confirmed = state != "inactive", state == "consolidating"
        states.append({
            "idx": i, "available_at": bar["available_at"], "state": state,
            "episode_id": identifier if anchored else None,
            "anchor_alive": anchored and state != "ended",
            "candidate_known_at": bars[40]["available_at"] if anchored else None,
            "first_confirmation_at": bars[42]["available_at"] if anchored and i >= 42 else None,
            "phase_id": f"{identifier}-phase-{1 if i < 50 else 2}" if confirmed else None,
            "phase_known_at": bars[42 if i < 50 else 65]["available_at"] if confirmed else None,
            "seed_start_idx": 20 if anchored else None, "seed_end_idx": 39 if anchored else None,
            "anchor_lookback": 20 if anchored else None, "anchor_low": 99. if anchored else None,
            "anchor_high": 101. if anchored else None, "current_lookback": 8 if i >= 7 else None,
            "current_low": 99. if i >= 7 else None, "current_high": 101. if i >= 7 else None,
            "local_direction": "up" if state == "directional_inside" else None,
            "broad_range_supported": confirmed, "scale_conflict": state == "uncertain",
            "wick_excursion": False, "raw_supported_lookbacks": [12, 20] if anchored else [],
            "repeated_lookbacks": [12, 20] if confirmed else [], "directional_lookbacks": [],
            "private_future_outcome": "PRIVATE_FUTURE_VALUE", "human_label": "PRIVATE_LABEL",
        })
    return {"id": identifier, "stream_id": identifier, "product": product, "contract": contract,
            "bars": bars, "states": states, "events": [], "transitions": [],
            "evaluation_start_idx": 40,
            "coverage": {"warmup_end_idx": 39, "verified": True,
                         "calculated_ranges": [{"start_idx": 40, "end_idx": count - 1}]}}

def fixture(*, length=8, start=None, identifier="case-a", contract="ESH4"):
    start = start or datetime(2024, 1, 1, tzinfo=timezone.utc)
    bars, states = [], []
    for i in range(60):
        bar = {"time": (start + timedelta(hours=i)).isoformat(),
               "available_at": (start + timedelta(hours=i + 1)).isoformat(),
               "open": 100., "high": 101., "low": 99., "close": 100.2,
               "private_future_outcome": "FORBIDDEN"}
        bars.append(bar)
        anchored, confirmed = i >= 40, 42 <= i < 42 + length
        state = ("inactive" if not anchored else "forming" if i < 42 else
                 "consolidating" if confirmed else "directional_inside")
        states.append({
            "idx": i, "available_at": bar["available_at"], "state": state,
            "episode_id": "same-anchor-id" if anchored else None, "anchor_alive": anchored,
            "candidate_known_at": bars[40]["available_at"] if anchored else None,
            "first_confirmation_at": bars[42]["available_at"] if anchored and i >= 42 else None,
            "phase_id": "same-phase-id" if confirmed else None,
            "phase_known_at": bars[42]["available_at"] if confirmed else None,
            "seed_start_idx": 20 if anchored else None, "seed_end_idx": 39 if anchored else None,
            "anchor_lookback": 20 if anchored else None, "anchor_low": 90. if anchored else None,
            "anchor_high": 120. if anchored else None,
            "current_lookback": 8 if i >= 7 else None,
            "current_low": 95. if i >= 7 else None, "current_high": 110. if i >= 7 else None,
            "local_direction": "up" if state == "directional_inside" else None,
            "human_label": "FORBIDDEN",
        })
    return {"id": identifier, "stream_id": identifier, "product": "ES", "contract": contract,
            "bars": bars, "states": states, "evaluation_start_idx": 40,
            "coverage": {"warmup_end_idx": 39, "verified": True,
                         "calculated_ranges": [{"start_idx": 40, "end_idx": 59}]}}

def trading_case(*, contract="ESH4", start=None, count=50):
    start = start or datetime(2024, 1, 4, 6, tzinfo=timezone.utc)
    closes = [start + timedelta(hours=i + 1 + (48 if i > 40 else 0)
                               + (1 if i > 43 else 0)) for i in range(count)]
    bars = [{"time": (close - timedelta(hours=1)).isoformat(), "available_at": close.isoformat(),
             "open": .00009126, "high": .00009128, "low": .00009124, "close": .00009127,
             "private_future": "PRIVATE_FUTURE_VALUE"} for close in closes]
    identifier = f"synthetic-{contract}"
    states = []
    for index, bar in enumerate(bars):
        anchored, confirmed = index >= 40, index >= 42
        states.append({
            "idx": index, "available_at": bar["available_at"],
            "state": "consolidating" if confirmed else "forming" if anchored else "inactive",
            "episode_id": identifier if anchored else None, "anchor_alive": anchored,
            "candidate_known_at": bars[40]["available_at"] if anchored else None,
            "first_confirmation_at": bars[42]["available_at"] if confirmed else None,
            "phase_id": identifier + "-phase" if confirmed else None,
            "phase_known_at": bars[42]["available_at"] if confirmed else None,
            "seed_start_idx": 20 if anchored else None, "seed_end_idx": 39 if anchored else None,
            "anchor_lookback": 20 if anchored else None,
            "anchor_low": .00009124 if anchored else None,
            "anchor_high": .00009128 if anchored else None,
            "current_lookback": 8 if index >= 7 else None,
            "current_low": .00009124 if index >= 7 else None,
            "current_high": .00009128 if index >= 7 else None,
            "local_direction": None, "broad_range_supported": confirmed,
            "scale_conflict": False, "wick_excursion": False,
            "raw_supported_lookbacks": [20] if anchored else [],
            "repeated_lookbacks": [8] if confirmed else [], "directional_lookbacks": [],
        })
    return {"id": identifier, "stream_id": identifier, "product": "ES", "contract": contract,
            "bars": bars, "states": states, "events": [], "transitions": [],
            "evaluation_start_idx": 40,
            "coverage": {"warmup_end_idx": 39, "verified": True,
                         "calculated_ranges": [{"start_idx": 40, "end_idx": count - 1}]}}
