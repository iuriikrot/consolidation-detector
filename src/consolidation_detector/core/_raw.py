"""Fixed raw-anchor lifecycle over original scores; no scoring or I/O."""
from __future__ import annotations

from collections import Counter
from dataclasses import asdict, dataclass, field
import hashlib
import json
from types import MappingProxyType
import numpy as np
import pandas as pd
from ._events import CURRENT_WATCH_COLUMNS
from .input import DEFAULT_LOOKBACKS, _closed_input
from .geometry import range_geometry
from .adapter import CDF_WARMUP_BARS


@dataclass(frozen=True)
class _RawConfiguration:
    """The single fixed final raw-anchor configuration; no variant selection."""
    gate: str = field(default="none", init=False)
    threshold: float = field(default=.45, init=False)
    seed_order: str = field(default="longest", init=False)
    persistence: int = field(default=2, init=False)
    lookbacks: tuple[int, ...] = field(default=DEFAULT_LOOKBACKS, init=False)
    sensitivity: str = field(default="none", init=False)

    @property
    def variant_id(self):
        payload = json.dumps(asdict(self), sort_keys=True, separators=(",", ":"))
        return "cdf-rs-" + hashlib.sha256(payload.encode()).hexdigest()[:16]

    def specification(self):
        return {"variant_id": self.variant_id, **asdict(self)}

SWEEP_EVENT_COLUMNS = (*CURRENT_WATCH_COLUMNS, "current_range_supported")


def _readonly(values, dtype=None):
    result = np.array(values, dtype=dtype, copy=True)
    result.setflags(write=False)
    return result


@dataclass(frozen=True)
class _PreparedCase:
    """Private copied arrays are read-only; source frames remain untouched."""

    available_at: tuple
    opening: np.ndarray
    high: np.ndarray
    low: np.ndarray
    close: np.ndarray
    segments: np.ndarray
    segment_start: np.ndarray
    scores: np.ndarray
    eligible_call: np.ndarray
    finite_call: np.ndarray
    seed_high: np.ndarray
    seed_low: np.ndarray
    median_seed_true_range: np.ndarray
    publication_true_range: np.ndarray
    full_context: np.ndarray
    geometry: object
    gate_pass: object
    preserve_history: bool = False

    def __len__(self):
        return len(self.close)

    @property
    def coverage(self):
        eligible = int(self.eligible_call.sum())
        finite = int(self.finite_call.sum())
        return {"eligible_decision_windows": eligible, "finite_original_scores": finite,
                "unavailable_original_scores": eligible - finite}


def prepare_research_case(bars, scores, available_at, as_of=None, *, preserve_history=False):
    """Validate only the known prefix and cache its exact original seed geometry.

    ``scores`` has one row per input candle and columns in DEFAULT_LOOKBACKS
    order. NaN means unavailable; finite scores are required to be in [0,1]
    and absent before the adapter's max(40,L) first decision. By default that
    warmup restarts per contract. Explicit continuous history instead starts
    once per supplied hard-barrier group; contract labels still mark raw
    lifecycle boundaries. Future OHLC and scores are never inspected.
    """
    if not isinstance(preserve_history, (bool, np.bool_)):
        raise ValueError("preserve_history must be boolean.")
    frame, closes, segments = _closed_input(bars, available_at, as_of)
    raw = np.asarray(scores)
    if raw.ndim != 2 or raw.shape != (len(bars), len(DEFAULT_LOOKBACKS)):
        raise ValueError("scores must have one input-bar row and five original lookback columns.")
    try:
        values = np.asarray(raw[:len(frame)], dtype=float).copy()
    except (TypeError, ValueError) as exc:
        raise ValueError("Known original scores must be numbers or NaN.") from exc
    if np.isinf(values).any() or ((np.isfinite(values)) & ((values < 0) | (values > 1))).any():
        raise ValueError("Finite original scores must lie in [0,1]; infinities are invalid.")
    n, columns = values.shape
    segment_start = np.zeros(n, dtype=np.int64)
    if not preserve_history:
        for i in range(1, n):
            segment_start[i] = i if segments[i] != segments[i-1] else segment_start[i-1]
    # The caller supplies a consistently scaled continuous stream. Real
    # contract labels remain lifecycle boundaries, but do not prohibit a
    # price-only diagnostic from using either side of a roll in this mode.
    geometry_frame = frame.drop(columns="contract", errors="ignore") if preserve_history else frame
    eligible = np.zeros((n, columns), dtype=bool)
    seed_high = np.full((n, columns), np.nan)
    seed_low = np.full((n, columns), np.nan)
    median_tr = np.full((n, columns), np.nan)
    full_context = np.zeros((n, columns), dtype=bool)
    gate_pass = {"none": np.zeros((n, columns), dtype=bool)}
    geometry = None
    for j, length in enumerate(DEFAULT_LOOKBACKS):
        for i in range(n):
            local = i - segment_start[i]
            if local < max(CDF_WARMUP_BARS, length):
                continue
            eligible[i, j] = True
            seed = geometry_frame.iloc[i-length:i]
            features = range_geometry(seed)
            if geometry is None:
                geometry = {key: np.full((n, columns), np.nan) for key in features}
            for key, value in features.items():
                geometry[key][i, j] = value
            seed_high[i, j] = float(seed["high"].max())
            seed_low[i, j] = float(seed["low"].min())
            high, low, close = (seed[name].to_numpy(dtype=float) for name in ("high", "low", "close"))
            tr = np.maximum.reduce((high[1:] - low[1:], np.abs(high[1:] - close[:-1]),
                                    np.abs(low[1:] - close[:-1])))
            median_tr[i, j] = float(np.median(tr))
            full_context[i, j] = local >= 9 * length + 59
            # The final raw layer has no geometry gate; current witnesses own it.
            gate_pass["none"][i, j] = True
    if (np.isfinite(values) & ~eligible).any():
        raise ValueError("Finite scores before warmup, original seed length or contract reset are invalid.")
    prices = {name: frame[name].to_numpy(dtype=float) for name in ("open", "high", "low", "close")}
    publication_tr = prices["high"] - prices["low"]
    for i in range(1, n):
        if preserve_history or segments[i] == segments[i-1]:
            publication_tr[i] = max(publication_tr[i], abs(prices["high"][i] - prices["close"][i-1]),
                                    abs(prices["low"][i] - prices["close"][i-1]))
    if geometry is None:
        geometry = {key: np.full((n, columns), np.nan) for key in (
            "n_bars", "has_motion", "efficiency", "edge_legs", "center_shift", "drift_fraction",
            "r_squared", "normalized_slope", "close_occupancy", "robust_occupancy",
            "range_per_median_true_range", "variance_ratio_two")}
    return _PreparedCase(
        tuple(closes), _readonly(prices["open"]), _readonly(prices["high"]),
        _readonly(prices["low"]), _readonly(prices["close"]), _readonly(segments, int),
        _readonly(segment_start, int), _readonly(values), _readonly(eligible, bool),
        _readonly(np.isfinite(values) & eligible, bool), _readonly(seed_high), _readonly(seed_low),
        _readonly(median_tr), _readonly(publication_tr), _readonly(full_context, bool),
        MappingProxyType({key: _readonly(value) for key, value in geometry.items()}),
        MappingProxyType({key: _readonly(value, bool) for key, value in gate_pass.items()}),
        preserve_history=bool(preserve_history),
    )


def _adjacent_members(mask):
    pairs = mask & (mask << 1)
    return pairs | (pairs >> 1)


def _stable_run(mask, column, bank_columns):
    start = end = column
    while start - 1 in bank_columns and mask & (1 << (start - 1)):
        start -= 1
    while end + 1 in bank_columns and mask & (1 << (end + 1)):
        end += 1
    return tuple(DEFAULT_LOOKBACKS[j] for j in range(start, end + 1))


def run_variant(case, config, *, include_extends=False):
    """Run one causal lifecycle; arrays describe state after each known close.

    ``include_extends=False`` retains openings/stops for the raw event stream. Selecting
    True emits every accepted-close snapshot for the display/activation feed.
    The separate activity sensitivity never rewrites the fixed historical watch.
    """
    if not isinstance(case, _PreparedCase):
        raise ValueError("case must be prepared by prepare_research_case.")
    if not isinstance(config, _RawConfiguration):
        raise ValueError("Only the fixed final raw configuration is accepted.")
    n = len(case)
    columns = tuple(DEFAULT_LOOKBACKS.index(length) for length in config.lookbacks)
    order = tuple(sorted(columns, reverse=config.seed_order == "longest"))
    bank_mask = sum(1 << j for j in columns)
    score_pass = case.finite_call & (case.scores > config.threshold)
    masks = np.zeros(n, dtype=np.uint8)
    for j in columns:
        masks |= score_pass[:, j].astype(np.uint8) << j
    masks &= bank_mask
    gate = case.gate_pass[config.gate]
    watch_active = np.zeros(n, dtype=bool)
    predicted_active = np.zeros(n, dtype=bool)
    records, rejections, recent = [], Counter(), []
    active = None
    last_accepted_end = -1
    for i in range(n):
        changed = bool(i and case.segments[i] != case.segments[i-1])
        if changed and case.preserve_history:
            # Feature history crosses a roll, accepted observations do not.
            # The prior contract's nonoverlap barrier must not delay the new
            # contract's candidate when its seed uses continuous history.
            last_accepted_end, recent = -1, []
        if active is not None:
            wick = bool(not changed and (case.high[i] > active["high"] or case.low[i] < active["low"]))
            outside = case.close[i] < active["low"] or case.close[i] > active["high"]
            if changed or outside:
                records.append({**active, "event_type": "close", "detected_idx": i,
                                "available_at": case.available_at[i], "observed_idx": i,
                                "wick_excursion": wick, "current_range_supported": False,
                                "reason": "contract_change" if changed else "close_outside_anchor"})
                last_accepted_end = (-1 if changed and case.preserve_history else
                                     max(last_accepted_end, active["end_idx"]))
                active, recent = None, []
                continue
            active = {**active, "event_type": "extend", "end_idx": i, "detected_idx": i,
                      "available_at": case.available_at[i], "observed_idx": i,
                      "duration": i - active["start_idx"] + 1, "wick_excursion": wick,
                      "reason": "close_inside_anchor"}
            watch_active[i] = True
            column = DEFAULT_LOOKBACKS.index(active["lookback"])
            supported = (config.sensitivity != "current_geometry_support" or
                         (gate[i, column] and case.seed_low[i, column] <= case.close[i]
                          <= case.seed_high[i, column]))
            predicted_active[i] = supported
            active["current_range_supported"] = bool(supported)
            if include_extends:
                records.append(active.copy())
            continue
        if changed:
            recent = []
        mask = int(masks[i])
        if not _adjacent_members(mask):
            recent = []
            continue
        recent.append(mask)
        recent = recent[-config.persistence:]
        if len(recent) < config.persistence:
            continue
        stable = bank_mask
        for prior in recent:
            stable &= prior
        members = _adjacent_members(stable)
        for j in order:
            if not (members & (1 << j)):
                continue
            length = DEFAULT_LOOKBACKS[j]
            start = i - length
            if start <= last_accepted_end:
                rejections["overlapping_seed"] += 1
                continue
            low, high = case.seed_low[i, j], case.seed_high[i, j]
            if not low <= case.close[i] <= high:
                rejections["already_outside_at_publication"] += 1
                continue
            if not gate[i, j]:
                rejections["seed_geometry"] += 1
                continue
            if config.sensitivity == "full_context" and not case.full_context[i, j]:
                rejections["incomplete_upstream_context"] += 1
                continue
            if (config.sensitivity == "publication_impulse"
                    and case.publication_true_range[i] > 2 * case.median_seed_true_range[i, j]):
                rejections["publication_impulse"] += 1
                continue
            active = {
                "episode_id": f"{config.variant_id}-{case.segments[i]:04d}-{i:08d}",
                "event_type": "open", "start_idx": start, "end_idx": i,
                "detected_idx": i, "available_at": case.available_at[i],
                "high": float(high), "low": float(low), "lookback": length,
                "support_lookbacks": _stable_run(stable, j, columns),
                "original_score": float(case.scores[i, j]), "reason": "onset_recognized",
                "segment_idx": int(case.segments[i]), "duration": length + 1,
                "score_input_end_idx": i - 1, "observed_idx": i,
                "wick_excursion": bool(case.high[i] > high or case.low[i] < low),
                "current_range_supported": True,
            }
            records.append(active.copy())
            watch_active[i] = predicted_active[i] = True
            recent = []
            break
    return {"config": config.specification(),
            "events": pd.DataFrame.from_records(records, columns=SWEEP_EVENT_COLUMNS),
            "watch_active": _readonly(watch_active, bool),
            "predicted_active": _readonly(predicted_active, bool),
            "rejections": dict(rejections), "coverage": case.coverage}

