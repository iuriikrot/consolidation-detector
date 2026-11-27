"""Measured product execution of the unchanged original CDF scoring path.

Only pure helper results are reused. The upstream scorer, feature engineer,
fixed research parameters, component explanation and eligibility are the same
as ``extract_component_matrix``. This module never patches global classes.
"""

from __future__ import annotations

from collections import Counter, OrderedDict
import hashlib
import json
from numbers import Integral
from time import perf_counter

import numpy as np
import pandas as pd

from . import adapter
from .components import MATRIX_COLUMNS, component_record
from .input import DEFAULT_LOOKBACKS, _closed_input
from .._vendor.cdf.core import FeatureEngineer


_CACHE_LIMITS = {"vectors": 2048, "signatures": 1024,
                 "weights": 8, "statistics": 2048}
_PROGRESS_EVERY = 32


class _BoundedCache(OrderedDict):
    """Per-frame LRU with finite capacity, never persisted across invocations."""

    def __init__(self, limit):
        super().__init__()
        self.limit = limit
        self.hits = self.misses = self.evictions = self.peak = 0

    def get(self, key, default=None):
        if key not in self:
            self.misses += 1
            return default
        self.hits += 1
        self.move_to_end(key)
        return super().__getitem__(key)

    def __setitem__(self, key, value):
        # The original scale/distance code creates new arrays. Read-only cached
        # originals also make unintended future in-place changes fail loudly.
        for array in value if isinstance(value, tuple) else (value,):
            if isinstance(array, np.ndarray):
                array.flags.writeable = False
        super().__setitem__(key, value)
        self.move_to_end(key)
        if len(self) > self.limit:
            self.popitem(last=False)
            self.evictions += 1
        self.peak = max(self.peak, len(self))

    def report(self):
        return {"limit": self.limit, "peak_entries": self.peak,
                "hits": self.hits, "misses": self.misses, "evictions": self.evictions}


class _ProductDetector(adapter._MemoizedDetector):
    """Original adapter detector with bounded, shared pure helper caches.

    Purity is established in the pinned vendor implementation:
    * _build_context_vector reads only row + columns (core.py:786).
    * _row_compression_signature reads only fixed row values and the constant
      Hurst transform, never detector parameters (core.py:889).
    * _resolve_context_weights reads fixed module maps (core.py:797).
    * _build_context_statistics reads only history + columns (core.py:811).

    _scale_context_vector and _normalized_distance allocate new results and
    never mutate these arrays (core.py:851). All caches are restricted to one
    immutable FeatureEngineer result. For statistics, unique ordered close
    clocks plus first/last/length identify its exact contiguous history slice.
    Duplicate close clocks disable every cache, including statistics.
    """

    def __init__(self, params, *, unique_clock, caches):
        super().__init__(params, unique_clock=unique_clock)
        self._context_vectors = caches["vectors"]
        self._compression_signatures = caches["signatures"]
        self._context_weights = caches["weights"]
        self._product_statistics = caches["statistics"]

    def _build_context_statistics(self, history_frame, columns):
        if not self._memoize or history_frame.empty:
            return super()._build_context_statistics(history_frame, columns)
        key = (columns, history_frame.index[0], history_frame.index[-1], len(history_frame))
        result = self._product_statistics.get(key)
        if result is None:
            result = super()._build_context_statistics(history_frame, columns)
            self._product_statistics[key] = result
        return result


def score_bars(bars, available_at, *, as_of=None, start_index=0, progress=None):
    """Return every eligible original component row and actual-call evidence.

    The fixed bank is 8/12/20/32/50, with the original 40-bar warmup. Position i
    publishes on its actual close and scores the original seed ending at i-1.
    ``start_index`` skips already cached decisions but retains all input history
    for features. Clip by as_of *before* inspecting OHLC. The matrix is the
    lossless call ledger; measurement hashes its exact actually invoked slots
    without duplicating an unbounded JSON slot list. No status is filtered.
    """
    if isinstance(start_index, bool) or not isinstance(start_index, Integral) or start_index < 0:
        raise ValueError("start_index must be a nonnegative integer")
    if progress is not None and not callable(progress):
        raise ValueError("progress must be callable")
    begun = perf_counter()
    frame, closes, segments = _closed_input(bars, available_at, as_of)
    boundaries = np.flatnonzero(np.r_[True, segments[1:] != segments[:-1]]).tolist() if len(frame) else []
    spans = list(zip(boundaries, [*boundaries[1:], len(frame)]))
    expected = sum(max(0, stop - begin - max(adapter.CDF_WARMUP_BARS, length, start_index - begin))
                   for begin, stop in spans for length in DEFAULT_LOOKBACKS)
    if progress is not None:
        progress(0, expected)
    records, segment_reports = [], []
    calls_by_length, statuses = Counter(), Counter()
    slot_digest = hashlib.sha256()
    actual = 0
    last_reported = 0
    for segment, (begin, stop) in enumerate(spans):
        firsts = {length: max(adapter.CDF_WARMUP_BARS, length, start_index - begin)
                  for length in DEFAULT_LOOKBACKS}
        report = {"segment_idx": segment, "begin": begin, "stop": stop,
                  "first_by_lookback": {str(k): v for k, v in firsts.items()},
                  "actual_calls": 0}
        segment_reports.append(report)
        if min(firsts.values()) >= stop - begin:
            report["cache_enabled"] = False
            continue
        # A future poison string may have promoted the whole input column to
        # object dtype. Normalize only the already clipped/validated prefix;
        # this never decodes or coerces an unclosed future price.
        raw = frame.iloc[begin:stop].loc[:, list(adapter.OHLC)].astype(np.float64).copy()
        raw.index = closes[begin:stop]
        features = FeatureEngineer(raw).calculate_all_features()
        if len(features) != len(raw):
            raise ValueError("Original feature engineering removed input bars")
        contract = frame.iloc[begin]["contract"] if "contract" in frame else None
        unique_clock = features.index.is_unique
        caches = {name: _BoundedCache(limit) for name, limit in _CACHE_LIMITS.items()}
        detectors = {length: _ProductDetector(
            adapter.research_parameters(adapter.CDFSettings(lookback=length)),
            unique_clock=unique_clock, caches=caches) for length in DEFAULT_LOOKBACKS}
        report["cache_enabled"] = bool(unique_clock)
        # Decisions are independent original calls. Interleaving scales improves
        # bounded-cache reuse without changing any score or publication order.
        for decision in range(min(firsts.values()), len(features)):
            prefix = features.iloc[:decision + 1]
            decision_lengths = set()
            for length in DEFAULT_LOOKBACKS:
                if decision < firsts[length]:
                    continue
                detector = detectors[length]
                # Instrument the arguments at the real original call site, not
                # inferred positive events or reconstructed expected counts.
                observed_length = int(detector.params.lookback_period)
                if observed_length != length or observed_length in decision_lengths:
                    raise RuntimeError("Original scoring slot is duplicated or changed")
                decision_lengths.add(observed_length)
                slot = [segment, None if contract is None else str(contract),
                        begin + decision, observed_length, closes[begin + decision].isoformat()]
                slot_digest.update(json.dumps(slot, separators=(",", ":")).encode() + b"\n")
                actual += 1
                calls_by_length[observed_length] += 1
                report["actual_calls"] += 1
                scored = detector.score_live_window(prefix, idx=decision)
                metadata = {"segment_idx": segment, "contract": contract,
                            "decision_idx": begin + decision, "lookback": length,
                            "available_at": closes[begin + decision]}
                if scored is None or not np.isfinite(scored.consolidation_score):
                    status = "none" if scored is None else "nonfinite"
                    records.append({**metadata, "status": status})
                else:
                    status = "finite"
                    if (scored.start_idx != decision - length or scored.end_idx != decision - 1
                            or scored.duration != length):
                        raise RuntimeError("Original result does not match its invoked seed slot")
                    records.append({**metadata, **component_record(scored, features, detector, offset=begin)})
                statuses[status] += 1
                if progress is not None and actual - last_reported >= _PROGRESS_EVERY:
                    progress(actual, expected)
                    last_reported = actual
        report["caches"] = {name: cache.report() for name, cache in caches.items()}
        # A new immutable frame gets new caches; no contract/source can reuse
        # values from this segment. Dropping detectors also releases cache data.
        del detector, detectors, caches, features, prefix, raw
    matrix = (pd.DataFrame.from_records(records, columns=MATRIX_COLUMNS)
              .sort_values(["decision_idx", "segment_idx", "lookback"], kind="stable")
              .reset_index(drop=True)) if records else pd.DataFrame(columns=MATRIX_COLUMNS)
    if actual != expected or len(matrix) != actual or matrix.duplicated(
            ["segment_idx", "decision_idx", "lookback"]).any():
        raise RuntimeError("Actual original scorer coverage does not match eligible slots")
    if progress is not None and last_reported != actual:
        progress(actual, expected)
    measurement = {"expected_calls": expected, "actual_call_count": actual,
                   "unique_call_count": actual, "duplicate_call_count": 0,
                   "original_calls_once": True, "call_set_exact": True,
                   "slot_sha256": slot_digest.hexdigest(),
                   "slot_hash_order": "segment,decision,lookback",
                   "calls_by_lookback": {str(length): calls_by_length[length] for length in DEFAULT_LOOKBACKS},
                   "status_counts": {status: statuses[status] for status in ("finite", "none", "nonfinite")},
                   "start_index": int(start_index), "closed_input_rows": len(frame),
                   "lookbacks": list(DEFAULT_LOOKBACKS), "warmup_bars": adapter.CDF_WARMUP_BARS,
                   "segments": segment_reports, "seconds": perf_counter() - begun,
                   "scorer": "consolidation_detector._vendor.cdf.core.ConsolidationDetector.score_live_window",
                   "optimization": "bounded pure helper caches shared only within immutable unique-clock features"}
    return matrix, measurement
