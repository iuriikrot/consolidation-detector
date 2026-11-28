"""Fixed adapter for the consolidation detector’s pinned CDF scorer."""
from __future__ import annotations

from dataclasses import dataclass
from numbers import Integral
import numpy as np
import pandas as pd
from .._vendor.cdf.core import ConsolidationDetector, OptimizationParams


CDF_AUTHOR = "tg12"


CDF_COMMIT = "b6293c711a63ffd824f6453be9af8a3a6200c835"


CDF_SOURCE_URL = f"https://github.com/tg12/cdf/blob/{CDF_COMMIT}/cdf_v2.py"


CDF_WARMUP_BARS = 40


OHLC = ("open", "high", "low", "close")


RESULT_COLUMNS = (
    "start_time", "end_time", "detected_time", "available_at", "high", "low",
    "original_score", "duration", "start_idx", "end_idx", "detected_idx",
)


@dataclass(frozen=True)
class CDFSettings:
    """Fixed research settings; score is not a calibrated probability."""

    lookback: int = 20
    # Upstream scoring parameter retained for parity; admission uses 0.45 in evidence.py.
    threshold: float = 0.60
    min_bars: int = 5
    confirm_bars: int = 0

    def __post_init__(self) -> None:
        for name in ("lookback", "min_bars", "confirm_bars"):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, Integral):
                raise ValueError(f"{name} must be an integer.")
        if not 5 <= self.lookback <= 50:
            raise ValueError("lookback must be between 5 and 50 bars.")
        if not 3 <= self.min_bars <= min(15, self.lookback):
            raise ValueError("min_bars must be between 3 and min(15, lookback).")
        if not 0 <= self.confirm_bars <= 50:
            raise ValueError("confirm_bars must be between 0 and 50.")
        if not np.isfinite(self.threshold) or not 0 <= self.threshold <= 1:
            raise ValueError("threshold must be a finite score between 0 and 1.")


def research_parameters(settings: CDFSettings) -> OptimizationParams:
    """Build the explicit fixed CDF parameter set from adapter settings.

    All eight original components receive the same weight. Breakout-only
    parameters remain explicit for the original dataclass but are not used by
    this adapter. lookforward_period is ignored by score_live_window.
    """
    return OptimizationParams(
        lookback_period=settings.lookback,
        lookforward_period=5,
        min_bars=settings.min_bars,
        range_threshold=2.0,
        position_sensitivity=1.0,
        consolidation_threshold=settings.threshold,
        min_expansion=1.5,
        weight_contraction=0.125,
        weight_range=0.125,
        weight_position=0.125,
        weight_hurst=0.125,
        max_hold=20,
        logistic_steepness=3.0,
        logistic_threshold=0.8,
        weight_periodic=0.125,
        weight_attention=0.125,
        weight_scale=0.125,
        weight_sutte=0.125,
    )


class _MemoizedDetector(ConsolidationDetector):
    """Reuse pure upstream row calculations within one immutable price-history segment.

    Feature rows are fixed before scoring. With a unique observation clock,
    row.name identifies that same immutable row in every historical prefix.
    The original scaling code creates new arrays rather than modifying cached
    raw vectors. Duplicate clocks disable memoization, because different bars
    can then share a row name. No upstream scoring formula is replaced.
    """

    def __init__(self, params: OptimizationParams, *, unique_clock: bool):
        super().__init__(params)
        self._memoize = unique_clock
        self._context_vectors = {}
        self._compression_signatures = {}
        self._context_weights = {}

    def _build_context_vector(self, row: pd.Series, columns: tuple[str, ...]) -> np.ndarray:
        if not self._memoize:
            return super()._build_context_vector(row, columns)
        key = (row.name, columns)
        cached = self._context_vectors.get(key)
        if cached is None:
            cached = super()._build_context_vector(row, columns)
            self._context_vectors[key] = cached
        return cached

    def _row_compression_signature(self, row: pd.Series) -> float:
        if not self._memoize:
            return super()._row_compression_signature(row)
        cached = self._compression_signatures.get(row.name)
        if cached is None:
            cached = super()._row_compression_signature(row)
            self._compression_signatures[row.name] = cached
        return cached

    def _resolve_context_weights(self, columns: tuple[str, ...]) -> np.ndarray:
        if not self._memoize:
            return super()._resolve_context_weights(columns)
        cached = self._context_weights.get(columns)
        if cached is None:
            cached = super()._resolve_context_weights(columns)
            self._context_weights[columns] = cached
        return cached

