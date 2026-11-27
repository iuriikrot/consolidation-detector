"""Exact explanation of the eight unchanged upstream score components."""
from __future__ import annotations

import math
from numbers import Integral
import pandas as pd
from .._vendor.cdf.core import ConsolidationDetector, PRICE_EPSILON


COMPONENTS = ("contraction", "range", "position", "hurst", "attention", "periodic", "scale", "sutte")


def decompose_score(scored, features: pd.DataFrame, detector: ConsolidationDetector) -> dict:
    """Expose the eight existing upstream terms without changing their weights.

    The first two scalar expressions are copied from the consolidation_score
    expression in the pinned score_live_window. Six other terms are returned
    by the original class.
    The sum is checked against the actual upstream output on every sample.
    """
    window = features.iloc[scored.start_idx:scored.end_idx + 1]
    mean_vol = float(window["hl_range_pct"].mean())
    components = {
        "contraction": 1.0 - min(float(scored.volatility_ratio), 1.0),
        "range": 1.0 - min(float(scored.range_width_pct) /
                           ((mean_vol + PRICE_EPSILON) * detector.params.range_threshold), 1.0),
        "position": float(scored.mean_reversion_strength),
        "hurst": float(detector._hurst_non_persistence_score(scored.hurst_exponent)),
        "attention": float(scored.attention_context_score),
        "periodic": float(scored.periodic_context_score),
        "scale": float(scored.scale_anchor_score),
        "sutte": float(scored.sutte_score),
    }
    if any(not math.isfinite(value) or not 0 <= value <= 1 for value in components.values()):
        raise ValueError("Nonfinite or out-of-range upstream component")
    reconstructed = sum(components[key] * getattr(detector.params, "weight_" + key)
                        for key in COMPONENTS)
    if not math.isclose(reconstructed, float(scored.consolidation_score), abs_tol=1e-12, rel_tol=0):
        raise ValueError("Component explanation does not reconstruct the pinned upstream score")
    return components


COMPONENT_COLUMNS = tuple("component_" + name for name in COMPONENTS)


MATRIX_COLUMNS = (
    "segment_idx", "contract", "decision_idx", "start_idx", "end_idx", "lookback",
    "available_at", "status", "original_score", *COMPONENT_COLUMNS,
    "raw_volatility_ratio", "raw_range_width_pct", "raw_mean_bar_range_pct",
    "raw_envelope_to_bar_multiple", "raw_mean_reversion_strength",
    "raw_hurst_exponent", "raw_attention", "raw_periodic", "raw_scale", "raw_sutte",
    "raw_interaction", "context_history_start_idx", "context_history_end_idx",
    "conservative_dependency_start_idx", "context_history_rows", "parity_error",
)


def component_record(scored, features: pd.DataFrame, detector, *, offset=0) -> dict:
    """Explain an existing original result without another scoring call.

    ``features`` may include later rows: all reads are bounded by the returned
    original window. Its index must be the actual observation clock, as in the
    adapter. ``offset`` maps a result local to its price-history segment back to
    original input indices. In continuous mode that segment can span contracts.
    The conservative dependency bound includes 59 earlier bars for the old
    context row's trailing 60-bar volatility baseline.
    """
    if isinstance(offset, bool) or not isinstance(offset, Integral) or offset < 0:
        raise ValueError("offset must be a nonnegative integer")
    components = decompose_score(scored, features, detector)
    start, end = int(scored.start_idx), int(scored.end_idx)
    decision = end + 1
    if not 0 <= start <= end < decision < len(features):
        raise ValueError("The original result must contain a complete live-window prefix")
    window = features.iloc[start:end + 1]
    mean_vol = float(window["hl_range_pct"].mean())
    history_start, history_end = detector._get_history_bounds(start, int(scored.duration))
    original = float(scored.consolidation_score)
    reconstructed = sum(components[name] * getattr(detector.params, "weight_" + name)
                        for name in COMPONENTS)
    return {
        "decision_idx": int(offset + decision),
        "start_idx": int(offset + start), "end_idx": int(offset + end),
        "lookback": int(scored.duration), "status": "finite",
        "original_score": original,
        **{"component_" + name: float(value) for name, value in components.items()},
        "raw_volatility_ratio": float(scored.volatility_ratio),
        "raw_range_width_pct": float(scored.range_width_pct),
        "raw_mean_bar_range_pct": mean_vol,
        "raw_envelope_to_bar_multiple": float(scored.range_width_pct) / (mean_vol + PRICE_EPSILON),
        "raw_mean_reversion_strength": float(scored.mean_reversion_strength),
        "raw_hurst_exponent": float(scored.hurst_exponent),
        "raw_attention": float(scored.attention_context_score_raw),
        "raw_periodic": float(scored.periodic_context_score_raw),
        "raw_scale": float(scored.scale_anchor_score_raw),
        "raw_sutte": float(scored.sutte_score_raw),
        "raw_interaction": float(scored.interaction_score),
        "context_history_start_idx": int(offset + history_start),
        "context_history_end_idx": int(offset + history_end - 1),
        "conservative_dependency_start_idx": int(offset + max(0, history_start - 59)),
        "context_history_rows": int(history_end - history_start),
        "parity_error": abs(original - reconstructed),
    }

