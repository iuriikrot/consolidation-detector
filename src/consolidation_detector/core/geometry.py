"""Exact closed-window geometry and repeated-motion test for the consolidation detector."""
from __future__ import annotations

from dataclasses import asdict, dataclass
import numpy as np
import pandas as pd


OHLC = ("open", "high", "low", "close")


@dataclass(frozen=True)
class RangeGate:
    """One fixed hypothesis; numerical values are not fitted to market charts."""

    name: str
    require_motion: bool = True
    max_efficiency: float | None = None
    min_edge_legs: int | None = None
    max_center_shift: float | None = None


# Only the unfiltered raw feed and final repeated-motion predicate are used.
PREDECLARED_GATES = (
    RangeGate("none", require_motion=False),
    RangeGate("repeated", max_efficiency=1 / 2, min_edge_legs=3,
              max_center_shift=1 / 2),
)


def _seed_values(seed):
    if not isinstance(seed, pd.DataFrame):
        raise ValueError("seed must be an OHLC dataframe.")
    if not set(OHLC).issubset(seed.columns) or len(seed) < 5:
        raise ValueError("seed must contain at least five complete OHLC candles.")
    try:
        prices = seed.loc[:, list(OHLC)].to_numpy(dtype=np.float64)
    except (TypeError, ValueError) as exc:
        raise ValueError("seed OHLC must be finite numbers.") from exc
    if not np.isfinite(prices).all():
        raise ValueError("seed OHLC must be finite numbers.")
    opening, high, low, close = prices.T
    if ((high < np.maximum(opening, close)).any()
            or (low > np.minimum(opening, close)).any() or (low > high).any()):
        raise ValueError("seed OHLC bounds are inconsistent.")
    if "contract" in seed and (seed["contract"].isna().any()
                               or seed["contract"].nunique() != 1):
        raise ValueError("seed must stay within one complete contract.")
    return prices


def _edge_legs(close, lower, upper):
    """Count confirmed alternating edge-to-edge legs, ignoring center noise.

    Edges are fixed from the supplied closed seed. No pivot is backdated or
    taken from a future candle. A single V makes two legs, not repeated cycles.
    Intrabar high/low ordering is deliberately never inferred from OHLC.
    """
    if upper <= lower:
        return 0
    side, legs = 0, 0
    for value in close:
        current = -1 if value <= lower else 1 if value >= upper else 0
        if current:
            if side and current != side:
                legs += 1
            side = current
    return legs


def range_geometry(seed):
    """Describe only the supplied original seed; ratios are affine invariant.

    Quantiles use NumPy's linear method. Centering at the first close and
    scaling by full wick width avoids large absolute price-level effects.
    Degenerate paths report ``has_motion=False``; diagnostics remain finite.
    R² and variance ratio are descriptive only, without small-sample p-values.
    """
    opening, high, low, close = _seed_values(seed).T
    width = float(high.max() - low.min())
    n = len(close)
    normalized = (close - close[0]) / width if width > 0 else np.zeros(n)
    q10, q25, q75, q90 = np.quantile(normalized, (.1, .25, .75, .9), method="linear")
    robust_width = float(q90 - q10)
    changes = np.diff(normalized)
    path = float(np.abs(changes).sum())
    net = float(abs(normalized[-1] - normalized[0]))
    centered_t = np.arange(n, dtype=np.float64) - (n - 1) / 2
    centered_y = normalized - normalized.mean()
    y_energy = float(np.dot(centered_y, centered_y))
    t_energy = float(np.dot(centered_t, centered_t))
    covariance = float(np.dot(centered_t, centered_y))
    r_squared = (float(np.clip(covariance ** 2 / (t_energy * y_energy), 0., 1.))
                 if y_energy > 0 else 0.)
    slope = covariance / t_energy
    third = max(1, n // 3)
    center_shift = (float(abs(np.median(normalized[-third:])
                              - np.median(normalized[:third])) / robust_width)
                    if robust_width > 0 else 0.)
    # True range uses only preceding closes within this seed. The first bar's
    # high-low is not allowed to reach outside the explicit seed dependency.
    true_ranges = np.maximum.reduce((high[1:] - low[1:],
                                     np.abs(high[1:] - close[:-1]),
                                     np.abs(low[1:] - close[:-1])))
    median_tr = float(np.median(true_ranges))
    one_variance = float(np.var(changes, ddof=1)) if len(changes) > 1 else 0.
    two_changes = normalized[2:] - normalized[:-2]
    variance_ratio = (float(np.var(two_changes, ddof=1) / (2 * one_variance))
                      if one_variance > 0 and len(two_changes) > 1 else 0.)
    return {
        "n_bars": n,
        "has_motion": bool(width > 0 and robust_width > 0 and path > 0),
        "efficiency": float(np.clip(net / path, 0., 1.)) if path > 0 else 0.,
        "edge_legs": _edge_legs(normalized, float(q25), float(q75)),
        "center_shift": center_shift,
        "drift_fraction": net,
        "r_squared": r_squared,
        "normalized_slope": float(abs(slope) * (n - 1) / robust_width)
                            if robust_width > 0 else 0.,
        "close_occupancy": float(np.ptp(normalized)),
        "robust_occupancy": robust_width,
        "range_per_median_true_range": width / median_tr if median_tr > 0 else 0.,
        "variance_ratio_two": variance_ratio,
    }


def evaluate_range_gate(features, name):
    """Return eligibility and explicit vetoes for one predeclared seed gate."""
    try:
        gate = next(item for item in PREDECLARED_GATES if item.name == name)
    except StopIteration as exc:
        raise ValueError(f"Unknown predeclared range gate: {name}") from exc
    reasons = []
    if gate.require_motion and not features["has_motion"]:
        reasons.append("no_repeated_price_motion")
    if gate.max_efficiency is not None and features["efficiency"] > gate.max_efficiency:
        reasons.append("directional_efficiency")
    if gate.min_edge_legs is not None and features["edge_legs"] < gate.min_edge_legs:
        reasons.append("insufficient_edge_traversals")
    if gate.max_center_shift is not None and features["center_shift"] > gate.max_center_shift:
        reasons.append("shifting_price_center")
    return {"accepted": not reasons, "reasons": tuple(reasons), "gate": gate.name}

