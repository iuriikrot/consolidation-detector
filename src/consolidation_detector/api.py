"""Provider-independent v12.1 blocks over the pinned causal v12 calculation."""

from dataclasses import dataclass
import hashlib
import json
from pathlib import Path
from typing import Callable

import numpy as np
import pandas as pd

from .io import _with_close
from ._version import __version__

OHLC = ("open", "high", "low", "close")
LOOKBACKS = (8, 12, 20, 32, 50)
COMPONENTS = ("contraction", "range", "position", "hurst", "attention", "periodic", "scale", "sutte")


def json_safe(value):
    """JSON values only: no pickle, object deserialization or custom encoder."""
    if isinstance(value, pd.DataFrame):
        return json_safe(value.to_dict("records"))
    if isinstance(value, dict):
        return {str(k): json_safe(v) for k, v in value.items()}
    if isinstance(value, (tuple, list, np.ndarray)):
        return [json_safe(v) for v in value]
    if isinstance(value, (pd.Timestamp, np.datetime64)):
        return pd.Timestamp(value).isoformat()
    if isinstance(value, (np.integer, np.bool_)):
        return value.item()
    if isinstance(value, (float, np.floating)):
        return float(value) if np.isfinite(value) else None
    if value is pd.NA or value is pd.NaT:
        return None
    return value


def _utc_clocks(values, name):
    try:
        parsed = [pd.Timestamp(value) for value in values]
        if any(pd.isna(value) or value.tzinfo is None for value in parsed):
            raise ValueError
        return pd.DatetimeIndex(pd.to_datetime(parsed, utc=True)) if parsed else pd.DatetimeIndex([], tz="UTC")
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError(f"{name} must contain complete timezone-aware timestamps.") from exc


def _closed_frame(data, *, as_of, interval):
    if not isinstance(data, pd.DataFrame):
        raise TypeError("data must be a pandas DataFrame.")
    missing = {"time", *OHLC}.difference(data.columns)
    if missing:
        raise ValueError("Missing bar columns: " + ", ".join(sorted(missing)))
    frame = _with_close(data.copy(), interval)
    closes = _utc_clocks(frame["available_at"], "available_at")
    if not closes.is_monotonic_increasing or closes.has_duplicates:
        raise ValueError("available_at must be strictly increasing and unique; analyze symbols separately.")
    cutoff = pd.Timestamp.now(tz="UTC") if as_of is None else pd.Timestamp(as_of)
    if pd.isna(cutoff) or cutoff.tzinfo is None:
        raise ValueError("as_of must be a timezone-aware timestamp.")
    cutoff = cutoff.tz_convert("UTC")
    count = int(closes.searchsorted(cutoff, side="right"))
    # Price validation and all feature reads happen only after the cutoff.
    frame = frame.iloc[:count].reset_index(drop=True).copy()
    frame["available_at"] = closes[:count]
    frame["time"] = _utc_clocks(frame["time"], "time")
    if frame["time"].duplicated().any() or not frame["time"].is_monotonic_increasing:
        raise ValueError("time must be strictly increasing and unique.")
    if (frame["available_at"] <= frame["time"]).any():
        raise ValueError("Each available_at must be later than its bar start time.")
    if "symbol" in frame:
        if frame["symbol"].isna().any() or frame["symbol"].nunique() > 1:
            raise ValueError("Analyze one symbol at a time; futures contract rolls may share that symbol.")
        product = str(frame["symbol"].iloc[0]) if len(frame) else "OHLC"
    else:
        product = "OHLC"
    if "contract" not in frame:
        frame["contract"] = product
    if frame["contract"].isna().any() or frame["contract"].astype(str).str.strip().eq("").any():
        raise ValueError("contract must be complete when provided.")
    frame["contract"] = frame["contract"].astype(str)
    if "segment" in frame and frame["segment"].isna().any():
        raise ValueError("segment must be complete when provided.")
    if "valid" not in frame:
        frame["valid"] = True
    if any(not isinstance(v, (bool, np.bool_)) for v in frame["valid"]):
        raise ValueError("valid must contain boolean values; false rows create a reset barrier.")
    valid = frame["valid"].to_numpy(dtype=bool)
    try:
        prices = frame.loc[valid, list(OHLC)].to_numpy(dtype=np.float64)
    except (ValueError, TypeError) as exc:
        raise ValueError("Valid rows require numeric OHLC.") from exc
    if not np.isfinite(prices).all() or (prices <= 0).any():
        raise ValueError("Valid rows require finite positive OHLC.")
    if len(prices) and ((prices[:, 1] < np.maximum(prices[:, 0], prices[:, 3])).any()
                        or (prices[:, 2] > np.minimum(prices[:, 0], prices[:, 3])).any()
                        or (prices[:, 2] > prices[:, 1]).any()):
        raise ValueError("OHLC candle bounds are inconsistent.")
    frame.loc[valid, list(OHLC)] = prices
    frame["input_index"] = np.arange(len(frame))
    return frame, cutoff, product


def _matrix_values(frame, matrix):
    """Check the full scoring ledger and reconstruct the five original slots."""
    expected = {(i, length) for length in LOOKBACKS for i in range(max(40, length), len(frame))}
    keys = [(int(row.decision_idx), int(row.lookback)) for row in matrix.itertuples()]
    if len(set(keys)) != len(keys) or set(keys) != expected:
        raise RuntimeError("Incomplete or duplicated scoring ledger.")
    scores = np.full((len(frame), len(LOOKBACKS)), np.nan)
    for row in matrix.to_dict("records"):
        i, length = int(row["decision_idx"]), int(row["lookback"])
        if (pd.Timestamp(row["available_at"]) != frame["available_at"].iloc[i]
                or row["contract"] != frame["contract"].iloc[i] or row["segment_idx"] != 0
                or row["status"] not in ("finite", "none", "nonfinite")):
            raise RuntimeError("Scoring ledger clocks, contract or status changed.")
        if row["status"] == "finite":
            parts = np.array([row["component_" + name] for name in COMPONENTS], dtype=float)
            score = float(row["original_score"])
            if (int(row["start_idx"]) != i - length or int(row["end_idx"]) != i - 1
                    or not np.isfinite(parts).all() or ((parts < 0) | (parts > 1)).any()
                    or not np.isfinite(score) or not 0 <= score <= 1
                    or abs(float(parts.mean()) - score) > 1e-12):
                raise RuntimeError("Scoring ledger failed equal-eight or seed validation.")
            scores[i, LOOKBACKS.index(length)] = score
    return scores


def implementation_hash():
    """Hash the packaged calculation code, independent of installation path."""
    root = Path(__file__).parent
    digest = hashlib.sha256()
    paths = [Path(__file__), root / "io.py", root / "_version.py",
             *root.glob("core/*.py"), *root.glob("_vendor/cdf/*.py")]
    for path in sorted(paths):
        digest.update(path.relative_to(root).as_posix().encode() + b"\0" + path.read_bytes())
    return digest.hexdigest()


def base_calculation_hash():
    """Fingerprint the pinned score/state calculation independently of block assembly."""
    root = Path(__file__).parent
    digest = hashlib.sha256()
    paths = [root / "io.py", *(path for path in root.glob("core/*.py") if path.name != "blocks.py"),
             *root.glob("_vendor/cdf/*.py")]
    for path in sorted(paths):
        digest.update(path.relative_to(root).as_posix().encode() + b"\0" + path.read_bytes())
    return digest.hexdigest()


@dataclass
class AnalysisResult:
    """Calculation and evidence. Cases retain local indices across reset barriers."""
    bars: pd.DataFrame
    scores: pd.DataFrame
    states: list[dict]
    events: pd.DataFrame
    evidence: pd.DataFrame
    measurement: dict
    cases: list[dict]
    metadata: dict

    def to_frame(self) -> pd.DataFrame:
        """One row per valid closed bar, joined to its already-published state."""
        rows = []
        for case in self.cases:
            for bar, state in zip(case["bars"], case["states"]):
                rows.append({**bar, **state, "case_id": case["id"]})
        return pd.DataFrame(rows)

    def to_dict(self) -> dict:
        exported = self.export_blocks()
        return json_safe({"kind": "consolidation-detector-v12.1", "metadata": self.metadata,
                          "measurement": self.measurement, "cases": self.cases,
                          "blocks": exported["blocks"], "block_rejections": exported["rejections"]})

    @property
    def blocks(self) -> list[dict]:
        """Full blocks observed by this result's cutoff; active/censored are retained."""
        return self.export_blocks()["blocks"]

    def export_blocks(self, as_of=None, *, training_only=False) -> dict:
        """Rebuild a causal prefix; training includes only accepted completed blocks.

        Historical block starts may precede detection. Final bounds and outcomes
        are labels, not features available at those historical starts. A censored
        ending is never an observed breakout or an automatic negative example.
        """
        from .core.blocks import assemble_blocks
        cutoff = self.metadata["as_of"] if as_of is None else as_of
        result = assemble_blocks(self.cases, as_of=cutoff)
        blocks = result["blocks"]
        if training_only:
            blocks = [block for block in blocks
                      if block["status"] == "accepted" and block["completed"]
                      and not block["censored"] and block["end_known_at"] is not None]
        return json_safe({**result, "kind": "training-consolidation-blocks" if training_only
                          else "observed-consolidation-blocks", "version": __version__,
                          "run_id": self.metadata["run_id"], "blocks": blocks,
                          "training_only": bool(training_only),
                          "price_mode": self.metadata.get("price_mode", "raw"),
                          "base_profile": "12.0.0"})

    def export_phases(self, as_of=None) -> dict:
        """Only phases known at the requested replay close (requires app extra)."""
        from .ui.chart import compose_view
        cutoff = self.metadata["as_of"] if as_of is None else as_of
        view = compose_view(self.cases, cutoff, history_limit=None)
        return json_safe({"kind": "published-consolidation-phases", "version": "12.0.0",
                          "run_id": self.metadata["run_id"], "as_of": cutoff,
                          "price_mode": self.metadata.get("price_mode", "raw"),
                          "phases": view["phases"]})


def analyze(data: pd.DataFrame, *, as_of=None, interval=None,
            price_mode: str = "raw",
            progress: Callable[[int, int], None] | None = None) -> AnalysisResult:
    """Calculate pinned v12 evidence and v12.1 full blocks without fitting thresholds.

    ``price_mode='raw'`` uses separate contract histories, preserving the
    original profile. ``'continuous'`` accepts an already adjusted coherent
    series, retains feature/scoring history across real contract changes, and
    restarts anchors and confirmation proofs at every roll. It never performs
    price adjustment or chooses a roll schedule itself. Real contract labels
    are required in this mode. Explicit segment/valid barriers reset both
    history and state in either mode. Missing periods alone do not reset:
    callers know the instrument's session calendar.
    ``progress(done, total)`` reports actual original scorer calls.
    """
    from .core.scoring import score_bars
    from .core.continuous import score_continuous_bars
    from .core.policy import derive_product_policy

    if price_mode not in ("raw", "continuous"):
        raise ValueError("price_mode must be 'raw' or 'continuous'.")
    if price_mode == "continuous" and (not isinstance(data, pd.DataFrame) or "contract" not in data):
        raise ValueError("Continuous input requires the real contract column; retain contract identifiers at rolls.")
    frame, cutoff, product = _closed_frame(data, as_of=as_of, interval=interval)
    changes = pd.Series(False, index=frame.index)
    if price_mode == "raw":
        changes |= frame["contract"].ne(frame["contract"].shift())
    if "segment" in frame:
        changes |= frame["segment"].ne(frame["segment"].shift())
    changes |= ~frame["valid"] | ~frame["valid"].shift(fill_value=False)
    groups = [g.reset_index(drop=True) for _, g in frame.groupby(changes.cumsum(), sort=False) if g["valid"].all()]
    total = sum(max(0, len(g) - max(40, length)) for g in groups for length in LOOKBACKS)
    cases, matrices, events, evidence, measurements = [], [], [], [], []
    done_before = 0
    if progress:
        progress(0, total)
    for number, group in enumerate(groups):
        bars = json_safe(group[["time", "available_at", "contract", "input_index", *OHLC]].to_dict("records"))
        identity = json.dumps(bars, sort_keys=True, separators=(",", ":"), allow_nan=False)
        label = str(group['contract'].iloc[0]) if price_mode == "raw" else "price-mode=continuous"
        stream_id = f"{product}|{label}|{bars[0]['time']}|segment-{number}"
        identifier = "v12-" + hashlib.sha256(stream_id.encode()).hexdigest()[:24]
        scorer = score_bars if price_mode == "raw" else score_continuous_bars
        matrix, measured = scorer(group, group["available_at"], as_of=cutoff,
                                 progress=(lambda n, _total: progress(done_before + n, total)) if progress else None)
        values = _matrix_values(group, matrix)
        policy_kwargs = {"preserve_history": True} if price_mode == "continuous" else {}
        derived = derive_product_policy(group, values, group["available_at"], as_of=cutoff,
                                        stream_id=stream_id, **policy_kwargs)
        matrix = matrix.copy()
        matrix["case_id"] = identifier
        matrices.append(matrix)
        for key, target in (("events", events), ("evidence", evidence)):
            table = derived.get(key)
            if table is not None:
                table = pd.DataFrame(table).copy()
                table["case_id"] = identifier
                target.append(table)
        coverage = {"verified": True, "warmup_end_idx": min(39, len(group) - 1),
                    "calculated_ranges": [{"start_idx": 40, "end_idx": len(group) - 1}] if len(group) > 40 else [],
                    "score_attempts": len(matrix), "status_counts": measured["status_counts"]}
        cases.append({"id": identifier, "stream_id": stream_id, "product": product,
                      "contract": str(group["contract"].iloc[0]) if price_mode == "raw" else "continuous", "bars": bars,
                      "states": json_safe(derived["states"]), "events": json_safe(derived["events"]),
                      "transitions": json_safe(derived["transitions"]),
                      "coverage": coverage, "evaluation_start_idx": 40,
                      "input_sha256": hashlib.sha256(identity.encode()).hexdigest()})
        if price_mode == "continuous":
            cases[-1]["price_mode"] = "continuous"
        measurements.append(measured)
        done_before += measured["actual_call_count"]
    if progress:
        progress(done_before, total)
    code_hash = implementation_hash()
    run_id = hashlib.sha256(json.dumps([code_hash, product, price_mode,
        [(c["stream_id"], c["input_sha256"]) for c in cases]]).encode()).hexdigest()
    join = lambda tables: pd.concat(tables, ignore_index=True) if tables else pd.DataFrame()
    measurement = {"actual_call_count": done_before, "expected_calls": total,
                   "segments": measurements, "closed_rows": len(frame),
                   "valid_rows": int(frame["valid"].sum()), "excluded_rows": int((~frame["valid"]).sum())}
    metadata = {"version": __version__, "base_profile": "12.0.0",
                "base_calculation_sha256": base_calculation_hash(),
                "block_profile": "confirmed-witness-fixed-reference-ohlc-exit",
                "as_of": cutoff.isoformat(), "product": product,
                "run_id": run_id, "implementation_sha256": code_hash,
                "raw_threshold": .45, "lookbacks": list(LOOKBACKS), "warmup_previous_bars": 40,
                "price_mode": price_mode,
                "history_policy": "preserve across contract rolls" if price_mode == "continuous" else "reset on contract rolls",
                "phase_policy": "new anchor and fresh confirmation after contract roll",
                "gap_policy": "explicit segment and valid=false reset all history and state",
                "quality_is_not_probability": True}
    return AnalysisResult(frame, join(matrices), [s for c in cases for s in c["states"]],
                          join(events), join(evidence), measurement, cases, metadata)
