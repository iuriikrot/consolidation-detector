"""Private evidence stage of the consolidation detector.

Opaque protocol identifiers retain extraction provenance; this module is not
an independently selectable detector."""
from __future__ import annotations




import hashlib

import numpy as np
import pandas as pd

from ._events import CURRENT_WATCH_COLUMNS, _empty_events
from .input import DEFAULT_LOOKBACKS
from .geometry import evaluate_range_gate, range_geometry
from ._raw import _RawConfiguration, prepare_research_case, run_variant


# Immutable compatibility identifiers of the extracted calculation, not a selectable version.
PROTOCOL_ID = "cdf-quality-v10-coherent-range-witness"
PROTOCOL_SHA256 = "95bbecfc688dcf0be50da225266e1debfab03d90569700e551ae832aecbb9226"
CURRENT_LOOKBACKS = tuple(range(8, 51))
RAW_THRESHOLD = .45
PERSISTENCE = 2
STATES = ("inactive", "forming", "consolidating", "directional_inside", "uncertain", "ended")
RAW_VARIANT = _RawConfiguration()
ORIGINAL_PAIRS = tuple(zip(DEFAULT_LOOKBACKS[:-1], DEFAULT_LOOKBACKS[1:]))

EVIDENCE_COLUMNS = (
    "idx", "available_at", "lookback", "current_start_idx", "current_end_idx",
    "current_low", "current_high", "prior_start_idx", "prior_end_idx",
    "prior_low", "prior_high", "prior_band_inside", "current_repeated",
    "seed_repeated", "current_directional", "current_direction", "raw_score",
    "raw_eligible", "raw_finite", "raw_passing", "raw_stable",
    "raw_bracketing_pairs", "current_repeated_streak", "first_confirmation_streak",
    "repeated_reasons", "seed_repeated_reasons", "directional_reasons",
    "efficiency", "edge_legs", "center_shift", "r_squared",
    "body_directional", "body_direction", "local_direction", "single_eligible",
    "growing_prior_start_idx", "growing_prior_end_idx", "growing_prior_low",
    "growing_prior_high", "growing_prior_band_inside", "rolling_compatible",
    "growing_compatible", "qualified", "predecessor_kind", "predecessor_lookback",
    "first_support_pairs",
)

_EVIDENCE_INTEGERS = {
    "idx", "lookback", "current_start_idx", "current_end_idx",
    "current_repeated_streak", "first_confirmation_streak", "edge_legs",
}
_EVIDENCE_FLOATS = {
    "current_low", "current_high", "prior_start_idx", "prior_end_idx",
    "prior_low", "prior_high", "raw_score", "efficiency", "center_shift", "r_squared",
    "growing_prior_start_idx", "growing_prior_end_idx", "growing_prior_low",
    "growing_prior_high", "predecessor_lookback",
}
_EVIDENCE_BOOLEANS = {
    "prior_band_inside", "current_repeated", "seed_repeated", "current_directional",
    "raw_eligible", "raw_finite", "raw_passing", "raw_stable", "body_directional",
    "single_eligible", "growing_prior_band_inside", "rolling_compatible",
    "growing_compatible", "qualified",
}


def _direction(features, values):
    reasons = []
    if not features["has_motion"]:
        reasons.append("no_price_motion")
    if features["efficiency"] < 2 / 3:
        reasons.append("directional_efficiency_below_two_thirds")
    if features["r_squared"] < .80:
        reasons.append("directional_r_squared_below_point_eight")
    accepted = not reasons
    direction = ("up" if values[-1] > values[0] else "down") if accepted else None
    return accepted, direction, tuple(reasons)


def _bracketing_pairs(length, stable_pairs):
    return tuple(pair for pair in stable_pairs if pair[0] <= length <= pair[1])


def _snapshot(index, available_at):
    return {
        "idx": index, "available_at": available_at, "state": "inactive",
        "reason": "no_alive_raw_candidate", "episode_id": None, "anchor_alive": False,
        "candidate_known_at": None, "first_confirmation_at": None, "phase_id": None,
        "phase_known_at": None, "seed_start_idx": None, "seed_end_idx": None,
        "anchor_low": None, "anchor_high": None, "anchor_lookback": None,
        "current_lookback": None, "current_low": None, "current_high": None,
        "local_direction": None, "close_direction": None, "body_direction": None,
        "broad_range_supported": False, "scale_conflict": False,
        "wick_excursion": False, "raw_supported_lookbacks": (),
        "repeated_lookbacks": (), "directional_lookbacks": (),
        "witness_start_idx": None, "witness_predecessor": None,
    }


def derive_quality_state(bars, scores, available_at, as_of=None, *, stream_id="stream",
                         preserve_history=False):
    """Build fixed raw and current-window evidence through the closed prefix.

    Scores remain in the original five-column bank. NaN is unavailable. The
    raw engine alone owns admission, immutable anchors, disjoint seeds and
    exits. Witness persistence joins only the immediately preceding eligible
    observation in that raw episode, either rolling or with the same start.
    ``preserve_history=True`` keeps continuous price geometry across real
    contract rolls, while raw support and proof persistence still reset.
    """
    if not isinstance(stream_id, str) or not stream_id.strip():
        raise ValueError("stream_id must be a nonempty string.")
    case = prepare_research_case(bars, scores, available_at, as_of=as_of,
                                 preserve_history=preserve_history)
    raw = run_variant(case, RAW_VARIANT, include_extends=True)
    namespace = hashlib.sha256(stream_id.encode("utf-8")).hexdigest()[:16]
    events = raw["events"].loc[:, list(CURRENT_WATCH_COLUMNS)].copy()
    if events.empty:
        events = _empty_events()
    else:
        names = {
            row.episode_id: f"cdf-q10-{namespace}-{int(row.segment_idx):04d}-{int(row.detected_idx):08d}"
            for row in events.itertuples() if row.event_type == "open"
        }
        events["episode_id"] = events["episode_id"].map(names)
        # Translate the raw opening fact into the final event vocabulary.
        events.loc[events.event_type.eq("open"), "reason"] = "raw_candidate_recognized"
    by_index = {int(row["observed_idx"]): row for row in events.to_dict("records")}
    frame = pd.DataFrame({"open": case.opening, "high": case.high,
                          "low": case.low, "close": case.close})

    states, transitions, evidence_rows = [], [], []
    # Geometry persists independently of proof eligibility, so each exact
    # closed current window is computed once and reused as tomorrow's prior.
    previous_geometry, previous_proofs = {}, {}
    previous_passing = np.zeros(len(DEFAULT_LOOKBACKS), dtype=bool)
    previous = active = None

    for i in range(len(case)):
        changed = bool(i and case.segments[i] != case.segments[i - 1])
        raw_event = by_index.get(i)
        stopped = bool(raw_event is not None and raw_event["event_type"] == "close")
        if changed:
            previous_geometry = {}
        if changed or stopped:
            previous_proofs = {}
            previous_passing[:] = False
        passing = case.finite_call[i] & (case.scores[i] > RAW_THRESHOLD)
        stable_pairs = tuple(
            pair for j, pair in enumerate(ORIGINAL_PAIRS)
            if passing[j] and passing[j + 1] and previous_passing[j] and previous_passing[j + 1]
        )
        # The raw engine consumes no score mask on a stopping close. The next
        # close is the first fresh observation, not a stable pair by itself.
        previous_passing = passing.copy() if not stopped else np.zeros_like(passing)
        snapshot = _snapshot(i, case.available_at[i])
        snapshot["raw_supported_lookbacks"] = tuple(
            length for length in DEFAULT_LOOKBACKS if any(length in pair for pair in stable_pairs))
        current = {}
        local = i - int(case.segment_start[i])
        for length in CURRENT_LOOKBACKS:
            if local + 1 < length:
                break
            start = i - length + 1
            seed = frame.iloc[start:i + 1]
            features = range_geometry(seed)
            repeated = evaluate_range_gate(features, "repeated")
            directional, direction, direction_reasons = _direction(features, case.close[start:i + 1])
            prior = previous_geometry.get(length)
            growing_prior = previous_geometry.get(length - 1) if length > 8 else None
            prior_inside = bool(prior is not None and prior["current_low"] <= case.close[i]
                                <= prior["current_high"])
            growing_inside = bool(growing_prior is not None
                                  and growing_prior["current_start_idx"] == start
                                  and growing_prior["current_low"] <= case.close[i]
                                  <= growing_prior["current_high"])
            column = DEFAULT_LOOKBACKS.index(length) if length in DEFAULT_LOOKBACKS else None
            finite = bool(column is not None and case.finite_call[i, column])
            row = {
                "idx": i, "available_at": case.available_at[i], "lookback": length,
                "current_start_idx": start, "current_end_idx": i,
                "current_low": float(case.low[start:i + 1].min()),
                "current_high": float(case.high[start:i + 1].max()),
                "prior_start_idx": prior["current_start_idx"] if prior is not None else None,
                "prior_end_idx": i - 1 if prior is not None else None,
                "prior_low": prior["current_low"] if prior is not None else None,
                "prior_high": prior["current_high"] if prior is not None else None,
                "prior_band_inside": prior_inside,
                "current_repeated": bool(repeated["accepted"]),
                "seed_repeated": bool(prior is not None and prior["current_repeated"]),
                "current_directional": directional, "current_direction": direction,
                "raw_score": float(case.scores[i, column]) if finite else None,
                "raw_eligible": bool(column is not None and case.eligible_call[i, column]),
                "raw_finite": finite, "raw_passing": bool(column is not None and passing[column]),
                "raw_stable": any(length in pair for pair in stable_pairs),
                "raw_bracketing_pairs": _bracketing_pairs(length, stable_pairs),
                "current_repeated_streak": 0, "first_confirmation_streak": 0,
                "repeated_reasons": tuple(repeated["reasons"]),
                "seed_repeated_reasons": (prior["repeated_reasons"] if prior is not None
                                          else ("preceding_window_unavailable",)),
                "directional_reasons": direction_reasons,
                **{key: features[key] for key in ("efficiency", "edge_legs", "center_shift", "r_squared")},
                "body_directional": False, "body_direction": None,
                "local_direction": None, "single_eligible": False,
                "growing_prior_start_idx": (growing_prior["current_start_idx"]
                                             if growing_prior is not None else None),
                "growing_prior_end_idx": i - 1 if growing_prior is not None else None,
                "growing_prior_low": growing_prior["current_low"] if growing_prior is not None else None,
                "growing_prior_high": growing_prior["current_high"] if growing_prior is not None else None,
                "growing_prior_band_inside": growing_inside,
                "rolling_compatible": False, "growing_compatible": False,
                "qualified": False, "predecessor_kind": None,
                "predecessor_lookback": None, "first_support_pairs": (),
            }
            current[length] = row

        shortest = current.get(8)
        if shortest is not None:
            body_seed = frame.iloc[i - 7:i + 1].copy()
            body_mid = (case.opening[i - 7:i + 1] + case.close[i - 7:i + 1]) / 2
            body_seed["close"] = body_mid
            body_directional, body_direction, _ = _direction(range_geometry(body_seed), body_mid)
            shortest.update(body_directional=body_directional, body_direction=body_direction)
            local_direction = shortest["current_direction"] or body_direction
            snapshot.update(current_lookback=8, current_low=shortest["current_low"],
                            current_high=shortest["current_high"], local_direction=local_direction,
                            close_direction=shortest["current_direction"], body_direction=body_direction)
            snapshot["broad_range_supported"] = any(
                row["current_repeated"] for length, row in current.items() if length > 8)
            snapshot["scale_conflict"] = bool(local_direction is not None
                                               and snapshot["broad_range_supported"])
        snapshot["repeated_lookbacks"] = tuple(
            length for length, row in current.items() if row["current_repeated"])
        snapshot["directional_lookbacks"] = tuple(
            length for length, row in current.items()
            if row["current_directional"] or row["body_directional"])

        if raw_event is not None and raw_event["event_type"] == "open":
            previous_proofs = {}
            active = {**raw_event, "candidate_known_at": case.available_at[i],
                      "first_confirmation_at": None, "phase_count": 0}
        proofs = {}
        if active is not None:
            snapshot.update(
                episode_id=active["episode_id"], anchor_alive=not stopped,
                candidate_known_at=active["candidate_known_at"],
                first_confirmation_at=active["first_confirmation_at"],
                seed_start_idx=int(active["start_idx"]), seed_end_idx=int(active["score_input_end_idx"]),
                anchor_low=float(active["low"]), anchor_high=float(active["high"]),
                anchor_lookback=int(active["lookback"]),
                wick_excursion=bool(raw_event["wick_excursion"]),
            )
            if stopped:
                snapshot.update(state="ended", reason=raw_event["reason"])
                active = None
            else:
                for length, row in current.items():
                    row["local_direction"] = snapshot["local_direction"]
                    eligible = bool(row["current_repeated"] and row["prior_band_inside"]
                                    and snapshot["local_direction"] is None)
                    row["single_eligible"] = eligible
                    if not eligible:
                        continue
                    predecessors = []
                    rolling = previous_proofs.get(length)
                    growing = previous_proofs.get(length - 1) if length > 8 else None
                    if rolling is not None:
                        row["rolling_compatible"] = True
                        predecessors.append(("rolling", rolling))
                    if (growing is not None and row["growing_prior_band_inside"]
                            and growing["current_start_idx"] == row["current_start_idx"]):
                        row["growing_compatible"] = True
                        predecessors.append(("growing", growing))
                    row["current_repeated_streak"] = 1 + max(
                        (prior["current_repeated_streak"] for _, prior in predecessors), default=0)
                    row["first_confirmation_streak"] = int(bool(row["raw_bracketing_pairs"]))
                    for kind, prior in predecessors:  # rolling has fixed precedence
                        shared = tuple(pair for pair in row["raw_bracketing_pairs"]
                                       if pair in prior["raw_bracketing_pairs"])
                        if active["first_confirmation_at"] is None and not shared:
                            continue
                        row.update(qualified=True, predecessor_kind=kind,
                                   predecessor_lookback=prior["lookback"], first_support_pairs=shared)
                        if shared:
                            row["first_confirmation_streak"] = PERSISTENCE
                        break
                    proofs[length] = row
                if snapshot["scale_conflict"]:
                    snapshot.update(state="uncertain", reason="local_direction_conflicts_with_broad_repetition")
                elif snapshot["local_direction"] is not None:
                    snapshot.update(state="directional_inside", reason="shortest_current_window_directional")
                else:
                    selected = next((row for row in current.values() if row["qualified"]), None)
                    if selected is not None:
                        if active["first_confirmation_at"] is None:
                            active["first_confirmation_at"] = case.available_at[i]
                        if (previous is None or previous["state"] != "consolidating"
                                or previous["episode_id"] != active["episode_id"]):
                            active["phase_count"] += 1
                            active["phase_id"] = f"{active['episode_id']}-phase-{active['phase_count']:04d}"
                            active["phase_known_at"] = case.available_at[i]
                        snapshot.update(state="consolidating", reason="repeated_current_motion_confirmed",
                                        current_lookback=selected["lookback"],
                                        current_low=selected["current_low"], current_high=selected["current_high"],
                                        phase_id=active["phase_id"], phase_known_at=active["phase_known_at"],
                                        witness_start_idx=selected["current_start_idx"],
                                        witness_predecessor=selected["predecessor_kind"])
                    elif active["first_confirmation_at"] is None:
                        snapshot.update(state="forming", reason="first_repeated_confirmation_pending")
                    else:
                        snapshot.update(state="uncertain", reason="current_repeated_confirmation_insufficient")
                snapshot["first_confirmation_at"] = active["first_confirmation_at"]

        states.append(snapshot)
        if previous is None or any(snapshot[key] != previous[key]
                                   for key in ("state", "episode_id", "phase_id")):
            transitions.append({**snapshot,
                                "previous_state": previous["state"] if previous is not None else None,
                                "previous_episode_id": previous["episode_id"] if previous is not None else None,
                                "previous_phase_id": previous["phase_id"] if previous is not None else None})
        previous = snapshot
        previous_proofs = proofs
        previous_geometry = current
        evidence_rows.extend(current.values())

    evidence = pd.DataFrame.from_records(evidence_rows, columns=EVIDENCE_COLUMNS)
    # A short prefix may contain only missing predecessor/raw values. Pin
    # schemas now so future observations never change a historical dtype.
    evidence = evidence.astype({**{key: "int64" for key in _EVIDENCE_INTEGERS},
                                **{key: "float64" for key in _EVIDENCE_FLOATS},
                                **{key: "bool" for key in _EVIDENCE_BOOLEANS}})
    evidence["available_at"] = pd.to_datetime(evidence["available_at"], utc=True)
    return {
        "kind": "cdf_regime_state_result", "events": events, "states": states,
        "transitions": transitions, "evidence": evidence,
        "coverage": {**case.coverage, "closed_bars": len(case),
                     "current_geometry_windows": len(evidence_rows),
                     "current_geometry_by_lookback": {str(length): sum(
                         row["lookback"] == length for row in evidence_rows) for length in CURRENT_LOOKBACKS}},
        "config": {"protocol_id": PROTOCOL_ID, "protocol_sha256": PROTOCOL_SHA256,
                   "stream_id": stream_id, "lookbacks": DEFAULT_LOOKBACKS,
                   "current_lookbacks": CURRENT_LOOKBACKS, "raw_threshold": RAW_THRESHOLD,
                   "persistence": PERSISTENCE,
                   "market_quality": "unvalidated fixed development-derived operational hypothesis",
                   **({"preserve_history": True,
                       "roll_policy": "preserve continuous feature context; reset candidates and phases"}
                      if preserve_history else {})},
    }
