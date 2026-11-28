"""Witness-scoped direction and publication policy for the consolidation detector.

The pinned scorer and raw-anchor evidence remain unchanged. This pure layer
owns admission, persistence and publication clocks without backdating."""
from __future__ import annotations




import hashlib

import pandas as pd

from .evidence import (
    PROTOCOL_SHA256 as UPSTREAM_PROTOCOL_SHA256,
    derive_quality_state,
)


# Immutable compatibility identifiers of the extracted calculation, not a selectable version.
PROTOCOL_ID = "cdf-product-v11-witness-scoped-direction-priority"
PROTOCOL_SHA256 = "8a24a6e0aae63fed7e8c3ef339645b36f0ce8bde052c55e77a53fccb05bd7529"
EXTRA_EVIDENCE_COLUMNS = (
    "upstream_single_eligible", "nested_directional_lookbacks", "nested_direction_veto",
)


def _pairs(value):
    return tuple(tuple(int(item) for item in pair) for pair in value)


def derive_product_policy(bars, scores, available_at, as_of=None, *, stream_id="stream",
                          preserve_history=False):
    """Apply causal publication clocks, optionally preserving continuous price history.

    Real contract rolls always terminate old anchors/phases. Keeping feature
    history does not carry proof streaks or first-confirmation clocks across
    that lifecycle boundary. The default retains per-contract warmup parity.
    """
    upstream = derive_quality_state(bars, scores, available_at, as_of, stream_id=stream_id,
                                    preserve_history=preserve_history)
    return derive_product_policy_from_quality(upstream, stream_id=stream_id)


def derive_product_policy_from_quality(upstream, *, stream_id=None):
    """Apply final confirmation and publication clocks without detector calls.

    Inputs must describe a complete closed prefix beginning at its original
    index zero. Saved original support is reused, never interpolated. A
    directional suffix vetoes only witnesses containing that entire suffix.
    """
    if upstream["config"]["protocol_sha256"] != UPSTREAM_PROTOCOL_SHA256:
        raise ValueError("Only the pinned raw/geometry evidence schema is accepted")
    stream_id = upstream["config"]["stream_id"] if stream_id is None else stream_id
    if not isinstance(stream_id, str) or not stream_id.strip():
        raise ValueError("stream_id must be a nonempty string")
    namespace = hashlib.sha256(stream_id.encode("utf-8")).hexdigest()[:16]
    events = upstream["events"].copy(deep=True)
    names = {
        row.episode_id: f"cdf-p11-{namespace}-{int(row.segment_idx):04d}-{int(row.detected_idx):08d}"
        for row in events.itertuples() if row.event_type == "open"
    }
    if not events.empty:
        events["episode_id"] = events["episode_id"].map(names)
    grouped = {int(idx): rows.to_dict("records")
               for idx, rows in upstream["evidence"].groupby("idx", sort=False)}
    states, transitions, evidence_rows = [], [], []
    previous = active = None
    previous_proofs = {}
    for idx, original in enumerate(upstream["states"]):
        if int(original["idx"]) != idx:
            raise ValueError("A complete original closed prefix is required")
        snapshot = {**original, "episode_id": names.get(original["episode_id"]),
                    "first_confirmation_at": None, "phase_id": None, "phase_known_at": None,
                    "witness_start_idx": None, "witness_predecessor": None,
                    "nested_directional_lookbacks": (), "policy_blocked_lookbacks": ()}
        if original["episode_id"] is None:
            active, previous_proofs = None, {}
        elif active is None or active["episode_id"] != snapshot["episode_id"]:
            active = {"episode_id": snapshot["episode_id"], "first_confirmation_at": None,
                      "phase_count": 0}
            previous_proofs = {}
        current = {int(row["lookback"]): row for row in grouped.get(idx, [])}
        if 8 in current:
            snapshot.update(current_lookback=8, current_low=current[8]["current_low"],
                            current_high=current[8]["current_high"])
        directions = tuple(length for length, row in current.items()
                           if row["current_directional"])
        proofs = {}
        for length, row in current.items():
            row["raw_bracketing_pairs"] = _pairs(row["raw_bracketing_pairs"])
            nested = tuple(item for item in directions if item <= length)
            eligible = bool(active is not None and original["anchor_alive"]
                            and row["current_repeated"] and row["prior_band_inside"]
                            and original["local_direction"] is None and not nested)
            row.update(upstream_single_eligible=bool(row["single_eligible"]),
                       nested_directional_lookbacks=nested, nested_direction_veto=bool(nested),
                       single_eligible=eligible, rolling_compatible=False,
                       growing_compatible=False, qualified=False, predecessor_kind=None,
                       predecessor_lookback=None, first_support_pairs=(),
                       current_repeated_streak=0, first_confirmation_streak=0)
            if not eligible:
                continue
            predecessors = []
            rolling = previous_proofs.get(length)
            growing = previous_proofs.get(length - 1)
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
            for kind, prior in predecessors:
                shared = tuple(pair for pair in row["raw_bracketing_pairs"]
                               if pair in prior["raw_bracketing_pairs"])
                if active["first_confirmation_at"] is None and not shared:
                    continue
                row.update(qualified=True, predecessor_kind=kind,
                           predecessor_lookback=prior["lookback"], first_support_pairs=shared)
                if shared:
                    row["first_confirmation_streak"] = 2
                break
            proofs[length] = row
        blocked = tuple(length for length, row in current.items()
                        if row["upstream_single_eligible"] and row["nested_direction_veto"])
        snapshot.update(nested_directional_lookbacks=directions, policy_blocked_lookbacks=blocked)
        if active is not None:
            if not original["anchor_alive"]:
                snapshot["first_confirmation_at"] = active["first_confirmation_at"]
                active = None
            else:
                # Local direction and stopping-close precedence retain the pinned rules.
                if original["local_direction"] is not None:
                    snapshot.update(state=("uncertain" if original["scale_conflict"]
                                           else "directional_inside"))
                else:
                    selected = next((row for row in current.values() if row["qualified"]), None)
                    if selected is not None:
                        if active["first_confirmation_at"] is None:
                            active["first_confirmation_at"] = original["available_at"]
                        if (previous is None or previous["state"] != "consolidating"
                                or previous["episode_id"] != active["episode_id"]):
                            active["phase_count"] += 1
                            active["phase_id"] = f"{active['episode_id']}-phase-{active['phase_count']:04d}"
                            active["phase_known_at"] = original["available_at"]
                        snapshot.update(state="consolidating", reason="witness_scoped_repetition_confirmed",
                                        current_lookback=selected["lookback"],
                                        current_low=selected["current_low"], current_high=selected["current_high"],
                                        witness_start_idx=selected["current_start_idx"],
                                        witness_predecessor=selected["predecessor_kind"],
                                        phase_id=active["phase_id"], phase_known_at=active["phase_known_at"])
                    elif blocked:
                        snapshot.update(state="uncertain", reason="nested_current_direction_conflicts_with_witness")
                    elif active["first_confirmation_at"] is None:
                        snapshot.update(state="forming", reason="first_repeated_confirmation_pending")
                    else:
                        snapshot.update(state="uncertain", reason="current_repeated_confirmation_insufficient")
                snapshot["first_confirmation_at"] = active["first_confirmation_at"]
                snapshot["scale_conflict"] = bool(snapshot["scale_conflict"] or
                                                 (blocked and snapshot["state"] != "consolidating"))
        states.append(snapshot)
        if previous is None or any(snapshot[key] != previous[key]
                                   for key in ("state", "episode_id", "phase_id")):
            transitions.append({**snapshot,
                                "previous_state": previous["state"] if previous else None,
                                "previous_episode_id": previous["episode_id"] if previous else None,
                                "previous_phase_id": previous["phase_id"] if previous else None})
        previous, previous_proofs = snapshot, proofs
        evidence_rows.extend(current.values())
    evidence = pd.DataFrame.from_records(
        evidence_rows, columns=tuple(upstream["evidence"].columns) + EXTRA_EVIDENCE_COLUMNS)
    # Historical dtypes stay stable under prefix extension, including an
    # all-missing predecessor column before its first observed proof.
    evidence = evidence.astype(upstream["evidence"].dtypes.to_dict())
    evidence = evidence.astype({"upstream_single_eligible": "bool", "nested_direction_veto": "bool"})
    return {"kind": upstream["kind"], "events": events, "states": states,
            "transitions": transitions, "evidence": evidence,
            "coverage": dict(upstream["coverage"]),
            "config": {**upstream["config"], "stream_id": stream_id,
                       "protocol_id": PROTOCOL_ID, "protocol_sha256": PROTOCOL_SHA256,
                       "upstream_protocol_sha256": UPSTREAM_PROTOCOL_SHA256,
                       "market_quality": "unvalidated development-derived engineering hypothesis"}}
