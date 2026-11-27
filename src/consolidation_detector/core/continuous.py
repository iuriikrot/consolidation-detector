"""Original CDF scoring across real-contract boundaries on continuous prices.

This module does not construct or back-adjust prices. The caller supplies a
single consistently scaled continuous stream, already separated at genuine
data barriers. Removing only the contract labels lets the unchanged scorer
retain its feature history. Real contracts are restored in the call ledger;
the lifecycle layer still uses them to stop candidates and reset proofs.
"""

from __future__ import annotations

import hashlib
import json

import pandas as pd

from .input import _closed_input
from .scoring import score_bars


def score_continuous_bars(bars, available_at, *, as_of=None, start_index=0, progress=None):
    """Score one continuous price stream, preserving each decision's contract.

    Publication, eligible slots, component formulae and pure helper caches are
    those of :func:`score_bars`. There is one feature segment per invocation;
    hard data gaps must be supplied as separate invocations. The original
    instrumented hash is retained as ``feature_slot_sha256``. ``slot_sha256``
    additionally records the actual contract at each scored decision, with
    its post-scoring assignment stated explicitly in the measurement.
    """
    frame, closes, _ = _closed_input(bars, available_at, as_of)
    known_cutoff = closes[-1] if len(closes) else pd.Timestamp.now(tz="UTC")
    matrix, measurement = score_bars(
        frame.drop(columns="contract", errors="ignore"), closes,
        as_of=known_cutoff, start_index=start_index, progress=progress,
    )
    matrix = matrix.copy()
    if "contract" in frame:
        matrix["contract"] = [frame["contract"].iloc[int(index)]
                              for index in matrix["decision_idx"]]
        # Pin the empty ledger's dtype to the ordinary scorer's schema.
        if matrix.empty:
            matrix["contract"] = pd.Series(dtype="object")
    digest = hashlib.sha256()
    for row in matrix.itertuples():
        slot = [int(row.segment_idx), None if row.contract is None else str(row.contract),
                int(row.decision_idx), int(row.lookback), pd.Timestamp(row.available_at).isoformat()]
        digest.update(json.dumps(slot, separators=(",", ":")).encode() + b"\n")
    measurement = {
        **measurement,
        "feature_slot_sha256": measurement["slot_sha256"],
        "slot_sha256": digest.hexdigest(),
        "slot_contract_assignment": "actual decision contract attached after original scoring",
        "history_mode": "continuous",
        "contract_roll_resets_features": False,
    }
    return matrix, measurement
