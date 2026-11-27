"""Historical raw-candidate levels from their actual publication closes.

These levels describe the fixed CDF anchor, including candidates which never
confirm. They do not change confirmed-phase colours, age or green outlines.
Historical seed candles never become the beginning of a displayed candidate.
"""

from .chart import compose_view
from .validation import _utc


def build_candidates(cases, as_of, visible_view):
    """Project every already-published candidate without bridging missing coverage.

    ``boxes`` use visible bar indices and immutable raw-anchor bounds. Their
    true coordinates retain the full observed fragment before display cropping.
    A calculation/source gap ends a fragment as censored; a later observation of
    that candidate starts a separate left-censored fragment. Only a contiguous,
    calculated ``ended`` close completes a fragment. A loaded-period boundary
    never supplies an otherwise unknown ending.

    ``markers`` contain the original publication close only when that actual
    calculated candle is visible. Cropping never synthesizes another marker.
    Confirmation metadata describes only facts published by ``as_of``.
    """
    cutoff = _utc(as_of)
    full = compose_view(cases, cutoff, history_limit=None)
    records = list(zip(full["bars"], full["states"], full["coverage"]))
    by_key, by_case, by_close, by_index, facts = {}, {}, {}, {}, {}
    for bar, state, coverage in records:
        key = bar["case_id"], bar["source_index"]
        if key in by_key:
            raise ValueError("Repeated candidate source coordinate.")
        by_key[key] = bar, state, coverage
        by_index[bar["index"]] = bar
        by_close[bar["case_id"], bar["available_at"]] = bar
        by_case.setdefault(bar["case_id"], []).append((bar, state, coverage))
        if coverage != "calculated" or state["episode_id"] is None:
            continue
        owner = bar["case_id"], state["episode_id"]
        publication = by_close[bar["case_id"], state["candidate_known_at"]]
        fact = facts.setdefault(owner, {
            "candidate_known_at": state["candidate_known_at"],
            "true_publication_available_at": state["candidate_known_at"],
            "true_publication_idx": publication["index"],
            "first_confirmation_at": None,
            "contract": publication.get("contract", ""),
            "low": state["anchor_low"], "high": state["anchor_high"],
            "anchor_lookback": state["anchor_lookback"],
            "seed_start_available_at": by_index[state["seed_start_idx"]]["available_at"],
            "seed_end_available_at": by_index[state["seed_end_idx"]]["available_at"],
        })
        if state["first_confirmation_at"] is not None:
            fact["first_confirmation_at"] = state["first_confirmation_at"]

    fragments = []
    last_case = records[-1][0]["case_id"] if records else None
    for case_id, history in by_case.items():
        active, previous = None, None

        def finish(*, completed=False, ended_known_at=None, reason=None):
            nonlocal active
            if active is not None:
                active.update(completed=completed, ended_known_at=ended_known_at,
                              censored=not completed, censor_reason=reason)
                fragments.append(active)
                active = None

        for bar, state, coverage in history:
            source = bar["source_index"]
            consecutive = previous is not None and previous["source_index"] + 1 == source
            contract_changed = (previous is not None
                                and previous.get("contract", "") != bar.get("contract", ""))
            if active is not None and contract_changed:
                finish(reason="contract_change")
            elif active is not None and not consecutive:
                finish(reason="source_index_gap")
            if coverage != "calculated":
                finish(reason="calculation_gap")
                previous = bar
                continue
            owner = case_id, state["episode_id"]
            if active is not None and (owner != active["owner"] or not state["anchor_alive"]):
                stopped = owner == active["owner"] and state["state"] == "ended"
                finish(completed=stopped,
                       ended_known_at=bar["available_at"] if stopped else None,
                       reason=None if stopped else "observation_interrupted")
            if (state["anchor_alive"]
                    and facts[owner]["contract"] == bar.get("contract", "")):
                if active is None:
                    candidate_at = facts[owner]["candidate_known_at"]
                    active = {
                        "owner": owner, "case_id": case_id,
                        "episode_id": state["episode_id"],
                        "contract": bar.get("contract", ""),
                        "candidate_known_at": candidate_at,
                        "true_start_idx": bar["index"], "true_end_idx": bar["index"],
                        "source_start_idx": source, "source_end_idx": source,
                        "true_start_available_at": bar["available_at"],
                        "true_end_available_at": bar["available_at"],
                        "true_start_time": bar["time"], "true_end_time": bar["time"],
                        "left_censored": bar["available_at"] != candidate_at,
                    }
                active.update(true_end_idx=bar["index"], source_end_idx=source,
                              true_end_available_at=bar["available_at"],
                              true_end_time=bar["time"])
            previous = bar
        finish(reason="active_right_edge" if case_id == last_case else "case_boundary")

    visible_by_case, markers = {}, []
    for bar in visible_view["bars"]:
        if _utc(bar["available_at"]) > cutoff:
            raise ValueError("Candidate view contains an unclosed candle.")
        key = bar["case_id"], bar["source_index"]
        if key not in by_key:
            raise ValueError("Candidate view is absent from closed history.")
        original, state, coverage = by_key[key]
        if any(bar[field] != original[field] for field in
               ("index", "time", "available_at", "open", "high", "low", "close")):
            raise ValueError("Candidate view does not match closed history.")
        if bar.get("contract", "") != original.get("contract", ""):
            raise ValueError("Candidate contract does not match closed history.")
        visible_by_case.setdefault(bar["case_id"], []).append(bar)
        if (coverage == "calculated" and state["episode_id"] is not None
                and bar["available_at"] == state["candidate_known_at"]):
            owner = bar["case_id"], state["episode_id"]
            fact = facts[owner]
            markers.append({
                "index": bar["index"], "source_index": bar["source_index"],
                "time": bar["time"], "available_at": bar["available_at"],
                "marker_price": bar["high"],
                "case_id": bar["case_id"], "episode_id": state["episode_id"],
                "contract": bar.get("contract", ""), **fact,
                "confirmed": fact["first_confirmation_at"] is not None,
            })

    boxes = []
    for fragment in fragments:
        included = [bar for bar in visible_by_case.get(fragment["case_id"], [])
                    if fragment["source_start_idx"] <= bar["source_index"] <= fragment["source_end_idx"]]
        if not included:
            continue
        first, last = included[0], included[-1]
        fact = facts[fragment["owner"]]
        item = {key: value for key, value in fragment.items() if key != "owner"}
        item.update(fact, confirmed=fact["first_confirmation_at"] is not None,
                    start_idx=first["index"], end_idx=last["index"],
                    start_available_at=first["available_at"], end_available_at=last["available_at"],
                    start_time=first["time"], end_time=last["time"],
                    clipped_left=(fragment["left_censored"]
                                  or first["source_index"] > fragment["source_start_idx"]),
                    clipped_right=last["source_index"] < fragment["source_end_idx"])
        boxes.append(item)
    boxes.sort(key=lambda item: _utc(item["start_available_at"]))
    markers.sort(key=lambda item: _utc(item["available_at"]))
    return {"boxes": boxes, "markers": markers}
