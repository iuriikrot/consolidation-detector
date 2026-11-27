"""Causal display projection of complete 12.1 training blocks.

The core assembles the requested closed prefix afresh. Display cropping never
supplies an endpoint, revises a reference band, or moves the discovery clock.
"""

from .chart import compose_view
from .validation import _integer, _utc


def build_blocks(cases, as_of, visible_view):
    """Return full block facts, visible fragments, and actual discovery markers.

    Core indices are local to each case; chart indices use the composed source
    coordinates. ``true_*`` and ``source_*`` retain the full known block while
    ``start_idx/end_idx`` identify its displayed fragment. A historical start
    becomes visible only after ``detected_at``. The stop candle can publish an
    endpoint without belonging to the block itself.
    """
    from ..core.blocks import assemble_blocks

    cutoff = _utc(as_of)
    full = compose_view(cases, cutoff, history_limit=None)
    by_local = {(bar["case_id"], bar["source_index"]): bar for bar in full["bars"]}
    if len(by_local) != len(full["bars"]):
        raise ValueError("Repeated source coordinate in full block history.")
    visible_by_case, visible_keys = {}, set()
    for bar in visible_view["bars"]:
        if _utc(bar["available_at"]) > cutoff:
            raise ValueError("Block view contains an unclosed candle.")
        key = bar["case_id"], bar["source_index"]
        original = by_local.get(key)
        if original is None or any(bar[field] != original[field] for field in
                                   ("index", "time", "available_at", "open", "high", "low", "close")):
            raise ValueError("Block view does not match closed source history.")
        if bar.get("contract", "") != original.get("contract", "") or key in visible_keys:
            raise ValueError("Block view has an invalid contract or repeated candle.")
        visible_keys.add(key)
        visible_by_case.setdefault(bar["case_id"], []).append(bar)

    assembled = assemble_blocks(cases, as_of=cutoff.isoformat())
    boxes, markers, projected_spans, owners = [], [], [], set()
    for raw in assembled["blocks"]:
        # A future publication is skipped before its status, geometry or prices
        # are inspected, even when a caller supplies a malformed later payload.
        if _utc(raw["updated_at"]) > cutoff or _utc(raw["detected_at"]) > cutoff:
            continue
        case_id = raw["case_id"]
        identifier = raw["block_id"] if "block_id" in raw else raw["id"]
        owner = case_id, identifier
        if owner in owners:
            raise ValueError("Repeated full block record.")
        owners.add(owner)
        start = _integer(raw["start_idx"], "start_idx")
        end = _integer(raw["end_idx"], "end_idx")
        detected = _integer(raw["detected_idx"], "detected_idx")
        updated = _integer(raw["updated_idx"], "updated_idx")
        if not start <= detected <= end <= updated:
            raise ValueError("Full block coordinates are inconsistent.")
        try:
            first, last, discovery, publication = [by_local[case_id, index]
                                                  for index in (start, end, detected, updated)]
        except KeyError as exc:
            raise ValueError("Full block references an unavailable candle.") from exc
        for field, bar in (("start_available_at", first), ("end_available_at", last),
                           ("detected_at", discovery), ("updated_at", publication)):
            if _utc(raw[field]) != _utc(bar["available_at"]):
                raise ValueError("Full block clocks do not match source candles.")
        end_known = raw.get("end_known_at")
        if end_known is not None and _utc(end_known) > cutoff:
            raise ValueError("The full block endpoint is not known at this close.")
        if raw["status"] not in ("active", "accepted", "rejected", "censored"):
            raise ValueError("Unknown full block status.")
        if raw["status"] in ("accepted", "rejected") and end_known is None:
            raise ValueError("A final full block needs its endpoint publication clock.")
        try:
            all_members = [by_local[case_id, index] for index in range(start, end + 1)]
        except KeyError as exc:
            raise ValueError("Full block history contains an unavailable candle.") from exc
        if (any(bar.get("contract", "") != raw["contract"] for bar in all_members)
                or len(all_members) != raw["observed_bars"]):
            raise ValueError("A full block crosses a contract boundary or changes its candle count.")
        included = [bar for bar in visible_by_case.get(case_id, [])
                    if start <= bar["source_index"] <= end]
        if not included:
            continue
        visible_first, visible_last = included[0], included[-1]
        formation = sum(span["end_idx"] - span["start_idx"] + 1 for span in raw["spans"]
                        if span["role"] == "formation")
        item = {**raw, "block_id": identifier,
                "source_start_idx": start, "source_end_idx": end,
                "source_detected_idx": detected, "source_updated_idx": updated,
                "true_start_idx": first["index"], "true_end_idx": last["index"],
                "true_start_available_at": first["available_at"],
                "true_end_available_at": last["available_at"],
                "start_idx": visible_first["index"], "end_idx": visible_last["index"],
                "detected_idx": discovery["index"], "updated_idx": publication["index"],
                "visible_start_available_at": visible_first["available_at"],
                "visible_end_available_at": visible_last["available_at"],
                "clipped_left": visible_first["source_index"] > start,
                "clipped_right": visible_last["source_index"] < end,
                "visible_bars": len(included), "formation_closes": formation}
        boxes.append(item)
        if (case_id, detected) in visible_keys:
            markers.append({**item, "index": discovery["index"],
                            "available_at": discovery["available_at"],
                            "marker_price": discovery["high"]})
        for span in raw["spans"]:
            role = span["role"]
            if role not in ("formation", "confirmed", "bridge"):
                raise ValueError("Unknown full block span role.")
            a = _integer(span["start_idx"], "span_start_idx")
            b = _integer(span["end_idx"], "span_end_idx")
            if not start <= a <= b <= end:
                raise ValueError("A span is outside its full block.")
            members = [bar for bar in included if a <= bar["source_index"] <= b]
            if members:
                projected_spans.append({
                    "block_id": identifier, "case_id": case_id, "contract": raw["contract"],
                    "role": role, "source_start_idx": a, "source_end_idx": b,
                    "start_idx": members[0]["index"], "end_idx": members[-1]["index"],
                    "start_available_at": members[0]["available_at"],
                    "end_available_at": members[-1]["available_at"],
                    "detected_at": raw["detected_at"], "visible_bars": len(members)})
    boxes.sort(key=lambda item: _utc(item["true_start_available_at"]))
    markers.sort(key=lambda item: _utc(item["detected_at"]))
    projected_spans.sort(key=lambda item: item["start_idx"])
    return {"boxes": boxes, "markers": markers, "spans": projected_spans,
            "as_of": cutoff.isoformat()}
