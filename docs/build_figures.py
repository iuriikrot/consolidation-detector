"""Rebuild 12.1 block illustrations from saved base cases; no CDF calls."""
import gzip
import hashlib
import html
import json
from pathlib import Path
from xml.etree import ElementTree as ET

from consolidation_detector.core.blocks import PROTOCOL_ID, assemble_blocks
from consolidation_detector.ui.chart import compose_view
from consolidation_detector.ui.blocks import build_blocks
from consolidation_detector.ui.block_chart import render_block_chart
from consolidation_detector.ui.traffic import build_traffic

ROOT = Path(__file__).resolve().parents[1]
ASSETS = ROOT / "docs" / "assets"
NAMES = ("contraction", "range", "position", "hurst", "attention", "periodic", "scale", "sutte")


def load_result(stem):
    source = ROOT / "examples" / "results" / (stem + ".json.gz")
    payload = json.loads(gzip.decompress(source.read_bytes()))
    input_path = ROOT / "examples" / (stem + ".csv")
    metadata = payload.get("metadata", {})
    record = {
        "input": input_path.relative_to(ROOT).as_posix(),
        "input_sha256": hashlib.sha256(input_path.read_bytes()).hexdigest(),
        "calculation": source.relative_to(ROOT).as_posix(),
        "calculation_sha256": hashlib.sha256(source.read_bytes()).hexdigest(),
        "base_profile": metadata.get("base_profile", "v12"),
        "base_calculation_sha256": metadata.get("base_calculation_sha256", metadata.get("implementation_sha256")),
    }
    return payload, record


def render_snapshot(cases, cutoff, filename, *, history_limit=None):
    view = compose_view(cases, cutoff, history_limit=history_limit)
    traffic = build_traffic(cases, cutoff, view)
    blocks = build_blocks(cases, cutoff, view)
    svg = render_block_chart(view, traffic, blocks)
    (ASSETS / filename).write_text(svg)
    tree = ET.fromstring(svg)
    assert not any(item.attrib.get("class") == "traffic-phase-frame" for item in tree)
    assert not any(item.attrib.get("class") == "traffic-candidate-levels" for item in tree)
    assert sum(item.attrib.get("class") == "full-block-frame" for item in tree) == len(blocks["boxes"])
    return view, blocks


def component_figure(payload):
    case = payload["cases"][0]
    candidate_idx = next(state["idx"] for state in case["states"] if state["candidate_known_at"] is not None)
    row = next(row for row in payload["scores"] if row["decision_idx"] == candidate_idx and row["lookback"] == 12)
    svg = ['<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 1100 435" role="img" '
           'aria-label="Восемь компонент базового CDF-балла AAPL">',
           '<rect width="1100" height="435" rx="16" fill="#f8fafc"/>',
           '<g font-family="DejaVu Sans,Arial,sans-serif" fill="#0f172a">',
           '<text x="28" y="38" font-size="22" font-weight="bold">Сохранённый base: AAPL, CDF L=12</text>',
           f'<text x="28" y="66" font-size="16">Публикация UTC {html.escape(row["available_at"])}; '
           f'балл = {row["original_score"]:.6f}</text>']
    for n, name in enumerate(NAMES):
        value = row["component_" + name]
        y = 100 + n * 32
        svg.extend([
            f'<text x="28" y="{y + 16}" font-size="16">{name}</text>',
            f'<rect x="190" y="{y}" width="700" height="23" rx="3" fill="#e2e8f0"/>',
            f'<rect x="190" y="{y}" width="{700 * value:.3f}" height="23" rx="3" fill="#2563eb"/>',
            f'<text x="910" y="{y + 17}" font-size="16">{value:.6f}</text>'
        ])
    svg.extend([
        '<text x="28" y="389" font-size="16">Каждый вклад имеет вес 1/8. Итоговый балл не является вероятностью.</text>',
        '<text x="28" y="416" font-size="14" fill="#64748b">12.1 использует первое пригодное подтверждённое окно base; этот рисунок объясняет исходную оценку.</text>',
        '</g></svg>'
    ])
    (ASSETS / "AAPL_components.svg").write_text("\n".join(svg))
    return {"decision_idx": candidate_idx, "lookback": 12, "original_score": row["original_score"]}


def main():
    ASSETS.mkdir(exist_ok=True)
    payload, aapl_record = load_result("AAPL_15min")
    cases = payload["cases"]
    case = cases[0]
    final = assemble_blocks(cases)
    first = final["blocks"][0]
    bridge_end = next(span["end_idx"] for span in first["spans"] if span["role"] == "bridge")
    snapshots = (
        ("before_detection", first["detected_idx"] - 1, "AAPL_block_before.svg"),
        ("detected", first["detected_idx"], "AAPL_block_detected.svg"),
        ("bridge", bridge_end, "AAPL_block_bridge.svg"),
        ("completed", first["updated_idx"], "AAPL_block_completed.svg"),
    )
    snapshot_records = []
    for name, index, filename in snapshots:
        cutoff = case["bars"][index]["available_at"]
        view, projected = render_snapshot(cases, cutoff, filename)
        assembled = assemble_blocks(cases, as_of=cutoff)
        record = {"name": name, "asset": "assets/" + filename, "as_of": cutoff,
                  "closed_bars": len(view["bars"]), "visible_full_frames": len(projected["boxes"]),
                  "training_eligible_count": assembled["training_eligible_count"],
                  "blocks": [{key: block.get(key) for key in (
                      "block_id", "start_idx", "end_idx", "detected_idx", "updated_idx",
                      "detected_at", "end_known_at", "status", "censored", "censor_reason",
                      "low", "high", "formation_bars", "confirmed_closes", "bridge_closes",
                      "training_eligible")} for block in assembled["blocks"]]}
        snapshot_records.append(record)
    assert [record["visible_full_frames"] for record in snapshot_records] == [0, 1, 1, 1]
    assert [record["training_eligible_count"] for record in snapshot_records] == [0, 0, 0, 1]
    assert (first["start_idx"], first["detected_idx"], first["end_idx"], first["updated_idx"]) == (33, 42, 51, 52)
    assert first["low"] == first["reference_low"] and first["high"] == first["reference_high"]
    aapl_record.update(first_block={key: value for key, value in first.items()},
                       snapshots=snapshot_records, component_example=component_figure(payload))

    roll_payload, roll_record = load_result("ES_continuous_roll_15min")
    roll_cases = roll_payload["cases"]
    roll_case = roll_cases[0]
    roll_index = next(i for i in range(1, len(roll_case["bars"]))
                      if roll_case["bars"][i]["contract"] != roll_case["bars"][i - 1]["contract"])
    roll_cutoff = roll_case["bars"][-1]["available_at"]
    roll_view, projected = render_snapshot(roll_cases, roll_cutoff, "ES_continuous_roll.svg", history_limit=120)
    assert all(not (box["source_start_idx"] < roll_index <= box["source_end_idx"]) for box in projected["boxes"])
    roll_record.update(asset="assets/ES_continuous_roll.svg", price_mode="continuous", as_of=roll_cutoff,
                       calculated_bars=len(roll_case["bars"]), displayed_bars=len(roll_view["bars"]),
                       contract_roll_index=roll_index, blocks_cross_roll=False)

    counts = []
    for source in sorted((ROOT / "examples" / "results").glob("*.json.gz")):
        saved = json.loads(gzip.decompress(source.read_bytes()))
        assembled = assemble_blocks(saved["cases"])
        counts.append({"input": source.name.removesuffix(".json.gz") + ".csv",
                       "blocks": len(assembled["blocks"]),
                       "training_eligible": assembled["training_eligible_count"],
                       "statuses": {status: sum(block["status"] == status for block in assembled["blocks"])
                                    for status in ("accepted", "rejected", "active", "censored")}})
    provenance = {
        "schema_version": 5, "application_version": "12.1.0", "base_profile": "v12",
        "block_protocol_id": PROTOCOL_ID,
        "assembler_source": "src/consolidation_detector/core/blocks.py",
        "assembler_source_sha256": hashlib.sha256((ROOT / "src" / "consolidation_detector" / "core" / "blocks.py").read_bytes()).hexdigest(),
        "aapl_example": aapl_record, "continuous_roll_example": roll_record,
        "example_block_counts": counts, "new_original_cdf_calls": 0,
        "raw_candidate_levels_visible": False, "old_green_phase_frames_visible": False,
        "synthetic": ["assets/geometry_metric.svg", "assets/recognition_clocks.svg", "assets/roll_history.svg"],
        "conceptual": ["assets/pipeline.svg", "assets/warmup_context.svg"],
        "rebuild": "python docs/build_figures.py",
    }
    (ROOT / "docs" / "figure_provenance.json").write_text(json.dumps(provenance, ensure_ascii=False, indent=2) + "\n")
    print("Built 12.1 block illustrations from saved base states; original CDF calls: 0")


if __name__ == "__main__":
    main()
