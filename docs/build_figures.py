"""Rebuild v12 Close-frame illustrations from frozen results, without scoring."""
import gzip
import hashlib
import html
import json
from pathlib import Path

from consolidation_detector.ui.chart import compose_view
from consolidation_detector.ui.consolidations import consolidations_table
from consolidation_detector.ui.traffic import DEFAULT_GREEN_FROM, DEFAULT_YELLOW_FROM, build_traffic
from consolidation_detector.ui.traffic_chart import render_traffic_chart

ROOT = Path(__file__).resolve().parents[1]
ASSETS = ROOT / "docs" / "assets"
NAMES = ("contraction", "range", "position", "hurst", "attention", "periodic", "scale", "sutte")


def frame_record(box):
    """Keep display bounds and causal clocks explicit in figure provenance."""
    keys = ("contract", "source_start_idx", "source_end_idx", "phase_known_at",
            "box_known_at", "ended_known_at", "confirmed_closes", "price_basis",
            "close_low", "close_high", "ohlc_low", "ohlc_high", "completed",
            "censored", "censor_reason")
    return {key: box[key] for key in keys}


def main():
    source = ROOT / "examples" / "results" / "AAPL_15min.json.gz"
    payload = json.loads(gzip.decompress(source.read_bytes()))
    case = payload["cases"][0]
    confirmations = [state for state in case["states"] if state["state"] == "consolidating"]
    first = confirmations[0]
    same_phase = [state for state in confirmations if state["phase_id"] == first["phase_id"]]
    green = same_phase[DEFAULT_GREEN_FROM - 1]
    cutoff = green["available_at"]
    candidate_idx = next(state["idx"] for state in case["states"]
                         if state["candidate_known_at"] == first["candidate_known_at"])
    # The second five-close phase contains a candle whose body/wicks leave its
    # Close frame. Use exactly the same available prefix for both price views.
    paired_cutoff = case["bars"][53]["available_at"]
    snapshots = (
        ("first_confirmation", first["first_confirmation_at"], "AAPL_first_confirmation.svg", "candles", None),
        ("green_frame", cutoff, "AAPL_green_confirmation.svg", "candles", None),
        ("same_prefix_candles", paired_cutoff, "AAPL_close_frames_candles.svg", "candles", 30),
        ("same_prefix_line", paired_cutoff, "AAPL_close_frames_line.svg", "line", 30),
    )
    snapshot_records = []
    for name, snapshot_cutoff, filename, chart_type, history_limit in snapshots:
        view = compose_view(payload["cases"], snapshot_cutoff, history_limit=history_limit)
        traffic = build_traffic(payload["cases"], snapshot_cutoff, view)
        (ASSETS / filename).write_text(render_traffic_chart(
            view, traffic, show_candidates=False, chart_type=chart_type),
            encoding="utf-8", newline="\n")
        table = consolidations_table(payload["cases"], snapshot_cutoff)
        snapshot_records.append({
            "name": name, "cutoff": snapshot_cutoff, "asset": "assets/" + filename,
            "chart_type": chart_type, "price_basis": "close",
            "calculated_bars": len(case["bars"]), "display_history_limit": history_limit,
            "closed_bars": len(view["bars"]),
            "historical_candidate_diagnostics": False,
            "confirmed_closes": sum(state["state"] == "consolidating" for state in view["states"]),
            "green_frames": sum(box["stage"] == "green" for box in traffic["boxes"]),
            "frames": [frame_record(box) for box in traffic["boxes"] if box["stage"] == "green"],
            "consolidation_csv_rows": len(table),
            "consolidation_csv_sha256": hashlib.sha256(table.to_csv(index=False).encode()).hexdigest(),
        })
    assert snapshot_records[0]["green_frames"] == 0
    assert snapshot_records[1]["green_frames"] == 1
    assert snapshot_records[2]["green_frames"] == snapshot_records[3]["green_frames"] == 2
    assert snapshot_records[2]["frames"] == snapshot_records[3]["frames"]
    assert snapshot_records[2]["consolidation_csv_sha256"] == snapshot_records[3]["consolidation_csv_sha256"]
    # Obsolete main-view illustration included an optional raw OHLC diagnostic.
    (ASSETS / "AAPL_candidate_publication.svg").unlink(missing_ok=True)
    row = next(row for row in payload["scores"]
               if row["decision_idx"] == candidate_idx and row["lookback"] == 12)
    svg = ['<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 1100 435" role="img" '
           'aria-label="Восемь компонент исходного балла AAPL на одном закрытии">',
           '<rect width="1100" height="435" rx="16" fill="#f8fafc"/>',
           '<g font-family="DejaVu Sans,Arial,sans-serif" fill="#0f172a">',
           '<text x="28" y="38" font-size="22" font-weight="bold">Один исходный балл: AAPL, L=12</text>',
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
        '<text x="28" y="389" font-size="16">Каждая строка имеет вес 1/8. Порог 0.45 относится к среднему, а не к отдельной строке.</text>',
        '<text x="28" y="416" font-size="14" fill="#64748b">Все значения после предусмотренной нормализации. Это эвристический балл, не вероятность.</text>',
        '</g></svg>'
    ])
    (ASSETS / "AAPL_components.svg").write_text("\n".join(svg), encoding="utf-8", newline="\n")
    roll_source = ROOT / "examples" / "results" / "ES_continuous_roll_15min.json.gz"
    roll_payload = json.loads(gzip.decompress(roll_source.read_bytes()))
    roll_cases = roll_payload["cases"]
    roll_case = roll_cases[0]
    roll_index = next(index for index in range(1, len(roll_case["bars"]))
                      if roll_case["bars"][index]["contract"] != roll_case["bars"][index - 1]["contract"])
    roll_cutoff = roll_case["bars"][-1]["available_at"]
    roll_view = compose_view(roll_cases, roll_cutoff, history_limit=120)
    roll_traffic = build_traffic(roll_cases, roll_cutoff, roll_view)
    assert all(not (box["start_idx"] < roll_index <= box["end_idx"])
               for box in roll_traffic["boxes"])
    (ASSETS / "ES_continuous_roll.svg").write_text(render_traffic_chart(
        roll_view, roll_traffic, show_candidates=False, chart_type="line"),
        encoding="utf-8", newline="\n")
    roll_record = {
        "input": "examples/ES_continuous_roll_15min.csv",
        "input_sha256": hashlib.sha256((ROOT / "examples" / "ES_continuous_roll_15min.csv").read_bytes()).hexdigest(),
        "calculation": "examples/results/ES_continuous_roll_15min.json.gz",
        "calculation_sha256": hashlib.sha256(roll_source.read_bytes()).hexdigest(),
        "asset": "assets/ES_continuous_roll.svg",
        "price_mode": "continuous",
        "chart_type": "line", "price_basis": "close",
        "historical_candidate_diagnostics": False,
        "cutoff": roll_cutoff,
        "calculated_bars": len(roll_case["bars"]),
        "displayed_bars": len(roll_view["bars"]),
        "contract_roll_index": roll_index,
        "preceding_closed_bars_at_roll": roll_index,
        "first_new_bar_start": roll_case["bars"][roll_index]["time"],
        "first_new_available_at": roll_case["bars"][roll_index]["available_at"],
        "scored_lookbacks_at_roll": sorted(row["lookback"] for row in roll_payload["scores"]
                                             if row["decision_idx"] == roll_index),
        "phase_frames_or_close_line_cross_roll": False,
        "green_frames": sum(box["stage"] == "green" for box in roll_traffic["boxes"]),
        "no_new_scoring_calls": True,
    }
    (ROOT / "docs" / "figure_provenance.json").write_text(json.dumps({
        "schema_version": 5,
        "application_version": "12.0.0",
        "mathematical_profile": "v12",
        "main_frame_price_basis": "close",
        "display_defaults": {"yellow_from": DEFAULT_YELLOW_FROM, "green_from": DEFAULT_GREEN_FROM},
        "real_examples": {
            "input": "examples/AAPL_15min.csv",
            "input_sha256": hashlib.sha256((ROOT / "examples" / "AAPL_15min.csv").read_bytes()).hexdigest(),
            "calculation": "examples/results/AAPL_15min.json.gz",
            "calculation_sha256": hashlib.sha256(source.read_bytes()).hexdigest(),
            "cutoff": cutoff,
            "candidate_known_at": first["candidate_known_at"],
            "first_confirmation_at": first["first_confirmation_at"],
            "box_known_at": cutoff,
            "component_decision_idx": candidate_idx,
            "component_lookback": 12,
            "original_score": row["original_score"],
            "no_new_scoring_calls": True,
            "snapshots": snapshot_records,
            "historical_candidate_diagnostics": False,
            "paired_price_views_identical_frames_and_csv": True,
            "supplied_ohlc_unchanged": True,
            "frame_crossing_adds_stop_rule": False,
        },
        "continuous_roll_example": roll_record,
        "synthetic": ["assets/geometry_metric.svg", "assets/recognition_clocks.svg", "assets/roll_history.svg"],
        "conceptual": ["assets/pipeline.svg", "assets/warmup_context.svg"],
        "rebuild": "python docs/build_figures.py",
    }, ensure_ascii=False, indent=2) + "\n", encoding="utf-8", newline="\n")


if __name__ == "__main__":
    main()
