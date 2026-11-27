"""Rebuild causal AAPL snapshots and its component chart, without scoring."""
import gzip
import hashlib
import html
import json
from pathlib import Path

from consolidation_detector.ui.chart import compose_view
from consolidation_detector.ui.candidates import build_candidates
from consolidation_detector.ui.traffic import build_traffic
from consolidation_detector.ui.traffic_chart import render_traffic_chart

ROOT = Path(__file__).resolve().parents[1]
ASSETS = ROOT / "docs" / "assets"
NAMES = ("contraction", "range", "position", "hurst", "attention", "periodic", "scale", "sutte")


def main():
    source = ROOT / "examples" / "results" / "AAPL_15min.json.gz"
    payload = json.loads(gzip.decompress(source.read_bytes()))
    case = payload["cases"][0]
    confirmations = [state for state in case["states"] if state["state"] == "consolidating"]
    first = confirmations[0]
    same_phase = [state for state in confirmations if state["phase_id"] == first["phase_id"]]
    green = same_phase[4]
    cutoff = green["available_at"]
    candidate_idx = next(state["idx"] for state in case["states"]
                         if state["candidate_known_at"] == first["candidate_known_at"])
    before_cutoff = case["bars"][candidate_idx - 1]["available_at"]
    before_view = compose_view(payload["cases"], before_cutoff, history_limit=None)
    before_candidates = build_candidates(payload["cases"], before_cutoff, before_view)
    before_record = {
        "cutoff": before_cutoff,
        "neutral_candidate_frames": len(before_candidates["boxes"]),
        "candidate_publication_markers": len(before_candidates["markers"]),
    }
    assert before_record["neutral_candidate_frames"] == 0
    assert before_record["candidate_publication_markers"] == 0
    snapshots = (
        ("candidate_publication", first["candidate_known_at"], "AAPL_candidate_publication.svg"),
        ("first_confirmation", first["first_confirmation_at"], "AAPL_first_confirmation.svg"),
        ("green_frame", cutoff, "AAPL_green_confirmation.svg"),
    )
    snapshot_records = []
    for name, snapshot_cutoff, filename in snapshots:
        view = compose_view(payload["cases"], snapshot_cutoff, history_limit=None)
        traffic = build_traffic(payload["cases"], snapshot_cutoff, view)
        candidates = build_candidates(payload["cases"], snapshot_cutoff, view)
        # Neutral publication frames are separate from historical-seed diagnostics.
        (ASSETS / filename).write_text(render_traffic_chart(
            view, traffic, show_candidates=False, candidates=candidates))
        snapshot_records.append({
            "name": name, "cutoff": snapshot_cutoff, "asset": "assets/" + filename,
            "closed_bars": len(view["bars"]),
            "neutral_candidate_frames": len(candidates["boxes"]),
            "candidate_publication_markers": len(candidates["markers"]),
            "confirmed_candidate_frames": sum(bool(box["confirmed"]) for box in candidates["boxes"]),
            "confirmed_closes": sum(state["state"] == "consolidating" for state in view["states"]),
            "green_frames": len(traffic["boxes"]),
        })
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
    (ASSETS / "AAPL_components.svg").write_text("\n".join(svg))
    (ROOT / "docs" / "figure_provenance.json").write_text(json.dumps({
        "schema_version": 2,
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
            "before_publication": before_record,
            "neutral_candidate_frame_starts_at": "publication close, never historical seed start",
            "historical_seed_diagnostics": False,
        },
        "synthetic": ["assets/geometry_metric.svg", "assets/recognition_clocks.svg"],
        "conceptual": ["assets/pipeline.svg", "assets/warmup_context.svg"],
        "rebuild": "python docs/build_figures.py",
    }, ensure_ascii=False, indent=2) + "\n")


if __name__ == "__main__":
    main()
