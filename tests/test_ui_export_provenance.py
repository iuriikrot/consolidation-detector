"""Export snapshots retain enough context for combining future datasets."""
from copy import deepcopy
from datetime import datetime, timedelta, timezone
from io import StringIO
import json
from types import SimpleNamespace

import pandas as pd
from pandas.testing import assert_frame_equal
import pytest

from consolidation_detector import __version__, analyze
from consolidation_detector.ui.consolidations import (
    CONSOLIDATION_COLUMNS,
    export_consolidations,
)
from tests.test_ui_fixtures import fixture, synthetic_case


PROVENANCE_COLUMNS = (
    "symbol", "bar_size", "run_id", "implementation_sha256", "input_sha256",
    "source_sha256", "adapter_version", "source_revision",
)


def result_for(cases=None, *, source=None):
    cases = [synthetic_case()] if cases is None else cases
    for index, case in enumerate(cases):
        case["input_sha256"] = f"case-input-{index}"
    metadata = {
        "as_of": max(case["bars"][-1]["available_at"] for case in cases),
        "product": "ES", "run_id": "same-calculation-run",
        "implementation_sha256": "fixed-calculation-code",
        "price_mode": "raw", "source_revision": "full-package-source",
    }
    if source is not None:
        metadata["project_source"] = source
    return SimpleNamespace(cases=cases, metadata=metadata)


def row_key(row):
    return row.run_id, row.as_of, row.green_from, row.id


def test_project_export_preserves_provenance_and_complete_intersecting_phases():
    source = {
        "symbol": "ES", "bar_size": "1hour", "price_kind": "continuous",
        "input_sha256": "prepared-closed-prefix",
        "source_fingerprint": {"sha256": "complete-parquet-snapshot", "size": 1234},
        "adapter_version": "project-prepared-bars-v1",
        "source_is_point_in_time": False,
    }
    result = result_for(source=source)
    original = deepcopy(result)
    bars = result.cases[0]["bars"]
    cutoff = bars[67]["available_at"]
    table, payload = export_consolidations(
        result, cutoff,
        visible_start=bars[46]["available_at"], visible_end=bars[68]["available_at"],
    )

    assert tuple(table.columns) == (*CONSOLIDATION_COLUMNS, *PROVENANCE_COLUMNS)
    assert table.source_start_idx.tolist() == [42, 65]
    assert table.source_end_idx.tolist() == [49, 67]
    assert table.confirmed_closes.tolist() == [8, 3]
    assert table.completed.tolist() == [True, False]
    assert table.start_available_at.iloc[0] == bars[42]["available_at"]
    assert table.ended_known_at.iloc[0] == bars[50]["available_at"]
    assert pd.isna(table.ended_known_at.iloc[1])
    assert table.symbol.tolist() == ["ES", "ES"]
    assert table.bar_size.tolist() == ["1hour", "1hour"]
    assert table.input_sha256.tolist() == ["prepared-closed-prefix"] * 2
    assert table.source_sha256.tolist() == ["complete-parquet-snapshot"] * 2
    assert table.source_revision.tolist() == ["full-package-source"] * 2
    assert table.adapter_version.tolist() == ["project-prepared-bars-v1"] * 2
    assert table.run_id.tolist() == ["same-calculation-run"] * 2
    assert table.implementation_sha256.tolist() == ["fixed-calculation-code"] * 2
    assert payload["metadata"] == original.metadata
    assert payload["input_cases"] == [{
        "case_id": result.cases[0]["id"], "input_sha256": "case-input-0",
    }]
    assert payload["scope"]["visible_start"] == bars[46]["available_at"]
    assert payload["scope"]["visible_end"] == bars[68]["available_at"]
    assert payload["as_of"] == cutoff
    assert payload["kind"] == "observed-consolidations"
    assert payload["version"] == __version__
    assert table.id.str.startswith("observed-").all()
    assert payload["consolidations"] == table.to_dict("records")
    json.dumps(payload, allow_nan=False)
    assert result.metadata == original.metadata
    assert result.cases == original.cases


def test_unknown_nominal_interval_is_not_invented_from_regular_hourly_clocks():
    result = result_for()
    table, payload = export_consolidations(result)
    assert len(table) == 2
    assert table.symbol.tolist() == ["ES", "ES"]
    assert table.bar_size.isna().all()
    assert table.input_sha256.isna().all()
    assert table.source_sha256.isna().all()
    assert table.adapter_version.isna().all()
    assert all(row["bar_size"] is None for row in payload["consolidations"])
    assert "project_source" not in payload["metadata"]


def test_upload_source_provenance_and_project_source_precedence():
    result = result_for()
    result.metadata["source"] = {
        "symbol": "uploaded-symbol", "bar_size": "15min",
        "input_sha256": "uploaded-closed-prefix",
        "source_fingerprint": {"sha256": "uploaded-file"},
    }
    uploaded, payload = export_consolidations(result)
    assert uploaded.symbol.eq("uploaded-symbol").all()
    assert uploaded.bar_size.eq("15min").all()
    assert uploaded.input_sha256.eq("uploaded-closed-prefix").all()
    assert payload["metadata"]["source"] == result.metadata["source"]
    result.metadata["project_source"] = {"symbol": "ES", "bar_size": "4hour"}
    project, _ = export_consolidations(result)
    assert project.symbol.eq("ES").all()
    assert project.bar_size.eq("4hour").all()
    assert project.input_sha256.isna().all()


def test_period_bounds_are_start_inclusive_and_end_exclusive_without_clipping():
    result = result_for()
    bars = result.cases[0]["bars"]
    first_end = bars[49]["available_at"]
    included, _ = export_consolidations(result, visible_start=first_end)
    assert included.source_start_idx.tolist() == [42, 65]
    excluded, _ = export_consolidations(result, visible_start=bars[50]["available_at"])
    assert excluded.source_start_idx.tolist() == [65]
    before_first, _ = export_consolidations(result, visible_end=bars[42]["available_at"])
    assert before_first.empty


def test_period_bounds_preserve_nanoseconds_around_real_bar_closes():
    result = result_for()
    bars = result.cases[0]["bars"]
    after_first_start = bars[42]["available_at"].replace("+00:00", ".000000001+00:00")
    table, payload = export_consolidations(result, visible_end=after_first_start)
    assert table.source_start_idx.tolist() == [42]
    assert pd.Timestamp(payload["scope"]["visible_end"]) == pd.Timestamp(after_first_start)
    after_first_end = bars[49]["available_at"].replace("+00:00", ".000000001+00:00")
    table, payload = export_consolidations(result, visible_start=after_first_end)
    assert table.source_start_idx.tolist() == [65]
    assert pd.Timestamp(payload["scope"]["visible_start"]) == pd.Timestamp(after_first_end)


def test_contract_selection_keeps_other_case_hashes_as_run_context():
    first = synthetic_case()
    second = synthetic_case(contract="ESM4", start=datetime(2024, 2, 1, tzinfo=timezone.utc))
    result = result_for([first, second])
    cutoff = second["bars"][46]["available_at"]
    table, payload = export_consolidations(result, cutoff, contract="ESM4")
    assert len(table) == 1
    assert table.contract.tolist() == ["ESM4"]
    assert table.source_start_idx.tolist() == [42]
    assert table.source_end_idx.tolist() == [46]
    assert payload["scope"]["contract"] == "ESM4"
    assert len(payload["input_cases"]) == 2


def test_contract_selection_preserves_censoring_from_the_full_known_history():
    first = fixture(length=18)
    second = fixture(identifier="case-b", contract="ESM4",
                     start=datetime(2024, 2, 1, tzinfo=timezone.utc))
    result = result_for([first, second])
    cutoff = second["bars"][46]["available_at"]
    full, _ = export_consolidations(result, cutoff)
    selected, _ = export_consolidations(result, cutoff, contract="ESH4")
    expected = full.loc[full.contract == "ESH4"].reset_index(drop=True)
    assert_frame_equal(selected, expected, check_exact=True)
    assert len(selected) == 1
    assert selected.iloc[0].censor_reason == "case_boundary"
    assert selected.iloc[0].censored and not selected.iloc[0].completed


def test_empty_exports_keep_provenance_headers_and_record_selection():
    result = result_for()
    cutoff = result.cases[0]["bars"][40]["available_at"]
    table, payload = export_consolidations(result, cutoff, contract="missing-contract")
    assert table.empty
    assert tuple(table.columns) == (*CONSOLIDATION_COLUMNS, *PROVENANCE_COLUMNS)
    assert tuple(pd.read_csv(StringIO(table.to_csv(index=False))).columns) == tuple(table.columns)
    assert payload["consolidations"] == []
    assert payload["scope"]["contract"] == "missing-contract"
    assert payload["metadata"]["run_id"] == "same-calculation-run"


def test_snapshot_key_distinguishes_later_observation_and_green_threshold():
    result = result_for()
    bars = result.cases[0]["bars"]
    early, _ = export_consolidations(result, bars[46]["available_at"])
    later, _ = export_consolidations(result, bars[47]["available_at"])
    stricter, _ = export_consolidations(result, bars[46]["available_at"], green_from=4)
    early, later, stricter = early.iloc[0], later.iloc[0], stricter.iloc[0]
    assert early.id == later.id == stricter.id
    assert early.confirmed_closes == 5 and later.confirmed_closes == 6
    assert early.frame_known_at == bars[44]["available_at"]
    assert stricter.frame_known_at == bars[45]["available_at"]
    assert len({row_key(early), row_key(later), row_key(stricter)}) == 3


def test_future_prices_and_states_cannot_change_historical_export():
    result = result_for()
    cutoff = result.cases[0]["bars"][46]["available_at"]
    expected, _ = export_consolidations(result, cutoff)
    changed = deepcopy(result)
    for bar in changed.cases[0]["bars"][47:]:
        bar.update(time="FUTURE", open="FUTURE", high="FUTURE", low="FUTURE", close="FUTURE")
    for state in changed.cases[0]["states"][47:]:
        state.update(state="FUTURE", phase_id={"future": "FORBIDDEN"}, idx="FUTURE")
    actual, payload = export_consolidations(changed, cutoff)
    assert_frame_equal(actual, expected, check_exact=True)
    assert "FUTURE" not in json.dumps(payload["consolidations"])


@pytest.mark.parametrize("start,end", [
    ("2024-01-02T00:00:00Z", "2024-01-01T00:00:00Z"),
    ("2024-01-02T00:00:00Z", "2024-01-02T00:00:00Z"),
    ("2024-01-02T00:00:00", None),
])
def test_invalid_period_bounds_are_rejected(start, end):
    with pytest.raises(ValueError):
        export_consolidations(result_for(), visible_start=start, visible_end=end)


def test_export_cannot_claim_a_cutoff_beyond_the_calculated_history():
    result = result_for()
    after_history = datetime.fromisoformat(result.metadata["as_of"]) + timedelta(seconds=1)
    with pytest.raises(ValueError, match="calculated history"):
        export_consolidations(result, after_history)


def test_run_id_distinguishes_timeframes_that_share_a_case_id_without_scoring():
    results = []
    start = datetime(2024, 1, 1, tzinfo=timezone.utc)
    for duration in (timedelta(minutes=15), timedelta(hours=1)):
        data = pd.DataFrame([{
            "time": start, "available_at": start + duration,
            "symbol": "ES", "contract": "ESH4",
            "open": 100., "high": 101., "low": 99., "close": 100.,
        }])
        results.append(analyze(data, as_of="2024-01-02T00:00:00Z", price_mode="continuous"))
    assert all(result.measurement["actual_call_count"] == 0 for result in results)
    assert results[0].cases[0]["id"] == results[1].cases[0]["id"]
    assert results[0].metadata["run_id"] != results[1].metadata["run_id"]
