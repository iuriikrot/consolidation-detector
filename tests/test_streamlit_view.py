"""Shared local/public presentation keeps full causal context behind a period."""
from copy import deepcopy
from datetime import datetime, timezone
from types import SimpleNamespace

import pandas as pd
from streamlit.dataframe_util import convert_arrow_bytes_to_pandas_df
from streamlit.testing.v1 import AppTest

from tests.test_ui_fixtures import synthetic_case


def make_app(cases, start, end):
    result = SimpleNamespace(
        cases=cases,
        scores=pd.DataFrame(columns=["case_id", "decision_idx"]),
        metadata={"run_id": "synthetic-bounded-presentation", "price_mode": "raw"},
        measurement={"excluded_rows": 0},
    )
    app = AppTest.from_string(
        "import streamlit as st\n"
        "from consolidation_detector.ui.streamlit_view import draw_result\n"
        "draw_result(st.session_state.result, visible_start=st.session_state.start, "
        "visible_end=st.session_state.end)\n",
        default_timeout=30,
    )
    app.session_state.result = result
    app.session_state.start = start
    app.session_state.end = end
    return app.run()


def test_bounded_replay_keeps_phase_origin_age_and_full_export_without_future_end():
    case = synthetic_case()
    future = synthetic_case(contract="ESM4", start=datetime(2024, 2, 1, tzinfo=timezone.utc))
    cases = [case, future]
    preserved = deepcopy(cases)
    start = case["bars"][46]["available_at"]
    end = case["bars"][68]["available_at"]
    app = make_app(cases, start, end)
    assert not app.exception
    assert not any(widget.label == "Контракт / участок" for widget in app.selectbox)
    clock = next(widget for widget in app.slider if widget.label.startswith("Исторический"))
    assert clock.value == clock.max == 21
    chart = app.get("vega_lite_chart")[0].proto
    rows = convert_arrow_bytes_to_pandas_df(chart.data.data)
    assert pd.to_datetime(rows.available_at, utc=True).tolist() == [
        pd.Timestamp(bar["available_at"]) for bar in case["bars"][46:68]
    ]
    assert rows.iloc[0].phase_age == 5
    table = next(item.value for item in app.dataframe if "frame_known_at" in item.value)
    assert table.start_available_at.tolist() == [case["bars"][42]["available_at"],
                                                case["bars"][65]["available_at"]]
    assert table.end_available_at.tolist() == [case["bars"][49]["available_at"],
                                              case["bars"][67]["available_at"]]
    assert table.confirmed_closes.tolist() == [8, 3]
    assert table.completed.tolist() == [True, False]
    assert table.ended_known_at.iloc[0] == case["bars"][50]["available_at"]
    assert pd.isna(table.ended_known_at.iloc[1])
    assert any("полные известные фазы" in caption.value for caption in app.caption)
    next(widget for widget in app.radio if widget.label == "Вид графика").set_value("Линия Close").run()
    assert not app.exception
    line_table = next(item.value for item in app.dataframe if "frame_known_at" in item.value)
    pd.testing.assert_frame_equal(line_table, table, check_exact=True)
    assert app.session_state.result.cases == preserved


def test_changed_display_period_resets_replay_without_requiring_new_result():
    case = synthetic_case()
    app = make_app([case], case["bars"][46]["available_at"], case["bars"][68]["available_at"])
    assert not app.exception
    next(widget for widget in app.slider if widget.label.startswith("Исторический")).set_value(0).run()
    generation = app.session_state.replay_generation
    app.session_state.start = case["bars"][65]["available_at"]
    app.run()
    assert not app.exception
    assert app.session_state.replay_generation > generation
    clock = next(widget for widget in app.slider if widget.label.startswith("Исторический"))
    assert clock.value == clock.max == 2
    table = next(item.value for item in app.dataframe if "frame_known_at" in item.value)
    assert table.start_available_at.tolist() == [case["bars"][65]["available_at"]]
    assert table.confirmed_closes.tolist() == [3]


def test_empty_display_period_does_not_construct_replay_or_chart():
    app = make_app([synthetic_case()], "2025-01-01T00:00:00Z", "2025-01-02T00:00:00Z")
    assert not app.exception
    assert any("В выбранном периоде нет" in message.value for message in app.info)
    assert not app.slider and not app.get("vega_lite_chart")
