"""Real Streamlit execution with bundled examples and replay widget identity."""
from pathlib import Path
from copy import deepcopy
import json

import pandas as pd
from streamlit.dataframe_util import convert_arrow_bytes_to_pandas_df
from streamlit.testing.v1 import AppTest

ROOT = Path(__file__).resolve().parents[1]


def test_bundled_examples_replay_and_scope_reset():
    app = AppTest.from_file(str(ROOT / 'streamlit_app.py'), default_timeout=60).run()
    assert not app.exception
    assert 'result' in app.session_state
    assert len(app.session_state['result'].states) == 600
    clock = next(widget for widget in app.slider if widget.label.startswith('Исторический'))
    clock.set_value(46).run()
    assert not app.exception
    assert any('02.10.2025 18:45' in caption.value for caption in app.caption)
    assert app.session_state['result'].cases[0]['states'][46]['state'] == 'consolidating'
    geometry = next(widget for widget in app.button if widget.label.startswith('Показать проверки геометрии'))
    geometry.click().run()
    assert not app.exception
    assert any('prior_band_inside' in table.value.columns for table in app.dataframe)
    generation = app.session_state['replay_generation']
    instrument = next(widget for widget in app.selectbox if widget.label.startswith('Инструмент'))
    instrument.select('ESZ5_15min.csv').run()
    assert not app.exception
    assert app.session_state['replay_generation'] > generation
    clock = next(widget for widget in app.slider if widget.label.startswith('Исторический'))
    assert clock.value == 599
    assert len(app.get('vega_lite_chart')) == 1


def test_full_block_has_historical_start_and_separate_detection_clock():
    app = AppTest.from_file(str(ROOT / 'streamlit_app.py'), default_timeout=60).run()
    assert not app.exception
    preserved = deepcopy(app.session_state['result'].cases)

    def replay(index):
        next(widget for widget in app.slider if widget.label.startswith('Исторический')).set_value(index).run()
        assert not app.exception
        chart = app.get('vega_lite_chart')[0].proto
        return json.loads(chart.spec), convert_arrow_bytes_to_pandas_df(chart.data.data)

    def frames(spec):
        return [row for layer in spec['vconcat'][0]['layer']
                for row in layer.get('data', {}).get('values', []) if 'block_left' in row]

    before, before_rows = replay(41)
    assert frames(before) == []
    assert before_rows.maturity_stage.isna().all()
    confirmed, confirmed_rows = replay(42)
    box = frames(confirmed)[0]
    assert (box['block_left'], box['block_right']) == (32.5, 42.5)
    assert box['detected_at'] == '2025-10-02T17:45:00+00:00'
    assert box['end_known_at'] is None
    assert box['status'] == 'active'
    assert (box['block_low'], box['block_high']) == (256.09, 258.18)
    assert pd.isna(confirmed_rows.iloc[41].maturity_stage)
    assert confirmed_rows.iloc[42].maturity_stage == 'red'
    bridged, _ = replay(48)
    assert len(frames(bridged)) == 1
    assert frames(bridged)[0]['bridge_closes'] == 2
    assert frames(bridged)[0]['end_known_at'] is None
    finished, finished_rows = replay(52)
    assert len(frames(finished)) == 1
    assert frames(finished)[0]['status'] == 'accepted'
    assert frames(finished)[0]['block_right'] == 51.5
    assert frames(finished)[0]['end_known_at'] == '2025-10-03T13:45:00+00:00'
    assert any('Готовых блоков для обучения: 1.' in caption.value for caption in app.caption)
    show = next(widget for widget in app.checkbox if widget.label == 'Исторические уровни исходных кандидатов')
    assert not show.value
    show.check().run()
    assert not app.exception
    diagnostic = json.loads(app.get('vega_lite_chart')[0].proto.spec)
    assert any('candidate_left' in row for layer in diagnostic['vconcat'][0]['layer']
               for row in layer.get('data', {}).get('values', []))
    diagnostic_rows = convert_arrow_bytes_to_pandas_df(app.get('vega_lite_chart')[0].proto.data.data)
    pd.testing.assert_frame_equal(diagnostic_rows, finished_rows, check_exact=True)
    assert app.session_state['result'].cases == preserved


def test_continuous_example_preserves_history_and_marks_the_roll():
    app = AppTest.from_file(str(ROOT / 'streamlit_app.py'), default_timeout=60).run()
    next(widget for widget in app.selectbox if widget.label.startswith('Инструмент')).select('ES_continuous_roll_15min.csv').run()
    assert not app.exception
    result = app.session_state['result']
    assert result.metadata['price_mode'] == 'continuous'
    assert len(result.cases) == 1
    assert result.measurement['actual_call_count'] == 2790
    chart = json.loads(app.get('vega_lite_chart')[0].proto.spec)
    assert 'ESU5' in json.dumps(chart) and 'ESZ5' in json.dumps(chart)
    assert 'Скорректированная цена' in json.dumps(chart, ensure_ascii=False)
    next(widget for widget in app.slider if widget.label.startswith('Исторический')).set_value(520).run()
    assert not app.exception
    next(widget for widget in app.button if widget.label.startswith('Показать проверки геометрии')).click().run()
    assert not app.exception
    assert not any('Прогрев:' in item.value for item in app.info)
    assert any(item.value == '0' or item.value == '—' for item in app.metric if item.label == 'Подтверждений подряд')
    next(widget for widget in app.selectbox if widget.label == 'Контракт / участок').select('ESZ5').run()
    assert not app.exception
    rows = convert_arrow_bytes_to_pandas_df(app.get('vega_lite_chart')[0].proto.data.data)
    assert set(rows.contract) == {'ESZ5'}
    assert not any('Прогрев:' in item.value for item in app.info)


def test_deployment_replaces_old_session_results_and_preserves_instrument_selection():
    app = AppTest.from_file(str(ROOT / 'streamlit_app.py'), default_timeout=60).run()
    next(widget for widget in app.selectbox if widget.label.startswith('Инструмент')).select('MSFT_15min.csv').run()
    assert not app.exception
    # A live process can keep a session object whose old class has no block API.
    app.session_state['result'] = object()
    app.session_state['_package_source_revision'] = 'previous-deployment'
    app.session_state['uploaded_input_sentinel'] = b'user-input-stays-in-session'
    app.run()
    assert not app.exception
    assert app.session_state['result'].metadata['product'] == 'MSFT'
    assert hasattr(app.session_state['result'], 'export_blocks')
    assert app.session_state['uploaded_input_sentinel'] == b'user-input-stays-in-session'
    assert app.session_state['_package_source_revision'] != 'previous-deployment'
    assert next(widget for widget in app.selectbox if widget.label.startswith('Инструмент')).value == 'MSFT_15min.csv'
    assert len(app.get('vega_lite_chart')) == 1
