"""Real Streamlit execution with bundled examples and replay widget identity."""
from pathlib import Path
from copy import deepcopy
import json
from io import BytesIO
from html.parser import HTMLParser

import pandas as pd
from streamlit.delta_generator import DeltaGenerator
from streamlit.dataframe_util import convert_arrow_bytes_to_pandas_df
from streamlit.testing.v1 import AppTest

from consolidation_detector import __version__, load_csv

ROOT = Path(__file__).resolve().parents[1]


def test_guide_fragment_navigation_uses_embedded_document_base_only(monkeypatch):
    import streamlit as st

    downloads = {}
    original = st.download_button

    def capture(label, data, *args, **kwargs):
        if label == 'Скачать описание проекта HTML':
            downloads['guide'] = data
        return original(label, data, *args, **kwargs)

    class Links(HTMLParser):
        def __init__(self, body):
            super().__init__()
            self.bases, self.fragments = [], []
            self.feed(body)

        def handle_starttag(self, tag, attrs):
            attrs = dict(attrs)
            if tag == 'base':
                self.bases.append(attrs)
            if tag == 'a' and attrs.get('href', '').startswith('#'):
                self.fragments.append(attrs['href'])

    monkeypatch.setattr(st, 'download_button', capture)
    app = AppTest.from_file(str(ROOT / 'streamlit_app.py'), default_timeout=60).run()
    assert not app.exception
    frame = next(item.proto for item in app.get('iframe') if 'Описание учебного проекта' in item.proto.alt)
    embedded = Links(frame.srcdoc)
    standalone = Links(downloads['guide'])
    assert embedded.bases == [{'href': 'about:srcdoc', 'target': '_self'}]
    assert not frame.src and not standalone.bases
    assert embedded.fragments == standalone.fragments and embedded.fragments
    assert downloads['guide'] == (ROOT / 'docs' / 'guide.html').read_text(encoding='utf-8')


def test_upload_mode_offers_small_stock_and_continuous_csv_downloads(monkeypatch):
    payloads = {}
    original = DeltaGenerator.download_button

    def capture(self, label, data, *args, **kwargs):
        filename = kwargs.get('file_name', args[0] if args else None)
        if filename and filename.endswith('_sample.csv'):
            payloads[filename] = data
        return original(self, label, data, *args, **kwargs)

    monkeypatch.setattr(DeltaGenerator, 'download_button', capture)
    app = AppTest.from_file(str(ROOT / 'streamlit_app.py'), default_timeout=60).run()
    assert not app.exception
    instrument = next(widget for widget in app.selectbox if widget.label.startswith('Инструмент'))
    assert len(instrument.options) == 5
    assert not payloads
    next(widget for widget in app.radio if widget.label == 'Данные').set_value('Свой CSV').run()
    assert not app.exception
    assert set(payloads) == {'AAPL_15min_sample.csv', 'ES_continuous_15min_sample.csv'}
    stock = load_csv(BytesIO(payloads['AAPL_15min_sample.csv']))
    future = load_csv(BytesIO(payloads['ES_continuous_15min_sample.csv']))
    assert len(stock) == len(future) == 20
    assert stock.contract.unique().tolist() == ['AAPL']
    assert future.contract.tolist() == ['ESU5'] * 10 + ['ESZ5'] * 10
    for sample in (stock, future):
        assert sample.available_at.is_monotonic_increasing
        assert (sample.available_at > sample.time).all()
    assert any('поле интервала можно оставить пустым' in caption.value for caption in app.caption)
    mode = next(widget for widget in app.selectbox if widget.label == 'Тип ценового ряда')
    mode.select('continuous').run()
    assert not app.exception
    assert mode.value == 'continuous'


def test_bundled_examples_replay_and_scope_reset():
    app = AppTest.from_file(str(ROOT / 'streamlit_app.py'), default_timeout=60).run()
    assert not app.exception
    assert 'result' in app.session_state
    assert len(app.session_state['result'].states) == 600
    assert next(widget for widget in app.number_input if widget.label.startswith('Жёлтый')).value == 2
    assert next(widget for widget in app.number_input if widget.label.startswith('Зелёный')).value == 3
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


def test_candidates_remain_in_table_without_chart_diagnostic_layers():
    app = AppTest.from_file(str(ROOT / 'streamlit_app.py'), default_timeout=60).run()
    assert not app.exception
    preserved = deepcopy(app.session_state['result'].cases)
    assert not any('Диагностика' in widget.label for widget in app.checkbox)
    candidate_table = next(table.value for table in app.dataframe if 'observation_status' in table.value.columns)
    assert set(candidate_table.observation_status) == {'Завершено'}
    assert 'confirmed' in candidate_table
    assert not {'completed', 'censored'}.intersection(candidate_table.columns)

    def replay(index):
        next(widget for widget in app.slider if widget.label.startswith('Исторический')).set_value(index).run()
        assert not app.exception
        chart = app.get('vega_lite_chart')[0].proto
        spec = json.loads(chart.spec)
        layers = spec['vconcat'][0]['layer']
        assert not any(layer.get('encoding', {}).get('y', {}).get('field')
                       in {'anchor_low', 'candidate_price', 'marker_price'} for layer in layers)
        assert not any('candidate_left' in row for layer in layers
                       for row in layer.get('data', {}).get('values', []))
        return convert_arrow_bytes_to_pandas_df(chart.data.data)

    replay(40)
    published_rows = replay(41)
    candidate_table = next(table.value for table in app.dataframe if 'observation_status' in table.value.columns)
    candidate = candidate_table.iloc[-1]
    assert candidate.observation_status == 'Окончание пока неизвестно'
    assert not candidate.confirmed and pd.isna(candidate.first_confirmation_at)
    assert candidate.candidate_known_at == '2025-10-02T17:30:00+00:00'
    assert (candidate.low, candidate.high) == (254.15, 258.18)
    assert candidate.anchor_lookback == 32
    assert candidate.seed_end_available_at == '2025-10-02T17:15:00+00:00'
    assert published_rows.maturity_stage.isna().all()
    assert any('Первое подтверждение: пока нет' in caption.value for caption in app.caption)
    confirmed_rows = replay(42)
    candidate_table = next(table.value for table in app.dataframe if 'observation_status' in table.value.columns)
    candidate = candidate_table.iloc[-1]
    assert candidate.observation_status == 'Окончание пока неизвестно'
    assert candidate.confirmed
    assert candidate.first_confirmation_at == '2025-10-02T17:45:00+00:00'
    assert pd.isna(confirmed_rows.iloc[41].maturity_stage)
    assert confirmed_rows.iloc[42].maturity_stage == 'red'
    assert app.session_state['result'].cases == preserved


def test_continuous_example_preserves_history_and_marks_the_roll():
    app = AppTest.from_file(str(ROOT / 'streamlit_app.py'), default_timeout=60).run()
    next(widget for widget in app.selectbox if widget.label.startswith('Инструмент')).select('ES_continuous_roll_15min.csv').run()
    assert not app.exception
    result = app.session_state['result']
    assert result.metadata['price_mode'] == 'continuous'
    assert len(result.cases) == 1
    assert result.measurement['actual_call_count'] == 2790
    candidate_table = next(table.value for table in app.dataframe if 'observation_status' in table.value.columns)
    assert set(candidate_table.observation_status) == {'Завершено', 'Окончание пока неизвестно', 'Прервано'}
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


def test_chart_switch_keeps_signals_close_frames_and_export_table():
    app = AppTest.from_file(str(ROOT / 'streamlit_app.py'), default_timeout=60).run()
    assert not app.exception
    assert [tab.label for tab in app.tabs] == [':material/candlestick_chart: График',
                                               ':material/school: О проекте']
    preserved = deepcopy(app.session_state['result'].cases)
    run_id = app.session_state['result'].metadata['run_id']

    def capture():
        assert not app.exception
        spec = json.loads(app.get('vega_lite_chart')[0].proto.spec)
        boxes = [row for layer in spec['vconcat'][0]['layer']
                 for row in layer.get('data', {}).get('values', []) if 'phase_low' in row]
        table = next(table.value.copy() for table in app.dataframe
                     if 'frame_known_at' in table.value.columns)
        return spec, boxes, table

    candles, candle_boxes, original_table = capture()
    assert candle_boxes
    assert any(item.proto.label == 'Скачать консолидации' for item in app.get('download_button'))
    assert not any('отклонён' in item.value for item in app.subheader)
    assert not any(widget.label.startswith('Границы рамки') for widget in app.radio)
    next(widget for widget in app.radio if widget.label == 'Вид графика').set_value('Линия Close').run()
    line, line_boxes, line_table = capture()
    assert candle_boxes == line_boxes
    pd.testing.assert_frame_equal(original_table, line_table, check_exact=True)
    line_layers = line['vconcat'][0]['layer']
    assert any(layer.get('mark', {}).get('type') == 'line'
               and layer.get('encoding', {}).get('y', {}).get('field') == 'close' for layer in line_layers)
    assert not any(layer.get('encoding', {}).get('y', {}).get('field') == 'low' for layer in line_layers)
    next(widget for widget in app.select_slider if widget.label == 'Свечей на графике').set_value(80).run()
    _, _, cropped_table = capture()
    pd.testing.assert_frame_equal(original_table, cropped_table, check_exact=True)
    next(widget for widget in app.checkbox if widget.label == 'Календарная ось').check().run()
    calendar, _, calendar_table = capture()
    assert any(layer.get('encoding', {}).get('x', {}).get('field') == 'available_at'
               for layer in calendar['vconcat'][0]['layer']
               if layer.get('mark', {}).get('type') == 'line')
    pd.testing.assert_frame_equal(original_table, calendar_table, check_exact=True)
    # Hiding a popup must retain the chart specification and historical moment.
    clock = next(widget for widget in app.slider if widget.label.startswith('Исторический'))
    position = clock.value
    app.toggle(key='chart_tooltips').set_value(False).run()
    hidden, _, hidden_table = capture()
    assert hidden == calendar
    pd.testing.assert_frame_equal(calendar_table, hidden_table, check_exact=True)
    assert next(widget for widget in app.slider if widget.label.startswith('Исторический')).value == position
    app.toggle(key='chart_tooltips').set_value(True).run()
    restored, _, restored_table = capture()
    assert restored == calendar
    pd.testing.assert_frame_equal(calendar_table, restored_table, check_exact=True)
    assert app.session_state['result'].cases == preserved
    assert app.session_state['result'].metadata['run_id'] == run_id


def test_deployment_replaces_old_session_results_and_preserves_instrument_selection():
    app = AppTest.from_file(str(ROOT / 'streamlit_app.py'), default_timeout=60).run()
    next(widget for widget in app.selectbox if widget.label.startswith('Инструмент')).select('MSFT_15min.csv').run()
    assert not app.exception
    app.session_state['result'] = object()
    app.session_state['_package_source_revision'] = 'previous-deployment'
    app.session_state['uploaded_input_sentinel'] = b'user-input-stays-in-session'
    app.run()
    assert not app.exception
    assert app.session_state['result'].metadata['product'] == 'MSFT'
    assert app.session_state['result'].metadata['version'] == __version__
    assert not hasattr(app.session_state['result'], 'export_blocks')
    assert app.session_state['uploaded_input_sentinel'] == b'user-input-stays-in-session'
    assert app.session_state['_package_source_revision'] != 'previous-deployment'
    assert next(widget for widget in app.selectbox if widget.label.startswith('Инструмент')).value == 'MSFT_15min.csv'
    assert len(app.get('vega_lite_chart')) == 1
