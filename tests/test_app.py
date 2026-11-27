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


def test_candidate_appears_on_publication_before_any_confirmed_colouring():
    app = AppTest.from_file(str(ROOT / 'streamlit_app.py'), default_timeout=60).run()
    assert not app.exception
    preserved = deepcopy(app.session_state['result'].cases)

    def replay(index):
        next(widget for widget in app.slider if widget.label.startswith('Исторический')).set_value(index).run()
        assert not app.exception
        chart = app.get('vega_lite_chart')[0].proto
        return json.loads(chart.spec), convert_arrow_bytes_to_pandas_df(chart.data.data)

    def candidate_frames(spec):
        return [row for layer in spec['vconcat'][0]['layer']
                for row in layer.get('data', {}).get('values', []) if 'candidate_left' in row]

    before, _ = replay(40)
    assert candidate_frames(before) == []
    published, published_rows = replay(41)
    frames = candidate_frames(published)
    assert len(frames) == 1
    assert frames[0]['candidate_left'] == frames[0]['candidate_right'] == 41
    assert frames[0]['candidate_known_at'] == '2025-10-02T17:30:00+00:00'
    assert frames[0]['first_confirmation_at'] is None
    assert published_rows.maturity_stage.isna().all()
    assert any('Первое подтверждение: пока нет' in caption.value for caption in app.caption)
    confirmed, confirmed_rows = replay(42)
    assert pd.isna(confirmed_rows.iloc[41].maturity_stage)
    assert confirmed_rows.iloc[42].maturity_stage == 'red'
    assert candidate_frames(confirmed)[0]['first_confirmation_at'] == '2025-10-02T17:45:00+00:00'
    show = next(widget for widget in app.checkbox if widget.label == 'Кандидаты с момента публикации')
    show.uncheck().run()
    assert not app.exception
    hidden = json.loads(app.get('vega_lite_chart')[0].proto.spec)
    assert candidate_frames(hidden) == []
    hidden_rows = convert_arrow_bytes_to_pandas_df(app.get('vega_lite_chart')[0].proto.data.data)
    pd.testing.assert_frame_equal(hidden_rows, confirmed_rows, check_exact=True)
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
