"""Real Streamlit execution with bundled examples and replay widget identity."""
from pathlib import Path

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
