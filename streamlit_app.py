"""Public standalone OHLC demonstration. No account or backend credentials."""
from __future__ import annotations

import gzip
import hashlib
import io
import json
from pathlib import Path
import threading

import pandas as pd
import streamlit as st

from app_bootstrap import load_local_package, reset_derived_session

ROOT = Path(__file__).resolve().parent
_project_package, PACKAGE_SOURCE_REVISION = load_local_package(ROOT)

from consolidation_detector import AnalysisResult, analyze, load_csv
from consolidation_detector.api import implementation_hash
from consolidation_detector.ui.streamlit_view import (
    PAGE_STYLE, TOOLTIP_STYLE, LABELS, explain_close, draw_result,
)

MAX_ROWS = 1000
MAX_BYTES = 2 * 1024 * 1024


@st.cache_resource
def calculation_lock():
    # One calculation per process; private uploaded results stay in session_state.
    return threading.Lock()


def bundled_result(path, data, price_mode="raw"):
    """Only trusted bundled JSON with exact file/code hashes may bypass scoring."""
    folder = ROOT / "examples" / "results"
    if not (folder / "manifest.json").exists():
        return None
    manifest = json.loads((folder / "manifest.json").read_text())
    record = next((r for r in manifest["examples"] if r["file"] == path.name), None)
    if record is None or record["input_sha256"] != hashlib.sha256(path.read_bytes()).hexdigest():
        return None
    raw = (folder / record["result"]).read_bytes()
    if hashlib.sha256(raw).hexdigest() != record["result_sha256"]:
        return None
    saved = json.loads(gzip.decompress(raw))
    if saved["metadata"]["implementation_sha256"] != implementation_hash():
        return None
    if saved["metadata"].get("price_mode", "raw") != price_mode:
        return None
    cases = saved["cases"]
    matrix = pd.DataFrame(saved["scores"])
    events = pd.DataFrame([event for case in cases for event in case["events"]])
    return AnalysisResult(data, matrix, [s for case in cases for s in case["states"]],
                          events, pd.DataFrame(), saved["measurement"], cases, saved["metadata"])


def main():
    reset_derived_session(st.session_state, PACKAGE_SOURCE_REVISION)
    st.set_page_config(page_title="Consolidation Detector", page_icon="▤", layout="wide")
    st.html(PAGE_STYLE)
    st.title("Consolidation Detector")
    st.caption("Учебный проект: последовательное обнаружение консолидаций по OHLC-свечам")
    st.markdown("Исходная модель: [tg12/cdf](https://github.com/tg12/cdf), MIT. "
                "Здесь используется её закреплённая реализация и фиксированные правила причинного подтверждения.")
    st.markdown("**График** — демонстрация метода. **О проекте** — задача, расчёты и результаты.")
    chart_tab, help_tab = st.tabs(
        [":material/candlestick_chart: График", ":material/school: О проекте"], key="page_sections")
    with help_tab:
        st.markdown("Описание учебного проекта: постановка задачи, данные, подробная методика, результаты и ограничения.")
        guide = ROOT / "docs" / "guide.html"
        if guide.exists():
            raw = guide.read_text(encoding="utf-8")
            st.download_button("Скачать описание проекта HTML", raw, "consolidation-project.html", "text/html")
            # srcdoc otherwise resolves fragment links against the app URL.
            # Only the embedded copy needs this base; the download stays standalone.
            embedded = raw.replace("<head>", '<head><base href="about:srcdoc" target="_self">', 1)
            st.iframe(embedded, height=1100, alt="Описание учебного проекта: методы и результаты")
        else:
            st.markdown((ROOT / "README.md").read_text())
    with chart_tab:
        source_columns = st.columns([1.3, 2, 1])
        mode = source_columns[0].radio("Данные", ["Готовый пример", "Свой CSV"], horizontal=True)
        data = None
        selected = None
        bar_size = None
        price_mode = "raw"
        if mode == "Готовый пример":
            names = sorted(path.name for path in (ROOT / "examples").glob("*.csv"))
            name = source_columns[1].selectbox("Инструмент · 15 минут", names)
            selected = ROOT / "examples" / name
            bar_size = "15min"
            raw = selected.read_bytes()
            data = load_csv(io.BytesIO(raw))
            manifest = json.loads((ROOT / "examples" / "manifest.json").read_text())
            record = next(item for item in manifest["files"] if item["file"] == name)
            price_mode = record.get("price_mode", "raw")
            if price_mode == "continuous":
                st.caption("600 реальных свечей ESU5 → ESZ5. После перехода цены приведены к прежней шкале; "
                           "прошлые свечи не переписываются. Дата перехода фиксирована для примера.")
            else:
                st.caption("600 исходных свечей на инструмент. Акции — регулярная сессия, фьючерсы — один контракт без склейки.")
        else:
            st.caption("CSV: time, available_at, open, high, low, close. Время с часовым поясом, цены положительные. "
                       "Необязательные symbol, segment, valid. Для склеенного фьючерса нужен contract с реальными кодами контрактов. "
                       "Для акции или отдельного ряда contract можно не указывать. Один инструмент за расчёт.")
            st.caption("Небольшие примеры формата: 20 свечей акции и 10 + 10 свечей фьючерса по сторонам перехода. Интервал 15 минут.")
            samples = st.columns(2)
            sample_directory = ROOT / "examples" / "upload"
            samples[0].download_button("Акция · пример CSV",
                (sample_directory / "AAPL_15min_sample.csv").read_bytes(),
                "AAPL_15min_sample.csv", "text/csv")
            samples[1].download_button("Склеенный фьючерс · пример CSV",
                (sample_directory / "ES_continuous_15min_sample.csv").read_bytes(),
                "ES_continuous_15min_sample.csv", "text/csv")
            st.caption("Для AAPL выберите «Отдельные контракты / акция», для ES — «Склеенный фьючерс · сохранять историю». "
                       "В ES уже согласованы цены, а contract отмечает переход ESU5 → ESZ5. "
                       "В обоих файлах есть available_at — поле интервала можно оставить пустым.")
            st.caption("В этих коротких файлах весь период ещё относится к прогреву. "
                       "Для сигналов нужны как минимум 40–50 предыдущих свечей; длинные файлы доступны в «Готовый пример».")
            upload = st.file_uploader(f"До {MAX_ROWS} строк и 2 МБ", type=["csv"])
            interval = st.text_input("Интервал, если нет available_at", placeholder="Например: 15min")
            bar_size = interval.strip() or None
            st.caption("Если available_at уже есть, интервал можно указать для паспорта выгрузки. "
                       "По паузам между свечами частота не угадывается.")
            price_mode = st.selectbox("Тип ценового ряда", ["raw", "continuous"],
                format_func=lambda mode: {"raw": "Отдельные контракты / акция",
                                         "continuous": "Склеенный фьючерс · сохранять историю"}[mode])
            st.caption("Файл обрабатывается в памяти текущего сеанса и не записывается в репозиторий. "
                       "Расчёт может занять несколько минут; прогрев входит в лимит строк.")
            if upload is not None:
                raw = upload.getvalue()
                if len(raw) > MAX_BYTES:
                    st.error("Файл больше 2 МБ.")
                    return
                try:
                    data = load_csv(io.BytesIO(raw), interval=interval.strip() or None)
                except (ValueError, TypeError, pd.errors.ParserError):
                    st.error("Не удалось прочитать CSV. Проверьте колонки, временные зоны и интервал.")
                    return
        if data is None:
            return
        if len(data) > MAX_ROWS:
            st.error(f"В файле {len(data)} строк. Для страницы подготовьте не больше {MAX_ROWS}; локальный Python API не имеет этого ограничения.")
            return
        if price_mode == "continuous":
            st.caption("Склеенный ряд: история признаков сохраняется через переходы. При смене реального контракта "
                       "якорь и фаза завершаются, а подтверждение начинается заново. Цены должны быть заранее приведены к единой шкале.")
        identity = hashlib.sha256(raw + str(data.get("available_at")).encode() + price_mode.encode()).hexdigest()
        if st.session_state.get("input_identity") != identity:
            st.session_state.input_identity = identity
            st.session_state.pop("result", None)
            if selected is not None:
                result = bundled_result(selected, data, price_mode)
                if result is not None:
                    st.session_state.result = result
        source_columns[2].caption("Расчёт")
        run = source_columns[2].button("Рассчитать заново" if "result" in st.session_state else "Рассчитать консолидации", type="primary")
        if run:
            lock = calculation_lock()
            if not lock.acquire(blocking=False):
                st.info("Сейчас выполняется другой расчёт. Повторите чуть позже.")
            else:
                meter = st.progress(0., text="Подготавливаем закрытые свечи…")
                try:
                    st.session_state.result = analyze(data, price_mode=price_mode, progress=lambda n, total:
                        meter.progress(n / total if total else 1., text=f"Исходный CDF: {n}/{total}"))
                    st.session_state.calculation_serial = st.session_state.get("calculation_serial", 0) + 1
                except (ValueError, TypeError) as exc:
                    st.error(str(exc))
                finally:
                    lock.release()
                    meter.empty()
        if "result" in st.session_state:
            st.session_state.result.metadata.update(
                source_revision=PACKAGE_SOURCE_REVISION,
                source={"name": selected.name if selected is not None else upload.name,
                        "bar_size": bar_size,
                        "source_fingerprint": {"sha256": hashlib.sha256(raw).hexdigest()}},
            )
            draw_result(st.session_state.result)
        st.caption("Фиксированный порог 0,45 — исследовательское правило, не статистически оптимальный порог и не вероятность. "
                   "Объём и сторона сделок не используются. Пропуски в исходных данных могут влиять на результат.")


if __name__ == "__main__":
    main()
