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
from consolidation_detector.api import _matrix_values, implementation_hash, json_safe
from consolidation_detector.ui.consolidations import consolidations_table
from consolidation_detector.ui.traffic import DEFAULT_GREEN_FROM, DEFAULT_YELLOW_FROM
from consolidation_detector.ui import (
    build_candidates, build_traffic, compose_view, interactive_traffic_chart,
    observation_summary, render_traffic_chart, render_traffic_timeline,
)

MAX_ROWS = 1000
MAX_BYTES = 2 * 1024 * 1024
LABELS = {"inactive": "Нет активного кандидата", "forming": "Формируется",
          "consolidating": "Консолидация подтверждается", "directional_inside": "Направленное движение",
          "uncertain": "Текущее состояние неясно", "ended": "Наблюдение завершено"}

PAGE_STYLE = """
<style>
/* Style only named containers; other widgets keep their native layout. */
.st-key-page_sections [role="tablist"] {
    gap: 0.75rem;
    padding: 0.2rem 0.15rem 0.6rem;
}
.st-key-page_sections [role="tab"] {
    flex: 1 1 0;
    min-width: 0;
    min-height: 3.5rem;
    height: auto;
    padding: 0.75rem 1rem;
    border: 2px solid #cbd5e1;
    border-radius: 0.75rem;
    background: #f8fafc;
    color: #334155;
    font-size: 1.125rem;
    font-weight: 700;
}
.st-key-page_sections [role="tab"] p {
    font-size: inherit;
    font-weight: inherit;
}
.st-key-page_sections [role="tab"]:hover {
    background: #e2e8f0;
}
.st-key-page_sections [role="tab"][aria-selected="true"] {
    background: #0f766e;
    border-color: #0f766e;
    color: white;
}
.st-key-page_sections [role="tab"]:focus-visible {
    outline: 3px solid #2563eb;
    outline-offset: 2px;
}
/* Chart tooltips live on body and must not cover the guide after a tab switch. */
body:has(.st-key-page_sections [role="tablist"] [role="tab"][aria-selected="true"]:nth-child(2))
    #vg-tooltip-element {
    display: none !important;
    visibility: hidden !important;
}
@media (max-width: 640px) {
    /* The guide needs a small end margin; Streamlit otherwise reserves 10rem. */
    body:has(.st-key-page_sections [role="tablist"] [role="tab"][aria-selected="true"]:nth-child(2))
        [data-testid="stMainBlockContainer"] {
        padding-bottom: 2rem;
    }
    .st-key-page_sections [role="tablist"] { gap: 0.5rem; }
    .st-key-page_sections [role="tab"] {
        padding: 0.75rem 0.4rem;
        font-size: 1rem;
    }
    .st-key-chart_metrics [data-testid="stHorizontalBlock"] {
        flex-wrap: nowrap;
        gap: 0.5rem;
    }
    .st-key-chart_metrics [data-testid="stColumn"] {
        min-width: 0 !important;
        flex: 1 1 0 !important;
    }
    .st-key-chart_metrics [data-testid="stMetricLabel"] p {
        font-size: 0.8125rem;
        line-height: 1.3;
        white-space: normal;
        overflow-wrap: anywhere;
    }
    .st-key-chart_metrics [data-testid="stMetricValue"] {
        font-size: 1.5rem;
    }
}
@media (max-height: 500px) {
    /* Keep every instrument reachable in a short landscape dropdown. */
    [data-testid="stSelectboxVirtualDropdown"] [role="listbox"] {
        max-height: min(14rem, 40vh);
        max-height: min(14rem, 40dvh);
        overflow-y: auto;
    }
}
</style>
"""

TOOLTIP_STYLE = """
<style>
/* Vega mounts its tooltip on body, outside the chart's Streamlit container. */
@media (max-width: 640px), (pointer: coarse) {
    #vg-tooltip-element {
        position: fixed;
        left: 50% !important;
        right: auto !important;
        top: auto !important;
        bottom: 12px !important;
        transform: translateX(-50%);
        width: min(22rem, calc(100vw - 24px));
        box-sizing: border-box;
        max-height: min(40vh, 17rem);
        overflow: auto;
        pointer-events: auto;
        font-size: 12px;
        line-height: 1.35;
    }
    #vg-tooltip-element table { width: 100%; table-layout: fixed; }
    #vg-tooltip-element td {
        white-space: normal;
        overflow-wrap: anywhere;
        padding: 3px 4px;
    }
}
</style>
"""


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


def explain_close(result, bar):
    case = next(case for case in result.cases if case["id"] == bar["case_id"])
    index = bar["source_index"]
    subset = result.scores.loc[(result.scores.case_id == case["id"]) & (result.scores.decision_idx == index)]
    st.write("Исходный CDF оценивает предыдущие свечи. Текущая свеча входит в проверку геометрии и публикует результат на своём закрытии.")
    if subset.empty:
        st.info("На этой свече ещё нет исходных оценок: идёт прогрев.")
        return
    columns = ["lookback", "original_score", "status"] + [c for c in subset if c.startswith("component_")]
    st.dataframe(subset[columns], hide_index=True, width="stretch")
    st.caption("Оценки длин 8 / 12 / 20 / 32 / 50 сравниваются с фиксированным порогом > 0,45. Это не вероятность.")
    state = case["states"][index]
    st.json({key: state.get(key) for key in (
        "state", "reason", "candidate_known_at", "first_confirmation_at", "phase_known_at",
        "current_lookback", "witness_start_idx", "witness_predecessor", "local_direction",
        "raw_supported_lookbacks", "repeated_lookbacks", "nested_directional_lookbacks")}, expanded=True)
    if st.button("Показать проверки геометрии всех окон", key=f"geometry-{result.metadata['run_id']}-{case['id']}-{index}"):
        from consolidation_detector.core.policy import derive_product_policy
        frame = pd.DataFrame(case["bars"])
        frame["available_at"] = pd.to_datetime(frame["available_at"], utc=True)
        matrix = result.scores.loc[result.scores.case_id == case["id"]]
        values = _matrix_values(frame, matrix)
        with st.spinner("Проверяем только уже закрытый префикс…"):
            derived = derive_product_policy(frame.iloc[:index+1], values[:index+1],
                                             frame.available_at.iloc[:index+1],
                                             as_of=bar["available_at"], stream_id=case["stream_id"],
                                             preserve_history=result.metadata.get("price_mode", "raw") == "continuous")
        details = derived["evidence"].query("idx == @index")
        fields = ["lookback", "efficiency", "edge_legs", "center_shift", "r_squared",
                  "current_repeated", "prior_band_inside", "nested_direction_veto",
                  "single_eligible", "rolling_compatible", "growing_compatible", "qualified"]
        st.dataframe(details[fields], hide_index=True, width="stretch")


def draw_result(result):
    cases = result.cases
    if not cases:
        st.info("Пригодных закрытых свечей нет.")
        return
    contracts = list(dict.fromkeys(str(bar.get("contract", case["contract"]))
                                  for case in cases for bar in case["bars"]))
    contract = st.selectbox("Контракт / участок", ["Все участки", *contracts]) if len(contracts) > 1 else "Все участки"
    continuous = result.metadata.get("price_mode", "raw") == "continuous"
    chosen = cases if continuous or contract == "Все участки" else [case for case in cases if case["contract"] == contract]
    shown_contract = None if contract == "Все участки" else contract
    dates = sorted({bar["available_at"] for case in chosen for bar in case["bars"]
                    if shown_contract is None or str(bar.get("contract", case["contract"])) == shown_contract}, key=pd.Timestamp)
    scope = (result.metadata["run_id"], contract, st.session_state.get("calculation_serial", 0))
    if st.session_state.get("replay_scope") != scope:
        st.session_state.replay_scope = scope
        st.session_state.replay_generation = st.session_state.get("replay_generation", 0) + 1
    generation = st.session_state.replay_generation
    position = st.slider("Исторический момент · закрытие свечи", 0, len(dates)-1, len(dates)-1,
                         key=f"replay-{generation}") if len(dates) > 1 else 0
    as_of = dates[position]
    st.caption(f"Доступно на {pd.Timestamp(as_of):%d.%m.%Y %H:%M} UTC · свеча {position+1}/{len(dates)}")
    settings = st.columns([2, 2, 1])
    history = settings[0].select_slider("Свечей на графике", options=[80, 150, 300, 600, "Все"], value=300)
    chart_label = settings[1].radio("Вид графика", ["Свечи", "Линия Close"], horizontal=True)
    chart_type = "line" if chart_label == "Линия Close" else "candles"
    calendar_axis = settings[2].checkbox("Календарная ось", value=False)
    with st.expander("Цвета подтверждения"):
        cols = st.columns(2)
        yellow = int(cols[0].number_input("Жёлтый с подтверждения №", 2, 49, DEFAULT_YELLOW_FROM))
        green = int(cols[1].number_input("Зелёный с подтверждения №", 3, 50, DEFAULT_GREEN_FROM))
        st.caption("Возраст — число подтверждений подряд. Изменение цветов не меняет расчёт детектора.")
    if green <= yellow:
        st.info("Зелёная стадия должна начинаться позже жёлтой.")
        return
    view = compose_view(chosen, as_of, history_limit=None if history == "Все" else history,
                        contract=shown_contract)
    traffic = build_traffic(chosen, as_of, view, yellow_from=yellow, green_from=green)
    observation = observation_summary(view, traffic)
    current = view["current"]
    if view["coverage"][-1] == "warmup":
        st.info("Прогрев: для первых исходных оценок нужны 40 предыдущих свечей.")
    else:
        st.subheader(LABELS[current["state"]])
    if current.get("candidate_known_at") is not None:
        published = pd.Timestamp(current["candidate_known_at"]).strftime("%d.%m.%Y %H:%M:%S")
        confirmation = current.get("first_confirmation_at")
        confirmed_label = (pd.Timestamp(confirmation).strftime("%d.%m.%Y %H:%M:%S") + " UTC"
                           if confirmation is not None else "пока нет")
        st.caption(f"Кандидат опубликован: {published} UTC · Первое подтверждение: {confirmed_label}")
    with st.container(key="chart_metrics"):
        cols = st.columns(3)
        cols[0].metric("Подтверждений подряд", observation["phase_age"] or "—")
        cols[1].metric("Текущее окно", current.get("current_lookback") or "—")
        cols[2].metric("Подтверждено на графике", sum(s["state"] == "consolidating" for s in view["states"]))
    show_tooltips = st.toggle("Подсказки", value=True, key="chart_tooltips",
        help="Выключите, чтобы убрать всплывающую подсказку, в том числе после касания на телефоне.")
    # Keep both the Vega spec and element positions stable across visibility changes.
    st.html(TOOLTIP_STYLE + ("" if show_tooltips else
        '<style>#vg-tooltip-element { display: none !important; visibility: hidden !important; }</style>'))
    st.caption("Подсказку можно убрать переключателем «Подсказки». Полные сведения — в таблице консолидаций ниже.")
    st.altair_chart(interactive_traffic_chart(view, traffic, calendar_axis=calendar_axis,
                                             chart_type=chart_type), width="stretch")
    st.caption("Красный → жёлтый → зелёный показывают длительность подтверждения. Ранние цвета сохраняются. "
               "Зелёная рамка показывает диапазон закрытий подтверждённой фазы и впервые доступна на закрытии с ромбом; "
               "её пунктир означает, что окончание ещё неизвестно.")
    st.caption("Границы рамки — минимальный и максимальный Close входящих в неё свечей. "
               "В свечном режиме тела и тени могут выходить за рамку. "
               "Переключение вида графика сохраняет расчёты и времена сигналов.")
    st.caption("Колесо — масштаб, перетаскивание — сдвиг, двойной щелчок — сброс. "
               + ("Ось сохраняет реальное течение времени." if calendar_axis else
                  "Периоды без свечей сжаты; в подсказках указано настоящее время UTC."))
    if continuous:
        st.caption("Вертикальный пунктир и подпись с обозначениями контрактов отмечают переход в непрерывном ряду. "
                   "Подсказка показывает начало первой новой свечи и время её закрытия; история расчёта продолжается через эту границу.")
    if result.measurement["excluded_rows"]:
        st.info(f"Исключено строк по valid=false: {result.measurement['excluded_rows']}. История после барьера начинается заново.")
    with st.expander("Текущее наблюдение · времена и границы"):
        st.json(json_safe(observation))
    with st.expander("Разобрать последнюю показанную свечу"):
        explain_close(result, view["bars"][-1])
    # Full known prefix is exported, independent of display history length.
    known = compose_view(chosen, as_of, history_limit=None, contract=shown_contract)
    phase_table = consolidations_table(chosen, as_of,
        price_mode=result.metadata.get("price_mode", "raw"), yellow_from=yellow, green_from=green)
    if shown_contract is not None:
        phase_table = phase_table.loc[phase_table.contract == shown_contract].reset_index(drop=True)
    st.subheader("Консолидации, известные к этому моменту")
    if not phase_table.empty:
        fields = ["contract", "start_available_at", "end_available_at", "detected_at", "frame_known_at",
                  "ended_known_at", "close_low", "close_high", "confirmed_closes", "completed"]
        st.dataframe(phase_table[fields], hide_index=True, width="stretch")
    else:
        st.info("К этому моменту ни одна фаза ещё не достигла стадии появления рамки.")
    st.caption("Скачивание включает все рамки для выбранного контракта до выбранного исторического момента, "
               "независимо от масштаба графика. detected_at — первое подтверждение фазы; frame_known_at — появление рамки. "
               "end_available_at — последнее включённое закрытие; ended_known_at — когда стало известно окончание. "
               "Незавершённые и прерванные наблюдения отмечены отдельно.")
    exported = json_safe({"kind": "observed-v12-consolidations", "version": "12.0.0", "as_of": as_of,
                          "price_mode": result.metadata.get("price_mode", "raw"), "price_basis": "close",
                          "yellow_from": yellow, "green_from": green,
                          "consolidations": phase_table.to_dict("records")})
    cols = st.columns(3)
    cols[0].download_button("Скачать консолидации", "\ufeff" + phase_table.to_csv(index=False),
                            "consolidations.csv", "text/csv")
    cols[1].download_button("Консолидации JSON", json.dumps(exported, ensure_ascii=False, indent=2),
                            "consolidations.json", "application/json")
    cols[2].download_button("График SVG", render_traffic_chart(view, traffic, chart_type=chart_type),
                            "consolidation-v12.svg", "image/svg+xml")
    with st.expander("Исходные кандидаты · все известные к выбранному моменту"):
        candidate_export = build_candidates(chosen, as_of, known)
        fields = ["contract", "candidate_known_at", "first_confirmation_at", "true_end_available_at",
                  "anchor_lookback", "seed_start_available_at", "seed_end_available_at",
                  "low", "high", "confirmed"]
        if candidate_export["boxes"]:
            candidate_display = pd.DataFrame(candidate_export["boxes"])[fields].copy()
            candidate_display["observation_status"] = [
                "Завершено" if box["completed"] else
                "Окончание пока неизвестно" if box["censor_reason"] == "active_right_edge" else
                "Прервано"
                for box in candidate_export["boxes"]
            ]
            st.dataframe(candidate_display, hide_index=True, width="stretch",
                         column_config={
                             "confirmed": st.column_config.CheckboxColumn("Подтверждался"),
                             "observation_status": st.column_config.TextColumn("Статус наблюдения"),
                             "first_confirmation_at": st.column_config.TextColumn("Первое подтверждение · UTC"),
                         })
        else:
            st.info("К этому моменту исходных кандидатов нет.")
        st.caption("low/high — минимум и максимум исторического окна до сигнала; они остаются неизменными. "
                   "Даты исходного окна указаны по закрытиям свечей UTC. Тени последующих свечей могут выходить за уровни; "
                   "выход из якоря проверяется по цене закрытия. Период наблюдения начинается с публикации кандидата. "
                   "Конец доступной истории сам по себе не означает завершение кандидата.")
        st.caption("«Завершено» — окончание кандидата наблюдалось; «Окончание пока неизвестно» — достигнут конец доступной истории; "
                   "«Прервано» — сменился контракт или возник разрыв наблюдения. "
                   "Статус независим от «Подтверждался»: завершённый кандидат мог не получить подтверждения. "
                   "В CSV сохранены технические флаги completed/censored и причина ограничения наблюдения.")
        candidate_table = pd.DataFrame(candidate_export["boxes"])
        candidate_table["price_mode"] = result.metadata.get("price_mode", "raw")
        st.download_button("Кандидаты CSV", "\ufeff" + candidate_table.to_csv(index=False),
                           "consolidation-candidates.csv", "text/csv")
    with st.expander("Состояния · SVG"):
        st.image(render_traffic_timeline(view, traffic), width="stretch")


def main():
    reset_derived_session(st.session_state, PACKAGE_SOURCE_REVISION)
    st.set_page_config(page_title="Consolidation Detector", page_icon="▤", layout="wide")
    st.html(PAGE_STYLE)
    st.title("Consolidation Detector")
    st.caption("Исследовательский определитель консолидаций по закрытым OHLC-свечам")
    st.markdown("Исходная модель: [tg12/cdf](https://github.com/tg12/cdf), MIT. "
                "Здесь используется её закреплённая реализация и фиксированные правила причинного подтверждения.")
    st.markdown("**График** — данные и сигналы. **Руководство** — объяснения, схемы и примеры.")
    chart_tab, help_tab = st.tabs(
        [":material/candlestick_chart: График", ":material/menu_book: Руководство"], key="page_sections")
    with help_tab:
        st.markdown("Руководство описывает данные, восемь компонентов оценки, прогрев, геометрию и точный момент распознавания.")
        guide = ROOT / "docs" / "guide.html"
        if guide.exists():
            raw = guide.read_text(encoding="utf-8")
            st.download_button("Скачать руководство HTML", raw, "consolidation-v12-guide.html", "text/html")
            # srcdoc otherwise resolves fragment links against the app URL.
            # Only the embedded copy needs this base; the download stays standalone.
            embedded = raw.replace("<head>", '<head><base href="about:srcdoc" target="_self">', 1)
            st.iframe(embedded, height=1100, alt="Полное руководство по определителю консолидаций")
        else:
            st.markdown((ROOT / "README.md").read_text())
    with chart_tab:
        source_columns = st.columns([1.3, 2, 1])
        mode = source_columns[0].radio("Данные", ["Готовый пример", "Свой CSV"], horizontal=True)
        data = None
        selected = None
        price_mode = "raw"
        if mode == "Готовый пример":
            names = sorted(path.name for path in (ROOT / "examples").glob("*.csv"))
            name = source_columns[1].selectbox("Инструмент · 15 минут", names)
            selected = ROOT / "examples" / name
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
        run = source_columns[2].button("Рассчитать заново" if "result" in st.session_state else "Рассчитать v12", type="primary")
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
            draw_result(st.session_state.result)
        st.caption("Фиксированный порог 0,45 — исследовательское правило, не статистически оптимальный порог и не вероятность. "
                   "Объём и сторона сделок не используются. Пропуски в исходных данных могут влиять на результат.")


if __name__ == "__main__":
    main()
