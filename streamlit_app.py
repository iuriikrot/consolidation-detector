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

from consolidation_detector import AnalysisResult, __version__, analyze, load_csv
from consolidation_detector.api import _matrix_values, implementation_hash, json_safe
from consolidation_detector.ui import (
    build_candidates, build_traffic, compose_view,
    observation_summary, render_traffic_timeline,
)
from consolidation_detector.ui.blocks import build_blocks
from consolidation_detector.ui.block_chart import interactive_block_chart, render_block_chart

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
    settings = st.columns([2, 1])
    history = settings[0].select_slider("Свечей на графике", options=[80, 150, 300, 600, "Все"], value=300)
    calendar_axis = settings[1].checkbox("Календарная ось", value=False)
    with st.expander("Цвета и диагностика"):
        cols = st.columns(2)
        yellow = int(cols[0].number_input("Жёлтый с подтверждения №", 2, 49, 3))
        green = int(cols[1].number_input("Зелёный с подтверждения №", 3, 50, 5))
        show_candidate_levels = st.checkbox("Исторические уровни исходных кандидатов", False)
        show_anchors = st.checkbox("Диагностика исходных CDF-якорей", False)
        st.caption("Возраст — число подтверждений подряд. Изменение цветов не меняет расчёт детектора.")
    if green <= yellow:
        st.info("Зелёная стадия должна начинаться позже жёлтой.")
        return
    view = compose_view(chosen, as_of, history_limit=None if history == "Все" else history,
                        contract=shown_contract)
    traffic = build_traffic(chosen, as_of, view, yellow_from=yellow, green_from=green)
    block_view = build_blocks(chosen, as_of, view)
    candidate_view = build_candidates(chosen, as_of, view) if show_candidate_levels else None
    observation = observation_summary(view, traffic)
    current = view["current"]
    if view["coverage"][-1] == "warmup":
        st.info("Прогрев: для первых исходных оценок нужны 40 предыдущих свечей.")
    elif block_view["boxes"]:
        latest = block_view["boxes"][-1]
        st.subheader({"active": "Полный блок наблюдается", "accepted": "Последний блок принят",
                      "rejected": "Последний блок отклонён", "censored": "Наблюдение блока прервано"}[latest["status"]])
        started = pd.Timestamp(latest["start_time"]).strftime("%d.%m.%Y %H:%M")
        detected = pd.Timestamp(latest["detected_at"]).strftime("%d.%m.%Y %H:%M")
        st.caption(f"Последний показанный блок: начало первой свечи {started} UTC · Обнаружен {detected} UTC")
    else:
        st.subheader("Полный блок пока не обнаружен")
    if show_candidate_levels and current.get("candidate_known_at") is not None:
        published = pd.Timestamp(current["candidate_known_at"]).strftime("%d.%m.%Y %H:%M:%S")
        confirmation = current.get("first_confirmation_at")
        confirmed_label = (pd.Timestamp(confirmation).strftime("%d.%m.%Y %H:%M:%S") + " UTC"
                           if confirmation is not None else "пока нет")
        st.caption(f"Кандидат опубликован: {published} UTC · Первое подтверждение: {confirmed_label}")
    cols = st.columns(4)
    cols[0].metric("Подтверждений подряд", observation["phase_age"] or "—")
    cols[1].metric("Текущее окно", current.get("current_lookback") or "—")
    cols[2].metric("Подтверждено на графике", sum(s["state"] == "consolidating" for s in view["states"]))
    cols[3].metric("Полных блоков на графике", len(block_view["boxes"]))
    st.altair_chart(interactive_block_chart(view, traffic, block_view, show_candidates=show_anchors,
                                           candidates=candidate_view,
                                           calendar_axis=calendar_axis), width="stretch")
    st.caption("Одна синяя рамка — один полный блок: от начала подтверждающего окна до последней включённой свечи. "
               "Ромб внутри отмечает закрытие, когда блок впервые обнаружен. "
               "Историческая часть рамки появляется только после обнаружения; до него сигнала нет.")
    st.caption("В 12.1 все свечи блока вместе с тенями помещаются в фиксированном диапазоне. "
               "Первая свеча с high/low за границей завершает блок и в него не включается; "
               "окончание устанавливается на её закрытии.")
    st.caption("Сплошная синяя рамка — завершённый принятый блок; пунктир — окончание ещё не установлено. "
               "Серая рамка — завершённый участок, не прошедший итоговую проверку геометрии. "
               "Цвет свечей показывает текущие подтверждения; их пауза сама по себе не разрезает полный блок.")
    if show_candidate_levels:
        st.caption("Серые горизонтальные пунктирные линии — минимум и максимум исторического окна до сигнала. "
                   "Они появляются с публикации кандидата; квадрат отмечает это закрытие. "
                   "Последующие свечи могут занимать лишь часть исходного диапазона. "
                   "В подсказке указаны размер и даты исходного окна. Показаны также кандидаты без подтверждения.")
    st.caption("Красный → жёлтый → зелёный показывают число подтверждений подряд. "
               "Ранние цвета сохраняются и не обозначают вероятности или полноту обучающего блока.")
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
    # Full known prefix is exported, independent of display cropping and age colours.
    exported = result.export_blocks(as_of=as_of)
    exported["blocks"] = [block for block in exported["blocks"]
                          if shown_contract is None or block["contract"] == shown_contract]
    exported["rejections"] = [item for item in exported["rejections"]
                              if shown_contract is None or item["contract"] == shown_contract]
    training = [block for block in exported["blocks"] if block["status"] == "accepted"
                and block["completed"] and not block["censored"] and block["end_known_at"] is not None]
    exported["training_eligible_count"] = len(training)
    exported["selected_contract"] = shown_contract
    fields = ["block_id", "case_id", "contract", "start_idx", "end_idx", "detected_idx",
              "start_time", "start_available_at", "end_time", "end_available_at",
              "detected_at", "end_known_at", "low", "high", "status", "completed", "censored",
              "observed_bars", "formation_bars", "confirmed_closes", "bridge_closes",
              "training_eligible", "end_reason", "censor_reason"]
    block_table = pd.DataFrame(exported["blocks"], columns=fields)
    training_table = pd.DataFrame(training, columns=fields)
    block_table["price_mode"] = result.metadata.get("price_mode", "raw")
    training_table["price_mode"] = result.metadata.get("price_mode", "raw")
    st.subheader("Полные блоки · известные к выбранному моменту")
    if exported["blocks"]:
        st.dataframe(block_table.drop(columns=["case_id", "block_id"]), hide_index=True, width="stretch")
    else:
        st.info("Полных блоков к этому закрытию ещё не обнаружено.")
    st.caption(f"Готовых блоков для обучения: {len(training)}. "
               "Открытые, прерванные и отклонённые участки в положительную разметку не включаются. "
               "Отсутствие принятого блока само по себе не является отрицательной меткой.")
    cols = st.columns(4)
    cols[0].download_button("Все блоки CSV", "\ufeff" + block_table.to_csv(index=False),
                           "consolidation-12.1-blocks.csv", "text/csv")
    cols[1].download_button("Для обучения CSV", "\ufeff" + training_table.to_csv(index=False),
                           "consolidation-12.1-training.csv", "text/csv")
    cols[2].download_button("Блоки JSON", json.dumps(exported, ensure_ascii=False, indent=2),
                           "consolidation-12.1-blocks.json", "application/json")
    cols[3].download_button("График SVG", render_block_chart(view, traffic, block_view,
                            show_candidates=show_anchors, candidates=candidate_view),
                            "consolidation-12.1.svg", "image/svg+xml")
    with st.expander("Подробности блоков · границы и решения"):
        st.json(json_safe(exported))
    with st.expander("Диагностика v12 · отдельные подтверждённые фазы"):
        phase_export = result.export_phases(as_of)
        st.caption("Это исходные подтверждения v12, используемые при обнаружении полного блока 12.1. "
                   "Они не являются конечной разметкой полных блоков.")
        if phase_export["phases"]:
            st.dataframe(pd.DataFrame(phase_export["phases"]), hide_index=True, width="stretch")
        else:
            st.info("Подтверждённых фаз пока нет.")
    known = compose_view(chosen, as_of, history_limit=None, contract=shown_contract)
    with st.expander("Исходные кандидаты · все известные к выбранному моменту"):
        candidate_export = build_candidates(chosen, as_of, known)
        fields = ["contract", "candidate_known_at", "first_confirmation_at", "true_end_available_at",
                  "anchor_lookback", "seed_start_available_at", "seed_end_available_at",
                  "low", "high", "completed", "censored"]
        if candidate_export["boxes"]:
            st.dataframe(pd.DataFrame(candidate_export["boxes"])[fields], hide_index=True, width="stretch")
        else:
            st.info("К этому моменту исходных кандидатов нет.")
        st.caption("low/high — минимум и максимум исторического окна до сигнала; они остаются неизменными. "
                   "Даты исходного окна указаны по закрытиям свечей UTC. Тени последующих свечей могут выходить за уровни; "
                   "выход из якоря проверяется по цене закрытия. Период наблюдения начинается с публикации кандидата. "
                   "Конец доступной истории сам по себе не означает завершение кандидата.")
        candidate_table = pd.DataFrame(candidate_export["boxes"])
        candidate_table["price_mode"] = result.metadata.get("price_mode", "raw")
        st.download_button("Кандидаты CSV", "\ufeff" + candidate_table.to_csv(index=False),
                           "consolidation-candidates.csv", "text/csv")
    with st.expander("Состояния · SVG"):
        st.image(render_traffic_timeline(view, traffic), width="stretch")


def main():
    reset_derived_session(st.session_state, PACKAGE_SOURCE_REVISION)
    display_version = ".".join(__version__.split(".")[:2])
    st.set_page_config(page_title=f"Consolidation Detector · v{display_version}", page_icon="▤", layout="wide")
    st.title(f"Consolidation Detector · v{display_version}")
    st.caption("Полные блоки консолидации, время обнаружения и разметка для обучения")
    st.markdown("Исходная модель: [tg12/cdf](https://github.com/tg12/cdf), MIT. "
                "Здесь используется её закреплённая реализация и фиксированные правила причинного подтверждения.")
    chart_tab, help_tab = st.tabs(["График", "Как это работает"])
    with help_tab:
        st.markdown("Руководство описывает данные, восемь компонентов оценки, прогрев, геометрию и точный момент распознавания.")
        guide = ROOT / "docs" / "guide.html"
        if guide.exists():
            raw = guide.read_text(encoding="utf-8")
            st.download_button("Скачать руководство HTML", raw, "consolidation-12.1-guide.html", "text/html")
            st.iframe(raw, height=1100, alt="Полное руководство по определителю консолидаций")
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
                       "Необязательные symbol, contract, segment, valid. Один инструмент за расчёт.")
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
        run = source_columns[2].button("Рассчитать заново" if "result" in st.session_state else "Рассчитать v12.1", type="primary")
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
