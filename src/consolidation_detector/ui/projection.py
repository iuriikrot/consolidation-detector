"""Product-only indexed version of the frozen causal display validator.

Publication clocks are indexed once. Future payloads are excluded before any
price, state or episode metadata reaches a chart. The causal validator retains
the consolidation detector’s state and phase-clock contract.
"""
from .validation import _utc, closed_bars
from .validation import STATES, _integer, _known_time, _band


def indexed_visible_states(states, bars, as_of):
    """Return causal state snapshots without arbitrary or later metadata.

    Immutable candidate/first-confirmation facts are validated rather than
    inferred from the final episode. A future snapshot is skipped before its
    state, anchor, labels, diagnostics or references are read.
    """
    cutoff = _utc(as_of)
    closed = {bar["index"]: bar for bar in closed_bars(bars, cutoff)}
    by_close = {}
    for idx, bar in closed.items():
        by_close.setdefault(bar["available_at"], []).append(idx)
    known, immutable, confirmations = [], {}, {}
    phases, phase_owners = {}, {}
    for raw in states:
        published = _utc(raw["available_at"])
        if published > cutoff:
            continue
        index = _integer(raw["idx"], "idx")
        if index not in closed or _utc(closed[index]["available_at"]) != published:
            raise ValueError("Состояние ссылается на ещё не закрытую свечу.")
        if known and index <= known[-1]["idx"]:
            raise ValueError("Состояния должны строго следовать по закрытым свечам.")
        state = raw["state"]
        if state not in STATES or not isinstance(raw["anchor_alive"], bool):
            raise ValueError("Неизвестное состояние наблюдения.")
        identifier = raw["episode_id"]
        if identifier is not None and (not isinstance(identifier, str) or not identifier.strip()):
            raise ValueError("Некорректный ID якоря.")
        alive = state in ("forming", "consolidating", "directional_inside", "uncertain")
        if alive is not raw["anchor_alive"] or (state == "inactive") is not (identifier is None):
            raise ValueError("Состояние не соответствует факту наблюдения якоря.")
        item = {"idx": index, "available_at": published.isoformat(), "state": state,
                "episode_id": identifier, "anchor_alive": alive}
        if identifier is not None:
            candidate_at = _known_time(raw["candidate_known_at"], published, "candidate_known_at")
            candidate_indices = by_close.get(candidate_at, [])
            if len(candidate_indices) != 1:
                raise ValueError("Нет закрытой свечи публикации CDF-кандидата.")
            start = _integer(raw["seed_start_idx"], "seed_start_idx")
            end = _integer(raw["seed_end_idx"], "seed_end_idx")
            length = _integer(raw["anchor_lookback"], "anchor_lookback", 2)
            if not (start in closed and end in closed and start <= end < candidate_indices[0]
                    and end - start + 1 == length):
                raise ValueError("Историческое окно якоря использует недоступные свечи.")
            low, high = _band(raw["anchor_low"], raw["anchor_high"], "якоря")
            candidate = candidate_at, start, end, length, low, high
            if identifier in immutable and immutable[identifier] != candidate:
                raise ValueError("Исходный якорь или время CDF-кандидата были переписаны.")
            immutable[identifier] = candidate
            first_at = _known_time(raw.get("first_confirmation_at"), published, "first_confirmation_at")
            if first_at is not None and _utc(first_at) < _utc(candidate_at):
                raise ValueError("Подтверждение предшествует CDF-кандидату.")
            if identifier in confirmations and confirmations[identifier] != first_at:
                raise ValueError("Первое подтверждение было переписано.")
            if first_at is not None and identifier not in confirmations:
                if state != "consolidating" or first_at != published.isoformat():
                    raise ValueError("Первое подтверждение должно появиться на фактическом подтверждённом закрытии.")
                confirmations[identifier] = first_at
            if state == "consolidating" and first_at is None:
                raise ValueError("У подтверждённого состояния отсутствует время подтверждения.")
            phase_at = _known_time(raw.get("phase_known_at"), published, "phase_known_at")
            phase = raw.get("phase_id")
            if phase is not None and (isinstance(phase, bool) or not isinstance(phase, (str, int))):
                raise ValueError("Некорректный ID текущей фазы.")
            if state == "consolidating":
                if phase is None or phase_at is None or _utc(phase_at) < _utc(first_at):
                    raise ValueError("Нет известного времени текущей фазы.")
                key = identifier, phase
                if phase in phase_owners and phase_owners[phase] != identifier:
                    raise ValueError("ID текущей фазы уже принадлежит другому якорю.")
                if key in phases and phases[key] != phase_at:
                    raise ValueError("Время известности текущей фазы было переписано.")
                previous = known[-1] if known else None
                continuing = (previous is not None and previous["state"] == "consolidating"
                              and previous["episode_id"] == identifier
                              and previous["idx"] + 1 == index)
                if continuing:
                    if previous["phase_id"] != phase or previous["phase_known_at"] != phase_at:
                        raise ValueError("Продолжающаяся фаза должна сохранять ID и время известности.")
                else:
                    if key in phases:
                        raise ValueError("ID завершённой фазы нельзя повторно использовать после перерыва.")
                    if phase_at != published.isoformat():
                        raise ValueError("Новая фаза должна быть известна с фактического закрытия её начала.")
                phases[key] = phase_at
                phase_owners[phase] = identifier
            elif phase is not None or phase_at is not None:
                raise ValueError("Текущая фаза указана вне подтверждённых колебаний.")
            item.update(candidate_known_at=candidate_at, first_confirmation_at=first_at,
                        seed_start_idx=start, seed_end_idx=end, anchor_low=low,
                        anchor_high=high, anchor_lookback=length,
                        phase_id=phase, phase_known_at=phase_at)
        else:
            item.update(candidate_known_at=None, first_confirmation_at=None,
                        phase_id=None, phase_known_at=None)
        current_length = raw.get("current_lookback")
        if current_length is not None:
            current_length = _integer(current_length, "current_lookback", 2)
            if current_length > index + 1:
                raise ValueError("Текущее окно длиннее доступной истории.")
            low, high = _band(raw["current_low"], raw["current_high"], "текущего окна")
            item.update(current_low=low, current_high=high)
        item["current_lookback"] = current_length
        direction = raw.get("local_direction")
        if direction not in (None, "up", "down"):
            raise ValueError("Неизвестное наблюдаемое направление.")
        item["local_direction"] = direction
        for key in ("broad_range_supported", "scale_conflict", "wick_excursion"):
            value = raw.get(key, False)
            if not isinstance(value, bool):
                raise ValueError(f"Некорректный признак {key}.")
            item[key] = value
        for key in ("raw_supported_lookbacks", "repeated_lookbacks", "directional_lookbacks"):
            values = raw.get(key, [])
            if not isinstance(values, list):
                raise ValueError(f"Некорректные масштабы {key}.")
            item[key] = [_integer(value, key, 2) for value in values]
        known.append(item)
    if [item["idx"] for item in known] != list(closed):
        raise ValueError("Нет сохранённого состояния для каждой уже закрытой свечи.")
    return known
