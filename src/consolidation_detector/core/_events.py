"""Raw candidate event schema."""
from __future__ import annotations

import pandas as pd
from .input import EPISODE_COLUMNS, _empty


CURRENT_WATCH_COLUMNS = (
    *EPISODE_COLUMNS, "score_input_end_idx", "observed_idx", "wick_excursion",
)


def _empty_events():
    frame = _empty(CURRENT_WATCH_COLUMNS)
    for column in ("score_input_end_idx", "observed_idx"):
        frame[column] = pd.Series(dtype="int64")
    frame["wick_excursion"] = pd.Series(dtype="bool")
    return frame

