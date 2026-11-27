"""Trading coordinates compress pauses without changing causal market facts."""

from tests.test_ui_fixtures import trading_case as case
from copy import deepcopy
from datetime import datetime, timedelta, timezone
import json
import unittest

from consolidation_detector.ui.chart import compose_view, interactive_chart
from consolidation_detector.ui.trading_chart import interactive_trading_chart




def x_encodings(node):
    if isinstance(node, dict):
        if "encoding" in node and "x" in node["encoding"]:
            yield node["encoding"]["x"]
        for value in node.values():
            yield from x_encodings(value)
    elif isinstance(node, list):
        for value in node:
            yield from x_encodings(value)


class TradingChartTests(unittest.TestCase):
    def test_weekend_and_daily_pauses_have_unit_display_steps_and_actual_utc(self):
        sample = case()
        view = compose_view([sample], sample["bars"][-1]["available_at"], history_limit=None)
        untouched = deepcopy(view)
        calendar = interactive_chart(view).to_dict()
        spec = interactive_trading_chart(view).to_dict()
        rows = spec["data"]["values"]
        self.assertEqual([row["bar_position"] for row in rows], list(range(50)))
        self.assertGreater(datetime.fromisoformat(rows[41]["available_at"])
                           - datetime.fromisoformat(rows[40]["available_at"]), timedelta(days=2))
        self.assertEqual(datetime.fromisoformat(rows[44]["available_at"])
                         - datetime.fromisoformat(rows[43]["available_at"]), timedelta(hours=2))
        self.assertEqual([{key: value for key, value in row.items() if key != "bar_position"}
                          for row in rows], calendar["data"]["values"])
        self.assertEqual(view, untouched)
        self.assertEqual(interactive_chart(view).to_dict(), calendar)
        for x in x_encodings(spec):
            self.assertEqual((x["field"], x["type"]), ("bar_position", "quantitative"))
            self.assertEqual(x["scale"]["domain"], [-.5, 49.5])
            self.assertFalse(x["scale"]["zero"])
            self.assertIn("08.01.2024 00:00", x["axis"]["labelExpr"])
            self.assertEqual(x["axis"]["tickMinStep"], 1)
        self.assertEqual(spec["params"][0]["bind"], "scales")
        self.assertEqual(spec["params"][0]["select"]["encodings"], ["x"])
        self.assertEqual(spec["resolve"]["scale"]["x"], "shared")

    def test_green_candidate_and_contract_boundary_use_same_dense_coordinates(self):
        first = case()
        second = case(contract="ESM4", start=datetime(2024, 2, 1, tzinfo=timezone.utc))
        view = compose_view([first, second], second["bars"][-1]["available_at"],
                            visible_start=first["bars"][40]["available_at"], history_limit=None)
        spec = interactive_trading_chart(view, show_candidates=True).to_dict()
        by_clock = {row["available_at"]: row["bar_position"] for row in spec["data"]["values"]}
        self.assertEqual(list(by_clock.values()), list(range(60)))
        self.assertEqual(view["bars"][0]["source_index"], 40)
        layers = spec["vconcat"][0]["layer"]
        green = layers[0]["data"]["values"]
        self.assertEqual(len(green), 16)
        self.assertEqual(green[0]["phase_known_at"], first["bars"][42]["available_at"])
        for layer in (layers[0], layers[1], layers[-1]):
            for row in layer["data"]["values"]:
                self.assertEqual(row["bar_position"], by_clock[row["available_at"]])
        self.assertEqual(layers[-1]["data"]["values"][0]["bar_position"], 10)
        tooltip = layers[2]["encoding"]["tooltip"]
        self.assertEqual(next(item["format"] for item in tooltip if item["field"] == "close"), ".8f")
        self.assertEqual(spec["data"]["values"][0]["close"], .00009127)

    def test_exact_known_close_and_poisoned_future_do_not_reach_coordinates_or_labels(self):
        sample = case()
        cutoff = sample["bars"][42]["available_at"]
        expected = interactive_trading_chart(compose_view([sample], cutoff, history_limit=None)).to_dict()
        changed = deepcopy(sample)
        for bar in changed["bars"][43:]:
            bar.update(open="FUTURE_POISON", high="FUTURE_POISON", low="FUTURE_POISON", close="FUTURE_POISON")
        for state in changed["states"][43:]:
            state.update(state="FUTURE_POISON", phase_id={"future": True})
        actual = interactive_trading_chart(compose_view([changed], cutoff, history_limit=None)).to_dict()
        self.assertEqual(actual, expected)
        self.assertEqual(len(actual["data"]["values"]), 43)
        green = actual["vconcat"][0]["layer"][0]["data"]["values"]
        self.assertEqual([(row["bar_position"], row["phase_known_at"]) for row in green], [(42, cutoff)])
        self.assertNotIn("PRIVATE", json.dumps(actual))
        before = interactive_trading_chart(compose_view([sample], sample["bars"][41]["available_at"])).to_dict()
        self.assertEqual(before["vconcat"][0]["layer"][0]["data"]["values"], [])

    def test_inline_rows_above_five_thousand_keep_display_and_source_clocks(self):
        sample = case(count=5001)
        view = compose_view([sample], sample["bars"][-1]["available_at"], history_limit=None)
        spec = interactive_trading_chart(view).to_dict()
        self.assertEqual(len(spec["data"]["values"]), 5001)
        self.assertEqual(spec["data"]["values"][-1]["bar_position"], 5000)
        self.assertEqual(spec["data"]["values"][-1]["available_at"], sample["bars"][-1]["available_at"])


if __name__ == "__main__":
    unittest.main()
