"""Regression checks for opening pairing and E5 win-rate aggregation."""

from collections import Counter
from runpy import run_path

import pandas as pd
import pytest

from c4 import config

script = run_path(str(config.ROOT_DIR / "experiments" / "exp5_tournament.py"))
make_schedule = script["make_schedule"]
summarize = script["summarize"]
AGENTS = script["AGENTS"]


def test_complete_schedule_uses_each_opening_once_in_each_player_order():
    fixtures = make_schedule(list(AGENTS), config.COLS ** 2, config.SEED)

    assert len(fixtures) == 3528
    ordered_games = Counter((first, second, opening) for _, first, second, opening, _ in fixtures)
    assert len(ordered_games) == len(fixtures)
    for (_, first, second, opening, _), (_, next_first, next_second, next_opening, _) in zip(
        fixtures[::2], fixtures[1::2]
    ):
        assert (first, second, opening) == (next_second, next_first, next_opening)


def test_win_rates_include_draws_in_the_denominator():
    games = pd.DataFrame(
        {"first_agent": ["heuristic", "mlp", "heuristic"],
         "second_agent": ["mlp", "heuristic", "mlp"],
         "winner_agent": ["heuristic", "heuristic", None]}
    )

    rows = {row["agent"]: row for row in summarize(games, "depth")}

    assert rows["heuristic"]["win_rate"] == pytest.approx(2 / 3)
    assert rows["mlp"]["win_rate"] == 0
    for row in rows.values():
        assert row["draws"] == 1
        assert row["wilson_low"] <= row["win_rate"] <= row["wilson_high"]
