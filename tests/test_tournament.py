"""Regression tests for the shared E5 game loop."""

import pytest

from c4.agents import make_agent
from c4.eval.heuristic import heuristic
from c4.tournament import play_game


def test_game_replays_opening_and_stops_after_a_win():
    calls = []

    def play_own_column(obs, settings):
        calls.append(obs)
        return obs["mark"] - 1

    result = play_game(play_own_column, play_own_column, (0, 1))

    assert calls[0]["board"][-7:] == [1, 2, 0, 0, 0, 0, 0]
    assert [obs["mark"] for obs in calls] == [1, 2, 1, 2, 1]
    assert [move.ply for move in result.moves] == [3, 4, 5, 6, 7]
    assert result.winner == 1
    assert all(move.depth is None for move in result.moves)


def test_game_records_search_metrics_for_each_agent_move():
    first = make_agent(heuristic, depth=2)
    second = make_agent(heuristic, depth=2)

    result = play_game(first, second, (3, 2))

    for move in result.moves:
        assert move.depth == 2
        assert move.nodes > 0
        assert 0 <= move.search_ms <= move.move_ms


def test_game_reports_illegal_agent_moves():
    with pytest.raises(ValueError, match="Player 1 chose illegal column -1 at ply 3"):
        play_game(lambda obs, config: -1, lambda obs, config: 0, (0, 1))
