"""Tests for the demo server's helpers (demo/server.py); no network or model files needed."""

import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "demo"))
import server  # noqa: E402

from c4.eval.heuristic import heuristic  # noqa: E402


def moves(cols):
    return [{"col": c, "mark": i % 2 + 1} for i, c in enumerate(cols)]


def test_history_has_one_value_per_position():
    h = server.evaluation_history(moves([3, 3, 2]), 1, names=["heuristic"])
    assert h["plies"] == [0, 1, 2, 3]
    assert len(h["values"]["heuristic"]) == 4
    assert h["values"]["heuristic"][0] == pytest.approx(heuristic(np.zeros((6, 7), dtype=np.int8), 1), abs=1e-4)


def test_history_uses_the_requested_point_of_view():
    h = server.evaluation_history(moves([3]), 2, names=["heuristic"])["values"]["heuristic"]
    board = np.zeros((6, 7), dtype=np.int8)
    board[5, 3] = 1
    assert h[1] == pytest.approx(heuristic(board, 2), abs=1e-4)


def test_history_stops_at_the_end_of_the_game():
    h = server.evaluation_history(moves([0, 1, 0, 1, 0, 1, 0]), 1, names=["heuristic"])  # red wins on move 7
    assert h["plies"] == list(range(7))


def test_history_rejects_illegal_moves():
    with pytest.raises(ValueError):
        server.evaluation_history(moves([0] * 7), 1, names=["heuristic"])  # column 0 holds only 6
    with pytest.raises(ValueError):
        server.evaluation_history([{"col": 3, "mark": 2}], 1, names=["heuristic"])  # yellow cannot start


def test_parse_board_rejects_bad_shapes_and_values():
    with pytest.raises(ValueError):
        server.parse_board([[0] * 7] * 5)
    with pytest.raises(ValueError):
        server.parse_board([[3] * 7] * 6)
    assert server.parse_board([[0] * 7] * 6).shape == (6, 7)


def test_features_endpoint_names():
    assert server.ENGINEERED[0] == "my_open2" and len(server.ENGINEERED) == 8
