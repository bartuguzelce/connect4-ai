"""Tests for the demo-only search (demo/demo_search.py)."""

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "demo"))
from demo_search import best_move, is_win, legal_moves, play, status  # noqa: E402

from c4.eval.heuristic import heuristic  # noqa: E402


def empty():
    return np.zeros((6, 7), dtype=np.int8)


def test_rules():
    b = play(empty(), 3, 1)
    assert b[5, 3] == 1 and b.sum() == 1
    b = play(b, 3, 2)
    assert b[4, 3] == 2
    assert legal_moves(empty())[0] == 3  # centre first
    full = np.tile(np.array([[1, 2, 1, 2, 1, 2, 1]], dtype=np.int8), (6, 1))
    assert legal_moves(full) == []


def test_win_detection_and_status():
    b = empty()
    b[5, 0:4] = 1
    assert is_win(b, 1) and not is_win(b, 2)
    assert status(b) == "win1"
    assert status(empty()) == "ongoing"


def test_takes_an_immediate_win():
    b = empty()
    b[5, 0:3] = 1
    b[4, 0:3] = 2
    for depth in (1, 2, 4):
        assert best_move(b, 1, depth, heuristic).col == 3


def test_blocks_the_opponents_immediate_win():
    b = empty()
    b[5, 0:3] = 2  # player 2 threatens column 3
    b[5, 5] = 1
    b[5, 6] = 1  # 3 vs 2 pieces: player 1 to move
    assert best_move(b, 1, 2, heuristic).col == 3


def test_returns_a_legal_move_and_scores_every_root_move():
    b = play(play(empty(), 3, 1), 3, 2)
    result = best_move(b, 1, 3, heuristic)
    assert result.col in legal_moves(b)
    assert set(result.root_scores) == set(legal_moves(b))
    assert result.nodes > 0


def test_timed_search_respects_the_limit_and_goes_deeper_than_one():
    from demo_search import best_move_timed

    b = play(play(empty(), 3, 1), 2, 2)
    result = best_move_timed(b, 1, 0.3, heuristic)
    assert result.col in legal_moves(b)
    assert result.depth >= 2
    assert result.time_s < 0.3 + 0.5  # an interrupted iteration stops within one node check


def test_timed_search_takes_an_immediate_win():
    from demo_search import best_move_timed

    b = empty()
    b[5, 0:3] = 1
    b[4, 0:3] = 2
    assert best_move_timed(b, 1, 0.2, heuristic).col == 3
