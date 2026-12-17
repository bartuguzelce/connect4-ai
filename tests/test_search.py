"""Tests for c4.search (CLAUDE.md §6.2–6.3).

Key properties checked here (also good Q&A answers):
  * alpha-beta returns the SAME score as minimax (pruning never changes the result);
  * with the same move order it also returns the same move, and never expands more nodes;
  * move ordering keeps the score and reduces the node count on average;
  * eval_fn is called only on non-terminal leaves and always with the ROOT player's mark
    (rule (a), CLAUDE.md §6.3);
  * terminal scores are +WIN_SCORE - ply / -WIN_SCORE + ply / 0, so faster wins are preferred.
"""

import time

import numpy as np
import pytest

from c4 import board as B
from c4 import config
from c4.eval.heuristic import heuristic
from c4.search import SearchResult, alphabeta, iterative_deepening, minimax

W = config.WIN_SCORE


def empty():
    return np.zeros((config.ROWS, config.COLS), dtype=np.int8)


def place(cells_1=(), cells_2=()):
    b = empty()
    for r, c in cells_1:
        b[r, c] = 1
    for r, c in cells_2:
        b[r, c] = 2
    return b


def zero_eval(board, mark):
    return 0.0


# Player 1 to move (4 pieces each side would be 2 to move; here 3 vs 3 -> 1 to move)
# Player 1 has three in the bottom row (cols 0-2); col 3 wins immediately.
WIN_NOW = place(cells_1=[(5, 0), (5, 1), (5, 2)], cells_2=[(4, 0), (4, 1), (4, 2)])
# Player 2 to move; player 1 threatens col 3 again; player 2 must block it.
MUST_BLOCK = place(cells_1=[(5, 0), (5, 1), (5, 2)], cells_2=[(5, 6), (4, 6)])


# --- Result object --------------------------------------------------------------
@pytest.mark.parametrize("search", ["minimax", "alphabeta", "alphabeta_noorder"])
def test_result_fields_are_filled(search):
    b = place(cells_1=[(5, 3)], cells_2=[(5, 2)])
    fn = {
        "minimax": lambda: minimax(b, 1, 3, heuristic),
        "alphabeta": lambda: alphabeta(b, 1, 3, heuristic),
        "alphabeta_noorder": lambda: alphabeta(b, 1, 3, heuristic, ordering=False),
    }[search]
    res = fn()
    assert isinstance(res, SearchResult)
    assert res.col in B.legal_moves(b)
    assert res.depth == 3
    assert res.nodes > 0
    assert res.time_s > 0
    assert -1.0 <= res.score <= 1.0  # no terminal reached in 3 plies here


def test_search_does_not_modify_the_board():
    b = place(cells_1=[(5, 3)], cells_2=[(5, 2)])
    before = b.copy()
    minimax(b, 1, 3, heuristic)
    alphabeta(b, 1, 4, heuristic)
    iterative_deepening(b, 1, heuristic, time_limit_s=0.2, max_depth=4)
    assert np.array_equal(b, before)


def test_no_legal_move_raises():
    full = np.ones((config.ROWS, config.COLS), dtype=np.int8)
    with pytest.raises(ValueError):
        alphabeta(full, 1, 2, heuristic)
    with pytest.raises(ValueError):
        iterative_deepening(full, 1, heuristic, time_limit_s=0.1)


# --- Correctness: alpha-beta == minimax ------------------------------------------
@pytest.mark.parametrize("depth", [1, 2, 3, 4])
def test_alphabeta_matches_minimax(random_positions, depth):
    for b, mark in random_positions(12):
        mm = minimax(b, mark, depth, heuristic)
        ab_plain = alphabeta(b, mark, depth, heuristic, ordering=False)
        ab_order = alphabeta(b, mark, depth, heuristic, ordering=True)
        assert ab_plain.score == pytest.approx(mm.score)
        assert ab_order.score == pytest.approx(mm.score)
        # Same move order + strict improvement -> same move, never more nodes.
        assert ab_plain.col == mm.col
        assert ab_plain.nodes <= mm.nodes


def test_ordering_reduces_nodes_on_average(random_positions):
    plain = order = 0
    for b, mark in random_positions(15):
        plain += alphabeta(b, mark, 5, heuristic, ordering=False).nodes
        order += alphabeta(b, mark, 5, heuristic, ordering=True).nodes
    assert order < plain


def test_minimax_node_count_on_empty_board():
    # Full tree, no terminals within 2 plies: 1 root + 7 + 49 nodes.
    assert minimax(empty(), 1, 2, zero_eval).nodes == 1 + 7 + 49


# --- Tactics and terminal scores ---------------------------------------------------
@pytest.mark.parametrize("search", [minimax, alphabeta])
@pytest.mark.parametrize("depth", [1, 2, 4])
def test_takes_immediate_win(search, depth):
    res = search(WIN_NOW, 1, depth, heuristic)
    assert res.col == 3
    assert res.score == W - 1


@pytest.mark.parametrize("search", [minimax, alphabeta])
def test_blocks_immediate_threat(search):
    res = search(MUST_BLOCK, 2, 2, heuristic)
    assert res.col == 3


def test_sees_unavoidable_loss_with_its_ply():
    # Player 1 has two separate immediate threats (cols 0 and 4 on the bottom row: . 1 1 1 .).
    b = place(cells_1=[(5, 1), (5, 2), (5, 3)], cells_2=[(4, 1), (4, 2)])
    res = alphabeta(b, 2, 2, heuristic)
    assert res.score == -W + 2  # player 2 moves (ply 1), player 1 wins at ply 2


def test_prefers_faster_win():
    # Win now in col 3 (ply 1) — other moves can only win later; score must be W - 1.
    res = alphabeta(WIN_NOW, 1, 5, heuristic)
    assert res.col == 3 and res.score == W - 1


def test_draw_scores_zero():
    # Board with one empty cell; filling it ends the game in a draw (no four for anybody).
    pattern = np.array(
        [
            [1, 1, 2, 2, 1, 1, 0],
            [2, 2, 1, 1, 2, 2, 1],
            [1, 1, 2, 2, 1, 1, 2],
            [2, 2, 1, 1, 2, 2, 1],
            [1, 1, 2, 2, 1, 1, 2],
            [2, 2, 1, 1, 2, 2, 1],
        ],
        dtype=np.int8,
    )
    assert not B.is_win(pattern, 1) and not B.is_win(pattern, 2)
    assert not B.is_win(B.play(pattern, 6, 2), 2)
    res = alphabeta(pattern, 2, 3, heuristic)  # depth larger than the moves left
    assert res.col == 6 and res.score == 0


# --- eval_fn calling rule (a) -------------------------------------------------------
@pytest.mark.parametrize("root_mark_case", [0, 1])
def test_eval_only_on_non_terminal_leaves_with_root_mark(random_positions, root_mark_case):
    calls = []

    def spy(board, mark):
        calls.append(mark)
        assert not B.is_win(board, 1) and not B.is_win(board, 2), "eval_fn called on a won board"
        assert not B.is_full(board), "eval_fn called on a full board"
        return heuristic(board, mark)

    positions = [p for p in random_positions(10) if (p[1] - 1) == root_mark_case]
    assert positions
    for b, mark in positions:
        calls.clear()
        for depth in (1, 2, 3):  # odd and even depths: leaves with either side to move
            minimax(b, mark, depth, spy)
            alphabeta(b, mark, depth, spy)
        assert calls and set(calls) == {mark}


def test_score_is_from_root_players_view():
    # Same position searched for each side: a won position is positive for the winner only.
    assert alphabeta(WIN_NOW, 1, 1, heuristic).score > 0


# --- Iterative deepening -------------------------------------------------------------
def test_iterative_deepening_matches_fixed_depth():
    b = place(cells_1=[(5, 3), (4, 3)], cells_2=[(5, 2), (5, 4)])
    fixed = alphabeta(b, 1, 4, heuristic)
    res = iterative_deepening(b, 1, heuristic, time_limit_s=30.0, max_depth=4)
    assert res.depth == 4
    assert res.score == pytest.approx(fixed.score)
    assert res.col in B.legal_moves(b)


@pytest.mark.parametrize("limit", [0.05, 0.3])
def test_iterative_deepening_respects_time_limit(limit):
    t0 = time.perf_counter()
    res = iterative_deepening(empty(), 1, heuristic, time_limit_s=limit)
    elapsed = time.perf_counter() - t0
    assert elapsed < limit + 0.1
    assert res.time_s <= elapsed
    assert res.depth >= 1
    assert res.col in range(config.COLS)


def test_iterative_deepening_always_returns_a_move_even_with_no_time():
    res = iterative_deepening(MUST_BLOCK, 2, heuristic, time_limit_s=0.0)
    assert res.depth >= 1 and res.col in B.legal_moves(MUST_BLOCK)


def test_iterative_deepening_stops_on_forced_win():
    res = iterative_deepening(WIN_NOW, 1, heuristic, time_limit_s=5.0)
    assert res.col == 3 and res.score == W - 1
    assert res.time_s < 1.0  # no need to search deeper once a win in 1 is proven


def test_iterative_deepening_depth_capped_by_empty_cells():
    b = np.array(
        [
            [1, 1, 2, 2, 1, 1, 0],
            [2, 2, 1, 1, 2, 2, 1],
            [1, 1, 2, 2, 1, 1, 2],
            [2, 2, 1, 1, 2, 2, 1],
            [1, 1, 2, 2, 1, 1, 2],
            [2, 2, 1, 1, 2, 2, 1],
        ],
        dtype=np.int8,
    )
    res = iterative_deepening(b, 2, heuristic, time_limit_s=2.0)
    assert res.col == 6 and res.depth == 1
