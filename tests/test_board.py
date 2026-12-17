"""Tests for c4.board (CLAUDE.md §6.1): representation, rules, mirror and canonical key."""

import numpy as np
import pytest

from c4 import board as B
from c4 import config, data

ROWS, COLS = config.ROWS, config.COLS


def empty():
    return np.zeros((ROWS, COLS), dtype=np.int8)


def drop_all(cols, first_mark=1):
    """Play columns in order, alternating marks, starting with first_mark."""
    b, mark = empty(), first_mark
    for c in cols:
        b = B.play(b, c, mark)
        mark = B.opponent(mark)
    return b


# --- Representation -----------------------------------------------------------
def test_from_kaggle_uses_row_major_top_left_order():
    flat = [0] * 42
    flat[0] = 1  # top-left
    flat[41] = 2  # bottom-right
    flat[3 * 7 + 5] = 1  # r=3, c=5
    b = B.from_kaggle(flat)
    assert b.shape == (ROWS, COLS) and b.dtype == np.int8
    assert b[0, 0] == 1 and b[5, 6] == 2 and b[3, 5] == 1
    assert b.sum() == 4


def test_opponent():
    assert B.opponent(1) == 2 and B.opponent(2) == 1


# --- Moves --------------------------------------------------------------------
def test_play_drops_to_bottom_and_stacks():
    b = B.play(empty(), 3, 1)
    assert b[5, 3] == 1
    b = B.play(b, 3, 2)
    assert b[4, 3] == 2 and b[5, 3] == 1
    assert np.count_nonzero(b) == 2


def test_play_returns_a_copy():
    b0 = empty()
    b1 = B.play(b0, 0, 1)
    assert np.count_nonzero(b0) == 0
    assert b1 is not b0 and b1.dtype == np.int8


def test_play_full_or_invalid_column_raises():
    b = drop_all([2] * ROWS)
    with pytest.raises(ValueError):
        B.play(b, 2, 1)
    with pytest.raises(ValueError):
        B.play(empty(), 7, 1)
    with pytest.raises(ValueError):
        B.play(empty(), -1, 1)


def test_legal_moves():
    assert B.legal_moves(empty()) == list(range(COLS))
    b = drop_all([0] * ROWS + [6] * ROWS)
    assert B.legal_moves(b) == [1, 2, 3, 4, 5]


def test_is_full():
    assert not B.is_full(empty())
    b = np.ones((ROWS, COLS), dtype=np.int8)
    assert B.is_full(b)
    b[0, 4] = 0
    assert not B.is_full(b)


# --- Wins ---------------------------------------------------------------------
@pytest.mark.parametrize(
    "cells",
    [
        [(5, 0), (5, 1), (5, 2), (5, 3)],  # horizontal
        [(2, 6), (3, 6), (4, 6), (5, 6)],  # vertical
        [(2, 0), (3, 1), (4, 2), (5, 3)],  # diagonal down-right
        [(5, 3), (4, 4), (3, 5), (2, 6)],  # diagonal up-right
        [(0, 3), (1, 3), (2, 3), (3, 3)],  # vertical touching the top row
    ],
)
@pytest.mark.parametrize("mark", [1, 2])
def test_is_win_all_directions(cells, mark):
    b = empty()
    for r, c in cells:
        b[r, c] = mark
    assert B.is_win(b, mark)
    assert not B.is_win(b, B.opponent(mark))


def test_three_in_a_row_or_broken_line_is_not_a_win():
    b = empty()
    b[5, :3] = 1
    assert not B.is_win(b, 1)
    b[5, 4] = 1  # 1 1 1 . 1
    assert not B.is_win(b, 1)


def test_wrap_around_is_not_a_win():
    b = empty()
    b[4, 5:] = 1  # end of row 4 ...
    b[5, :2] = 1  # ... start of row 5: adjacent in the flat array only
    assert not B.is_win(b, 1)


def test_is_win_matches_reference_on_random_boards(has_four):
    rng = np.random.default_rng(config.SEED)
    for _ in range(300):
        b = rng.integers(0, 3, size=(ROWS, COLS)).astype(np.int8)
        for mark in (1, 2):
            assert B.is_win(b, mark) == has_four(b, mark)


# --- Mirror and canonical key -------------------------------------------------
def test_mirror():
    b = drop_all([0, 1, 1])
    m = B.mirror(b)
    assert np.array_equal(m, b[:, ::-1])
    assert np.array_equal(B.mirror(m), b)


def test_canonical_key_same_for_board_and_mirror():
    b = drop_all([0, 1, 1, 5])
    assert isinstance(B.canonical_key(b), bytes)
    assert B.canonical_key(b) == B.canonical_key(B.mirror(b))
    assert B.canonical_key(b) != B.canonical_key(drop_all([0, 1, 1, 6]))


def test_canonical_key_matches_data_py(random_positions):
    """Mirror groups in E2–E4 come from data.canonical_boards; both definitions must agree."""
    boards = [b for b, _ in random_positions(200, lo=0, hi=30)]
    rng = np.random.default_rng(config.SEED + 1)
    boards += [rng.integers(0, 3, size=(ROWS, COLS)).astype(np.int8) for _ in range(200)]
    for b in boards:
        assert B.canonical_key(b) == data.canonical_boards(b[None])[0].tobytes()


def test_canonical_key_ignores_memory_layout():
    b = drop_all([0, 1, 1, 5])
    view = np.asfortranarray(b)  # same values, different memory order
    assert B.canonical_key(view) == B.canonical_key(b)


# --- Display ------------------------------------------------------------------
def test_render_shows_pieces_and_column_numbers():
    text = B.render(drop_all([3, 3]))
    lines = text.splitlines()
    assert len(lines) == ROWS + 1
    assert "X" in lines[ROWS - 1] and "O" in lines[ROWS - 2]
    assert "0" in lines[-1] and "6" in lines[-1]
