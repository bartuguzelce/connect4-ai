"""Tests for c4.features: hand-made positions + comparison with a slow, obviously-correct reference."""

import numpy as np
import pytest

from c4 import config
from c4.features import (
    FEATURE_NAMES,
    N_FEATURES,
    WINDOWS,
    board_features,
    features_batch,
    features_in_chunks,
)

ROWS, COLS = config.ROWS, config.COLS


def feat(board, mark, name):
    return board_features(np.array(board, dtype=np.int8), mark)[FEATURE_NAMES.index(name)]


def empty_board():
    return np.zeros((ROWS, COLS), dtype=np.int8)


# --- Slow reference implementation (plain Python loops) -----------------------
def ref_lines():
    lines = []
    for r in range(ROWS):
        for c in range(COLS):
            for dr, dc in ((0, 1), (1, 0), (1, 1), (-1, 1)):
                cells = [(r + k * dr, c + k * dc) for k in range(4)]
                if all(0 <= rr < ROWS and 0 <= cc < COLS for rr, cc in cells):
                    lines.append(cells)
    return lines


LINES = ref_lines()


def ref_wins_by_dropping(board, player, col):
    rows = [r for r in range(ROWS) if board[r, col] == 0]
    if not rows:
        return False
    cell = (max(rows), col)  # lowest empty cell (row 0 = top)
    b = board.copy()
    b[cell] = player
    # only lines through the new piece count: an old four-in-a-row is not "won by this move"
    return any(cell in line and all(b[r, c] == player for r, c in line) for line in LINES)


def ref_features(board, mark):
    opp = 3 - mark
    cells = [1.0 if v == mark else -1.0 if v == opp else 0.0 for v in board.ravel()]

    def count(player, k):
        return sum(
            1
            for line in LINES
            if sum(board[r, c] == player for r, c in line) == k
            and sum(board[r, c] == 0 for r, c in line) == 4 - k
        )

    center = board[:, COLS // 2]
    return np.array(
        cells
        + [
            count(mark, 2),
            count(opp, 2),
            count(mark, 3),
            count(opp, 3),
            int((center == mark).sum() - (center == opp).sum()),
            int((board != 0).sum()),
            sum(ref_wins_by_dropping(board, mark, c) for c in range(COLS)),
            sum(ref_wins_by_dropping(board, opp, c) for c in range(COLS)),
        ],
        dtype=np.float32,
    )


def random_positions(n, seed=config.SEED):
    """Boards reached by random legal play (may include finished games, that's fine here)."""
    rng = np.random.default_rng(seed)
    boards = []
    for _ in range(n):
        b = empty_board()
        player = 1
        for _ in range(rng.integers(0, 30)):
            legal = [c for c in range(COLS) if b[0, c] == 0]
            col = rng.choice(legal)
            row = max(r for r in range(ROWS) if b[r, col] == 0)
            b[row, col] = player
            player = 3 - player
        boards.append(b)
    return np.stack(boards)


# --- Tests --------------------------------------------------------------------
def test_shapes_names_and_window_count():
    assert len(WINDOWS) == 69
    assert N_FEATURES == len(FEATURE_NAMES) == 50
    f = board_features(empty_board(), 1)
    assert f.shape == (50,) and f.dtype == np.float32


def test_matches_slow_reference_on_random_positions():
    boards = random_positions(300)
    for mark in (1, 2):
        got = features_batch(boards, mark)
        want = np.stack([ref_features(b, mark) for b in boards])
        np.testing.assert_array_equal(got, want)


def test_single_board_and_chunks_equal_batch():
    boards = random_positions(50, seed=7)
    marks = np.where(np.arange(50) % 2 == 0, 1, 2).astype(np.int8)
    batch = features_batch(boards, marks)
    np.testing.assert_array_equal(features_in_chunks(boards, marks, chunk=8), batch)
    for i in (0, 13, 49):
        np.testing.assert_array_equal(board_features(boards[i], marks[i]), batch[i])


def test_perspective_swap_flips_cells_and_swaps_sides():
    b = random_positions(1, seed=3)[0]
    f1, f2 = board_features(b, 1), board_features(b, 2)
    np.testing.assert_array_equal(f1[:42], -f2[:42])
    name = FEATURE_NAMES.index
    for mine, theirs in (("my_open2", "opp_open2"), ("my_open3", "opp_open3"),
                         ("my_immediate_wins", "opp_immediate_wins")):
        assert f1[name(mine)] == f2[name(theirs)]
    assert f1[name("center_diff")] == -f2[name("center_diff")]


def test_horizontal_three_on_bottom_row_is_an_immediate_win():
    b = empty_board()
    b[5, 0:3] = 1  # three in a row bottom-left, column 3 playable
    b[4, 0:2] = 2
    assert feat(b, 1, "my_open3") == 1
    assert feat(b, 1, "my_immediate_wins") == 1
    assert feat(b, 2, "opp_immediate_wins") == 1


def test_three_with_unsupported_gap_is_open3_but_not_immediate_win():
    b = empty_board()
    b[4, 0:3] = 1  # three in row 4, but cell (4, 3) has nothing below it
    b[5, 0:3] = 2
    assert feat(b, 1, "my_open3") == 1
    assert feat(b, 1, "my_immediate_wins") == 0


def test_vertical_three_and_center_and_ply():
    b = empty_board()
    b[3:6, 3] = 1  # three stacked in the center column
    b[5, 0:2] = 2
    assert feat(b, 1, "my_immediate_wins") == 1
    assert feat(b, 1, "center_diff") == 3
    assert feat(b, 2, "center_diff") == -3
    assert feat(b, 1, "ply") == 5


def test_empty_board_has_no_windows_counted():
    f = board_features(empty_board(), 1)
    assert not f.any()


@pytest.mark.parametrize("mark", [1, 2])
def test_mirror_keeps_engineered_features(mark):
    b = random_positions(1, seed=11)[0]
    f, fm = board_features(b, mark), board_features(b[:, ::-1], mark)
    np.testing.assert_array_equal(f[42:], fm[42:])
