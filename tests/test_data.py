"""Tests for c4.data.

Part 1 uses tiny hand-made boards (always runs).
Part 2 re-checks the dataset facts of CLAUDE.md §12.1 on the real CSV (skipped if not downloaded).
"""

import numpy as np
import pandas as pd
import pytest

from c4 import data

# A board drawn by hand, row 0 = TOP, row 5 = bottom. 1 = first player, 2 = second player.
HAND_BOARD = np.array(
    [
        [0, 0, 0, 0, 0, 0, 0],
        [0, 0, 0, 0, 0, 0, 0],
        [0, 0, 0, 0, 0, 0, 0],
        [0, 0, 0, 2, 0, 0, 0],
        [0, 0, 0, 1, 0, 0, 0],
        [1, 0, 2, 1, 0, 0, 2],
    ],
    dtype=np.int8,
)


def hand_board_as_csv_cells() -> np.ndarray:
    """The same board in raw CSV encoding: +1 first player, -1 second player."""
    cells = HAND_BOARD.astype(np.int8).ravel().copy()
    cells[cells == 2] = -1
    return cells[None, :]


# --- Part 1: unit tests ---------------------------------------------------------
def test_csv_cells_to_boards_keeps_kaggle_order_and_recodes_minus_one():
    boards = data.csv_cells_to_boards(hand_board_as_csv_cells())
    assert boards.shape == (1, 6, 7) and boards.dtype == np.int8
    np.testing.assert_array_equal(boards[0], HAND_BOARD)
    # pos_36 (index 35) is the bottom-left cell
    assert boards[0, 5, 0] == 1


def test_side_to_move_counts_pieces():
    empty = np.zeros((1, 6, 7), dtype=np.int8)
    one_move = empty.copy()
    one_move[0, 5, 3] = 1
    assert data.side_to_move(empty)[0] == 1
    assert data.side_to_move(one_move)[0] == 2
    assert data.side_to_move(HAND_BOARD[None])[0] == 1  # 3 pieces each -> player 1 to move


def test_score_for_mark_flips_for_second_player():
    score = np.array([0.8, -0.3], dtype=np.float32)
    np.testing.assert_allclose(data.score_for_mark(score, 1), [0.8, -0.3])
    np.testing.assert_allclose(data.score_for_mark(score, 2), [-0.8, 0.3])
    np.testing.assert_allclose(data.score_for_mark(score, np.array([1, 2])), [0.8, 0.3])


def test_score_to_class_thresholds():
    score = np.array([-1.0, -0.2, -0.1, 0.0, 0.1, 0.2, 1.0])
    got = data.score_to_class(score, tau=0.1)
    np.testing.assert_array_equal(got, [-1, -1, 0, 0, 0, 1, 1])
    with pytest.raises(ValueError):
        data.score_to_class(score, tau=1.5)


def test_binary_target_is_win_only_for_positive_scores():
    got = data.binary_target(np.array([-1.0, -0.01, 0.0, 0.01, 1.0]))
    np.testing.assert_array_equal(got, [0, 0, 0, 1, 1])
    assert got.dtype == np.int8


def test_mirror_pair_shares_a_group_and_other_boards_do_not():
    mirrored = HAND_BOARD[:, ::-1]
    other = HAND_BOARD.copy()
    other[2, 3] = 1
    symmetric = np.zeros((6, 7), dtype=np.int8)
    symmetric[5, 3] = 1
    ids = data.mirror_group_ids(np.stack([HAND_BOARD, mirrored, other, symmetric]))
    assert ids[0] == ids[1]
    assert len({ids[0], ids[2], ids[3]}) == 3


def test_canonical_board_is_the_lexicographic_min():
    pair = np.stack([HAND_BOARD, HAND_BOARD[:, ::-1]])
    canon = data.canonical_boards(pair)
    expected = min(HAND_BOARD.tobytes(), HAND_BOARD[:, ::-1].copy().tobytes())
    assert canon[0].tobytes() == expected and canon[1].tobytes() == expected


def test_load_csv_round_trip(tmp_path):
    cells = hand_board_as_csv_cells()[0]
    row = dict(zip(data.POS_COLS, cells)) | {"winner": 0.25, "last_player": -1, "is_terminal": 0}
    path = tmp_path / "tiny.csv"
    pd.DataFrame([row]).to_csv(path, index=False)
    ps = data.load_csv(path)
    np.testing.assert_array_equal(ps.boards[0], HAND_BOARD)
    assert ps.score[0] == pytest.approx(0.25)
    assert ps.is_terminal is not None and not ps.is_terminal[0]


# --- Part 2: facts about the real data (CLAUDE.md §12.1) -------------------------
needs_data = pytest.mark.skipif(not data.EVALUATED_CSV.exists(), reason="10M CSV not downloaded")


def _has_four(p: np.ndarray) -> np.ndarray:
    """Vectorised 4-in-a-row check on a boolean (n, 6, 7) array (test helper only)."""
    h = p[:, :, :-3] & p[:, :, 1:-2] & p[:, :, 2:-1] & p[:, :, 3:]
    v = p[:, :-3, :] & p[:, 1:-2, :] & p[:, 2:-1, :] & p[:, 3:, :]
    d1 = p[:, :-3, :-3] & p[:, 1:-2, 1:-2] & p[:, 2:-1, 2:-1] & p[:, 3:, 3:]
    d2 = p[:, 3:, :-3] & p[:, 2:-1, 1:-2] & p[:, 1:-2, 2:-1] & p[:, :-3, 3:]
    return h.any((1, 2)) | v.any((1, 2)) | d1.any((1, 2)) | d2.any((1, 2))


@pytest.fixture(scope="module")
def sample():
    return data.load_csv(data.EVALUATED_CSV, nrows=50_000)


@needs_data
def test_real_boards_obey_gravity_with_row0_on_top(sample):
    filled = sample.boards != 0
    floating = filled[:, :-1, :] & ~filled[:, 1:, :]  # a piece with an empty cell below it
    assert not floating.any()


@needs_data
def test_real_boards_first_player_moves_first(sample):
    b = sample.boards.reshape(len(sample), -1)
    diff = (b == 1).sum(1) - (b == 2).sum(1)
    assert set(np.unique(diff)) <= {0, 1}


@needs_data
def test_real_score_is_from_first_players_view(sample):
    won_by_1 = _has_four(sample.boards == 1)
    won_by_2 = _has_four(sample.boards == 2)
    assert won_by_1.any() and won_by_2.any()
    assert (sample.score[won_by_1] == 1).all()
    assert (sample.score[won_by_2] == -1).all()
    assert sample.is_terminal[won_by_1 | won_by_2].all()
