"""Shared test helpers: random legal positions that are not over yet.

Written with plain numpy (no c4.board) so the board/search tests do not depend on the
code they are testing to build their inputs.
"""

import numpy as np
import pytest

from c4 import config

ROWS, COLS = config.ROWS, config.COLS


def _has_four(board: np.ndarray, mark: int) -> bool:
    """Slow, obviously-correct four-in-a-row check (plain loops)."""
    for r in range(ROWS):
        for c in range(COLS):
            for dr, dc in ((0, 1), (1, 0), (1, 1), (-1, 1)):
                cells = [(r + k * dr, c + k * dc) for k in range(config.INAROW)]
                if all(0 <= rr < ROWS and 0 <= cc < COLS for rr, cc in cells) and all(
                    board[rr, cc] == mark for rr, cc in cells
                ):
                    return True
    return False


def make_random_position(rng: np.random.Generator, plies: int) -> tuple[np.ndarray, int]:
    """A legal board after `plies` random moves where nobody has won yet; returns (board, mark to move)."""
    while True:
        board = np.zeros((ROWS, COLS), dtype=np.int8)
        mark = 1
        ok = True
        for _ in range(plies):
            cols = [c for c in range(COLS) if board[0, c] == 0]
            col = int(rng.choice(cols))
            row = max(r for r in range(ROWS) if board[r, col] == 0)
            board[row, col] = mark
            if _has_four(board, mark):
                ok = False
                break
            mark = 3 - mark
        if ok:
            return board, mark


@pytest.fixture
def random_positions():
    """n random non-terminal positions with ply in [lo, hi], reproducible from config.SEED."""

    def _make(n: int, lo: int = 6, hi: int = 12, seed: int = config.SEED):
        rng = np.random.default_rng(seed)
        return [make_random_position(rng, int(rng.integers(lo, hi + 1))) for _ in range(n)]

    return _make


@pytest.fixture
def has_four():
    return _has_four
