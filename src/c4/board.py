"""Board representation and game rules (CLAUDE.md §6.1).

Representation (shared by every module and by the datasets, see data.py):
  * ``np.ndarray`` of shape (6, 7) and dtype ``np.int8``;
  * row 0 is the TOP row, so the flat index of cell (r, c) is ``r * 7 + c`` — exactly the
    order of Kaggle's ``obs.board`` list and of the ``pos_01 … pos_42`` dataset columns;
  * 0 = empty, 1 = player 1 (moves first), 2 = player 2.

All public functions treat boards as values: ``play`` returns a NEW board and never changes
its input. The search engine (search.py) uses its own in-place copy for speed and only needs
``CELL_WINDOWS`` / ``is_win_at`` from here.
"""

from __future__ import annotations

import numpy as np

from c4 import config
from c4.features import WINDOWS  # the 69 lines of four cells, flat indices, shape (69, 4)

ROWS, COLS = config.ROWS, config.COLS
N_CELLS = ROWS * COLS

_SYMBOLS = {0: ".", 1: "X", 2: "O"}

# For every cell, the lines of four that pass through it (3 to 13 lines, shape (k, 4)).
# After a move only these lines can have become a win, so checking them is enough.
CELL_WINDOWS: list[np.ndarray] = [WINDOWS[(WINDOWS == cell).any(axis=1)] for cell in range(N_CELLS)]


def from_kaggle(obs_board: list[int]) -> np.ndarray:
    """Kaggle's 42-element ``obs.board`` list (row-major, top row first) -> (6, 7) int8 board."""
    board = np.array(obs_board, dtype=np.int8)
    if board.size != N_CELLS:
        raise ValueError(f"expected {N_CELLS} cells, got {board.size}")
    return board.reshape(ROWS, COLS)


def legal_moves(board: np.ndarray) -> list[int]:
    """Columns that are not full (a column is full when its top cell is taken), left to right."""
    return np.flatnonzero(board[0] == 0).tolist()


def play(board: np.ndarray, col: int, mark: int) -> np.ndarray:
    """Drop a piece of `mark` into `col` and return the NEW board (the input is not changed)."""
    if not 0 <= col < COLS:
        raise ValueError(f"column {col} is outside 0..{COLS - 1}")
    empty_rows = np.flatnonzero(board[:, col] == 0)
    if empty_rows.size == 0:
        raise ValueError(f"column {col} is full")
    new = np.array(board, dtype=np.int8)  # copy
    new[empty_rows[-1], col] = mark  # lowest empty cell (largest row index, row 0 = top)
    return new


def is_win(board: np.ndarray, mark: int) -> bool:
    """True if `mark` has four in a row anywhere (horizontal, vertical or diagonal)."""
    lines = np.asarray(board).ravel()[WINDOWS]  # (69, 4)
    return bool((lines == mark).all(axis=1).any())


def is_win_at(flat: np.ndarray, cell: int, mark: int) -> bool:
    """Fast win test after `mark` was placed on `cell`: only lines through that cell are checked.

    `flat` is the board as a flat array of 42 cells (``board.ravel()``).
    """
    return bool((flat[CELL_WINDOWS[cell]] == mark).all(axis=1).any())


def is_full(board: np.ndarray) -> bool:
    """True if no move is left (top row full)."""
    return bool((board[0] != 0).all())


def opponent(mark: int) -> int:
    """The other player: 1 <-> 2."""
    return 3 - mark


def mirror(board: np.ndarray) -> np.ndarray:
    """Left-right mirror image. Connect Four is symmetric, so a board and its mirror have the same value."""
    return board[:, ::-1]


def canonical_key(board: np.ndarray) -> bytes:
    """Mirror-group id: the smaller of the bytes of the board and of its mirror image.

    Identical to ``data.canonical_boards`` (used for the mirror-grouped folds in E2–E4), so a
    board and its mirror always get the same key. Also usable as a transposition-table key.
    """
    board = np.asarray(board, dtype=np.int8)
    a = np.ascontiguousarray(board).tobytes()
    b = np.ascontiguousarray(board[:, ::-1]).tobytes()
    return min(a, b)


def render(board: np.ndarray) -> str:
    """Text picture of the board (X = player 1, O = player 2, . = empty) with column numbers."""
    lines = [" ".join(_SYMBOLS[int(v)] for v in row) for row in board]
    lines.append(" ".join(str(c) for c in range(COLS)))
    return "\n".join(lines)
