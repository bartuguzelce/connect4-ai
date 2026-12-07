"""Board -> feature vector (CLAUDE.md §6.5). The SAME function is used for training and in play.

Feature vector (float32, length 50), always from the point of view of `mark`:
  * 42 cells, perspective-normalised: +1 = `mark`'s piece, -1 = opponent's piece, 0 = empty.
  * my_open2 / opp_open2: 4-cell windows holding exactly 2 own pieces and 2 empty cells.
  * my_open3 / opp_open3: windows holding exactly 3 own pieces and 1 empty cell.
  * center_diff: own minus opponent pieces in the center column.
  * ply: number of pieces on the board (0-42).
  * my_immediate_wins / opp_immediate_wins: playable columns where that player would win
    by dropping a piece right now.

Only information visible on the board is used (W7 "prediction-time availability"):
no game result, no future moves, no score.

Note on `mark`: the learned models are trained with mark = side to move. LearnedEval
therefore evaluates from the side to move and flips the sign when asked for the other
player (zero-sum), so a model never sees a perspective it was not trained on.
"""

from __future__ import annotations

import numpy as np

from c4 import config

ROWS, COLS, INAROW = config.ROWS, config.COLS, config.INAROW
N_CELLS = ROWS * COLS
CENTER_COL = COLS // 2


def _make_windows() -> np.ndarray:
    """All 69 lines of 4 cells, as flat indices (row 0 = top): 24 + 21 + 12 + 12."""
    wins = []
    for r in range(ROWS):
        for c in range(COLS - INAROW + 1):
            wins.append([r * COLS + c + k for k in range(INAROW)])  # horizontal
    for r in range(ROWS - INAROW + 1):
        for c in range(COLS):
            wins.append([(r + k) * COLS + c for k in range(INAROW)])  # vertical
    for r in range(ROWS - INAROW + 1):
        for c in range(COLS - INAROW + 1):
            wins.append([(r + k) * COLS + c + k for k in range(INAROW)])  # diagonal down-right
    for r in range(INAROW - 1, ROWS):
        for c in range(COLS - INAROW + 1):
            wins.append([(r - k) * COLS + c + k for k in range(INAROW)])  # diagonal up-right
    return np.array(wins, dtype=np.intp)


WINDOWS: np.ndarray = _make_windows()  # (69, 4)
N_WINDOWS = len(WINDOWS)

# Incidence matrix: entry (w*4 + k, cell) = 1 if position k of window w is that cell.
_INCIDENCE = np.zeros((N_WINDOWS * INAROW, N_CELLS), dtype=np.float32)
_INCIDENCE[np.arange(N_WINDOWS * INAROW), WINDOWS.ravel()] = 1.0

FEATURE_NAMES: list[str] = [f"cell_r{r}c{c}" for r in range(ROWS) for c in range(COLS)] + [
    "my_open2",
    "opp_open2",
    "my_open3",
    "opp_open3",
    "center_diff",
    "ply",
    "my_immediate_wins",
    "opp_immediate_wins",
]
N_FEATURES = len(FEATURE_NAMES)  # 50


def _immediate_wins(own_in_win: np.ndarray, empty_in_win: np.ndarray, playable: np.ndarray) -> np.ndarray:
    """Number of playable cells that complete a 4-in-a-row for the player whose pieces are `own`."""
    n = len(playable)
    three_and_gap = (own_in_win.sum(axis=2) == 3) & (empty_in_win.sum(axis=2) == 1)  # (n, 69)
    gap_cells = (three_and_gap[:, :, None] & empty_in_win).reshape(n, -1)  # (n, 276)
    winning_cells = (gap_cells.astype(np.float32) @ _INCIDENCE) > 0  # (n, 42)
    return (winning_cells & playable).sum(axis=1)


def features_batch(boards: np.ndarray, marks: np.ndarray | int) -> np.ndarray:
    """Vectorised features for many boards. boards: (n, 6, 7) in {0, 1, 2}; marks: (n,) or int."""
    boards = np.asarray(boards, dtype=np.int8)
    n = len(boards)
    marks = np.broadcast_to(np.asarray(marks, dtype=np.int8), (n,))
    flat = boards.reshape(n, N_CELLS)

    own = flat == marks[:, None]
    opp = (flat != 0) & ~own
    empty = flat == 0
    cells = own.astype(np.float32) - opp.astype(np.float32)

    own_w, opp_w, empty_w = own[:, WINDOWS], opp[:, WINDOWS], empty[:, WINDOWS]  # (n, 69, 4)
    n_own, n_opp, n_empty = own_w.sum(2), opp_w.sum(2), empty_w.sum(2)

    my_open2 = ((n_own == 2) & (n_empty == 2)).sum(1)
    opp_open2 = ((n_opp == 2) & (n_empty == 2)).sum(1)
    my_open3 = ((n_own == 3) & (n_empty == 1)).sum(1)
    opp_open3 = ((n_opp == 3) & (n_empty == 1)).sum(1)

    center = flat.reshape(n, ROWS, COLS)[:, :, CENTER_COL]
    center_diff = (center == marks[:, None]).sum(1) - ((center != 0) & (center != marks[:, None])).sum(1)
    ply = (~empty).sum(1)

    # A cell is playable if it is empty and sits on the bottom row or on a filled cell.
    filled = ~empty.reshape(n, ROWS, COLS)
    support = np.concatenate([filled[:, 1:, :], np.ones((n, 1, COLS), dtype=bool)], axis=1)
    playable = (empty.reshape(n, ROWS, COLS) & support).reshape(n, N_CELLS)

    my_wins = _immediate_wins(own_w, empty_w, playable)
    opp_wins = _immediate_wins(opp_w, empty_w, playable)

    extra = np.stack(
        [my_open2, opp_open2, my_open3, opp_open3, center_diff, ply, my_wins, opp_wins], axis=1
    ).astype(np.float32)
    return np.concatenate([cells, extra], axis=1)


def board_features(board: np.ndarray, mark: int) -> np.ndarray:
    """Feature vector of one board from `mark`'s point of view (CLAUDE.md §6.5 signature)."""
    return features_batch(np.asarray(board)[None], mark)[0]


def features_in_chunks(boards: np.ndarray, marks: np.ndarray, chunk: int = 500_000) -> np.ndarray:
    """features_batch over millions of boards without building huge temporary arrays."""
    out = np.empty((len(boards), N_FEATURES), dtype=np.float32)
    for start in range(0, len(boards), chunk):
        stop = start + chunk
        out[start:stop] = features_batch(boards[start:stop], marks[start:stop])
    return out
