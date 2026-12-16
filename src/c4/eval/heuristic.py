"""Window-based evaluation for Connect Four."""

from math import tanh

import numpy as np

from c4.config import COLS
from c4.features import WINDOWS

SCORE_SCALE = 20.0

def heuristic(board: np.ndarray, mark: int) -> float:
    """Evaluate a non-terminal board from the given player's perspective."""
    windows = board.ravel()[WINDOWS]

    own_count = np.count_nonzero(windows == mark, axis=1)
    opponent_count = np.count_nonzero(windows == 3 - mark, axis=1)
    empty_count = np.count_nonzero(windows == 0, axis=1)

    own_threes = np.count_nonzero((own_count == 3) & (empty_count == 1))
    own_twos = np.count_nonzero((own_count == 2) & (empty_count == 2))
    opponent_threes = np.count_nonzero((opponent_count == 3) & (empty_count == 1))
    center_count = np.count_nonzero(board[:, COLS // 2] == mark)

    score = 5 * own_threes + 2 * own_twos - 4 * opponent_threes + 3 * center_count
    return tanh(score / SCORE_SCALE)
