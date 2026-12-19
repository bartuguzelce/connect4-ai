"""Learned evaluation function (CLAUDE.md §6.6): a trained scikit-learn model as an EvalFn.

    evaluate = LearnedEval("models/final_mlp.joblib")
    value = evaluate(board, mark)          # in [-1, 1], positive = good for `mark`

How a call works:
  1. Find the side to move from the board (player 1 always moves first).
  2. Turn the board AND its left-right mirror image into the 50 features of c4.features FROM
     THE SIDE TO MOVE'S VIEW, exactly as in training (the models were never shown any other
     perspective).
  3. value = P(win) - P(loss) = 2 * P(win) - 1 for the side to move, averaged over the board
     and its mirror image (both rows go through ONE predict_proba call).
  4. If `mark` is the other player, return -value (zero-sum game).

Mirror averaging (16 Dec, model audit): a position and its mirror image have the same value,
but a flexible model does not always give them the same score (final MLP: sign disagreement
on 4.0 % of asymmetric test positions; opening moves in columns 2 and 4 scored +0.87 and
+0.12). Averaging the two predictions makes the evaluation symmetric by construction, removes
part of the label noise the model has learned, and costs about 30 µs per call because both
rows share one model call. It is the prediction-time counterpart of mirror augmentation
(test-time augmentation). Pass mirror_average=False for the raw model output.

Speed: scikit-learn may start a thread pool for every prediction, which costs far more than
the prediction itself for a single row. By default the first LearnedEval limits the native
thread pools of the whole process to one thread, once. Limiting per call would add ~0.2 ms to
every call. Training code should not create a LearnedEval, or should pass single_thread=False.
"""

from __future__ import annotations

from pathlib import Path

import joblib
import numpy as np
from threadpoolctl import threadpool_limits

from c4 import data, features

_THREAD_LIMIT = None  # process-wide limiter, set once


def _limit_threads_once() -> None:
    global _THREAD_LIMIT
    if _THREAD_LIMIT is None:
        _THREAD_LIMIT = threadpool_limits(limits=1)


class LearnedEval:
    """Callable EvalFn wrapping a model saved as {"model", "feature_names", "classes", ...}."""

    def __init__(self, model_path: str | Path, single_thread: bool = True, mirror_average: bool = True):
        bundle = joblib.load(model_path)
        if list(bundle["feature_names"]) != features.FEATURE_NAMES:
            raise ValueError(
                f"{model_path}: model was trained on different features than c4.features "
                "provides now; retrain it."
            )
        self.model = bundle["model"]
        self.info = {k: v for k, v in bundle.items() if k != "model"}
        classes = list(self.model.classes_)
        if data.BIN_WIN not in classes:
            raise ValueError(f"{model_path}: no win class ({data.BIN_WIN}) in {classes}")
        self._win_col = classes.index(data.BIN_WIN)
        self.mirror_average = mirror_average
        self.name = Path(model_path).stem + ("" if mirror_average else " (no mirror average)")
        if single_thread:
            _limit_threads_once()

    def _value_for_mover(self, x: np.ndarray) -> np.ndarray:
        p_win = self.model.predict_proba(x)[:, self._win_col]
        return 2.0 * p_win - 1.0

    def __call__(self, board: np.ndarray, mark: int) -> float:
        board = np.asarray(board)
        mover = int(data.side_to_move(board[None])[0])
        if self.mirror_average:
            x = features.features_batch(np.stack([board, board[:, ::-1]]), mover)
            value = float(self._value_for_mover(x).mean())
        else:
            value = float(self._value_for_mover(features.board_features(board, mover)[None])[0])
        return value if mark == mover else -value

    def evaluate_batch(self, boards: np.ndarray, marks: np.ndarray | int) -> np.ndarray:
        """Same as calling the object on each board, but vectorised (for analysis, not search)."""
        boards = np.asarray(boards)
        movers = data.side_to_move(boards)
        value = self._value_for_mover(features.features_batch(boards, movers))
        if self.mirror_average:
            mirrored = np.ascontiguousarray(boards[:, :, ::-1])
            value = (value + self._value_for_mover(features.features_batch(mirrored, movers))) / 2
        marks = np.broadcast_to(np.asarray(marks), movers.shape)
        return np.where(marks == movers, value, -value)

    def __repr__(self) -> str:
        return f"LearnedEval({self.name})"
