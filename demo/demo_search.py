"""DEMO-ONLY alpha-beta search, so the browser demo can run before the team's engine exists.

This is NOT the project's search engine (src/c4/search.py, Ataberk) and is not used by any
experiment. When search.py is in the repository, demo/server.py should call it instead and
this file can be deleted. It follows the same conventions (CLAUDE.md §6.2, §6.3):

  * eval_fn(board, mark) -> value in [-1, 1], positive = good for `mark`, called only on
    non-terminal leaves; here always with the side to move at the leaf (negamax form);
  * terminal scores +WIN_SCORE - ply / -WIN_SCORE + ply / 0, so faster wins are preferred;
  * move ordering from the centre outwards (config.MOVE_ORDER); with a time limit, iterative
    deepening searches depth 1, 2, 3, ... and tries the previous best move first.

One addition for speed: at the last level the non-terminal children of a node are evaluated in
one batch, which makes the learned evaluators much cheaper (LearnedEval.evaluate_batch).
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field

import numpy as np

from c4 import config, features
from c4.eval.learned import LearnedEval

ROWS, COLS = config.ROWS, config.COLS
DECISIVE = config.WIN_SCORE - config.ROWS * config.COLS  # |score| above this = forced win/loss


def legal_moves(board: np.ndarray, first: int | None = None) -> list[int]:
    moves = [c for c in config.MOVE_ORDER if board[0, c] == 0]
    if first in moves:
        moves.remove(first)
        moves.insert(0, first)
    return moves


def play(board: np.ndarray, col: int, mark: int) -> np.ndarray:
    row = int(np.max(np.flatnonzero(board[:, col] == 0)))
    new = board.copy()
    new[row, col] = mark
    return new


def is_win(board: np.ndarray, mark: int) -> bool:
    return bool((board.ravel()[features.WINDOWS] == mark).all(axis=1).any())


def status(board: np.ndarray) -> str:
    """'win1', 'win2', 'draw' or 'ongoing'."""
    for mark in (1, 2):
        if is_win(board, mark):
            return f"win{mark}"
    return "draw" if not (board == 0).any() else "ongoing"


@dataclass
class DemoResult:
    col: int
    score: float
    nodes: int
    time_s: float
    depth: int = 0
    root_scores: dict[int, float] = field(default_factory=dict)  # move -> score for the mover


class _OutOfTime(Exception):
    pass


def _evaluate_many(eval_fn, boards: list[np.ndarray], mark: int) -> np.ndarray:
    if not boards:
        return np.empty(0)
    if isinstance(eval_fn, LearnedEval):
        return eval_fn.evaluate_batch(np.stack(boards), mark)
    return np.array([eval_fn(b, mark) for b in boards])


def _negamax(board, mark, depth, alpha, beta, ply, eval_fn, counter, deadline) -> float:
    if deadline is not None and time.perf_counter() > deadline:
        raise _OutOfTime
    counter[0] += 1
    other = 3 - mark
    moves = legal_moves(board)
    if not moves:
        return 0.0
    children = [(c, play(board, c, mark)) for c in moves]
    for _, child in children:  # an immediate win ends the search here
        if is_win(child, mark):
            counter[0] += 1
            return config.WIN_SCORE - (ply + 1)
    if depth == 1:  # last level: score every child in one batch
        counter[0] += len(children)
        open_children = [child for _, child in children if (child == 0).any()]
        values = -_evaluate_many(eval_fn, open_children, other) if open_children else np.array([])
        best = max(values.max(initial=-np.inf), 0.0 if len(open_children) < len(children) else -np.inf)
        return float(best)
    best = -np.inf
    for _, child in children:
        value = -_negamax(child, other, depth - 1, -beta, -alpha, ply + 1, eval_fn, counter, deadline)
        best = max(best, value)
        alpha = max(alpha, value)
        if alpha >= beta:
            break
    return best


def _search_root(board, mark, depth, eval_fn, deadline=None, first=None) -> DemoResult:
    counter = [0]
    root_scores: dict[int, float] = {}
    best_col, best_score = None, -np.inf
    for col in legal_moves(board, first):
        child = play(board, col, mark)
        if is_win(child, mark):
            score = config.WIN_SCORE - 1
        elif not (child == 0).any():
            score = 0.0
        elif depth <= 1:
            score = -float(_evaluate_many(eval_fn, [child], 3 - mark)[0])
        else:
            # full window at the root so every move gets an exact score for the display
            score = -_negamax(child, 3 - mark, depth - 1, -np.inf, np.inf, 1, eval_fn, counter, deadline)
        root_scores[col] = float(score)
        if score > best_score:
            best_col, best_score = col, score
    return DemoResult(best_col, float(best_score), counter[0], 0.0, depth, root_scores)


def best_move(board: np.ndarray, mark: int, depth: int, eval_fn) -> DemoResult:
    """Choose a move for `mark` with a fixed-depth alpha-beta search (negamax form)."""
    t0 = time.perf_counter()
    result = _search_root(board, mark, depth, eval_fn)
    result.time_s = time.perf_counter() - t0
    return result


def best_move_timed(board: np.ndarray, mark: int, time_limit_s: float, eval_fn,
                    max_depth: int = ROWS * COLS) -> DemoResult:
    """Iterative deepening: search depth 1, 2, ... until the time is used up.

    Returns the result of the deepest COMPLETED search (an interrupted one is discarded), with
    `depth` set to that depth and `nodes` summed over all iterations. Depth 1 always completes.
    """
    t0 = time.perf_counter()
    deadline = t0 + time_limit_s
    empties = int((board == 0).sum())
    result = _search_root(board, mark, 1, eval_fn)
    nodes = result.nodes
    for depth in range(2, min(max_depth, empties) + 1):
        if abs(result.score) > DECISIVE:
            break  # a forced win or loss is already proven
        try:
            deeper = _search_root(board, mark, depth, eval_fn, deadline, first=result.col)
        except _OutOfTime:
            break
        nodes += deeper.nodes
        result = deeper
    result.nodes = nodes
    result.time_s = time.perf_counter() - t0
    return result
