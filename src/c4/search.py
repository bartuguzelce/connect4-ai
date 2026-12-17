"""Adversarial search: minimax, alpha-beta with move ordering, iterative deepening (CLAUDE.md §6.3).

The search engine is FIXED; only the evaluation function changes between agents. Any
``eval_fn(board, mark) -> float in [-1, 1]`` can be plugged in (heuristic, fuzzy, learned).

eval_fn calling rule — (a) minimax style (decided 17 Dec, CLAUDE.md §6.3)
------------------------------------------------------------------------
  * At a depth-limit leaf the engine calls ``eval_fn(board, root_mark)``: ``mark`` is ALWAYS the
    player who is searching for a move (the root player), whoever is to move at that leaf.
  * All scores are therefore from the root player's point of view. Nodes where the root player
    is to move are MAX nodes, nodes where the opponent is to move are MIN nodes.
  * There is no sign flipping (no negamax), so an evaluator does NOT have to be zero-sum
    (``f(b, 1) == -f(b, 2)`` is not required; the window heuristic is not zero-sum).
  * eval_fn is only called on NON-terminal leaves. Wins, losses and draws are scored here:
    win ``+WIN_SCORE - ply``, loss ``-WIN_SCORE + ply``, draw ``0``, where ``ply`` is the number
    of moves played since the root (1 = the root player's move). Faster wins / slower losses
    therefore score better.

Node counting (needed for experiment E1)
----------------------------------------
``nodes`` = number of positions visited, the root included: every position reached by a move
counts once, whether it is a terminal position, a depth-limit leaf or an inner node. Minimax
on the empty board at depth 2 visits 1 + 7 + 49 = 57 nodes.

Implementation notes
--------------------
  * The search works on its own copy of the board and makes / unmakes moves in place (no new
    array per node). ``heights[c]`` is the row where the next piece in column ``c`` lands.
  * After a move only the lines of four through the new piece are checked (``board.is_win_at``).
  * Move ordering: centre-out ``config.MOVE_ORDER`` = (3, 2, 4, 1, 5, 0, 6). Central columns
    take part in more lines of four, so good moves are tried first and alpha-beta cuts more.
    Without ordering, columns are tried left to right (0..6), the same order as minimax.
"""

from __future__ import annotations

import math
import time
from dataclasses import dataclass
from typing import Callable

import numpy as np

from c4 import config
from c4.board import is_win_at, legal_moves

ROWS, COLS = config.ROWS, config.COLS
N_CELLS = ROWS * COLS
WIN_SCORE = config.WIN_SCORE
MOVE_ORDER: tuple[int, ...] = tuple(config.MOVE_ORDER)
NATURAL_ORDER: tuple[int, ...] = tuple(range(COLS))
# Any |score| at least this large is a proven win or loss (eval_fn values are within [-1, 1]).
PROVEN_SCORE = WIN_SCORE - N_CELLS

EvalFn = Callable[[np.ndarray, int], float]


@dataclass
class SearchResult:
    col: int  # best move (column 0..6)
    score: float  # value of that move for the root player
    nodes: int  # positions visited (E1)
    depth: int  # search depth in plies (for iterative deepening: last COMPLETED depth)
    time_s: float  # wall-clock time of the whole search


class _Timeout(Exception):
    """Raised inside the search when the iterative-deepening deadline has passed."""


class _Searcher:
    """One search from one root position. Holds the mutable board copy and the node counter."""

    def __init__(self, board: np.ndarray, root_mark: int, eval_fn: EvalFn, deadline: float | None = None):
        self.flat = np.array(board, dtype=np.int8).ravel()  # private copy, flat (42,)
        self.view = self.flat.reshape(ROWS, COLS)  # (6, 7) view of the same memory, given to eval_fn
        # Row where the next piece in each column lands; -1 if the column is full.
        self.heights = [int(np.flatnonzero(self.view[:, c] == 0)[-1]) if self.view[0, c] == 0 else -1 for c in range(COLS)]
        self.n_pieces = int(np.count_nonzero(self.flat))
        self.root_mark = root_mark
        self.eval_fn = eval_fn
        self.deadline = deadline
        self.nodes = 0

    # --- one child: make the move, score it, unmake it ------------------------------
    def _child_value(self, col: int, mark: int, depth: int, ply: int, alpha: float, beta: float, prune: bool, order) -> float:
        """Value (root player's view) of `mark` playing `col` at distance `ply` from the root."""
        row = self.heights[col]
        cell = row * COLS + col
        self.flat[cell] = mark
        self.heights[col] = row - 1
        self.n_pieces += 1
        try:
            if is_win_at(self.flat, cell, mark):  # terminal: the mover has just won
                self.nodes += 1
                return float(WIN_SCORE - ply) if mark == self.root_mark else float(-WIN_SCORE + ply)
            if self.n_pieces == N_CELLS:  # terminal: board full, nobody won
                self.nodes += 1
                return 0.0
            return self._node(3 - mark, depth - 1, ply, alpha, beta, prune, order)
        finally:
            self.flat[cell] = 0  # unmake (also when a _Timeout passes through)
            self.heights[col] = row
            self.n_pieces -= 1

    # --- a non-terminal position with `mark` to move -----------------------------
    def _node(self, mark: int, depth: int, ply: int, alpha: float, beta: float, prune: bool, order) -> float:
        self.nodes += 1
        if self.deadline is not None and time.perf_counter() > self.deadline:
            raise _Timeout
        if depth == 0:
            return float(self.eval_fn(self.view, self.root_mark))  # rule (a): always the root mark

        maximizing = mark == self.root_mark
        best = -math.inf if maximizing else math.inf
        for col in order:
            if self.heights[col] < 0:
                continue
            value = self._child_value(col, mark, depth, ply + 1, alpha, beta, prune, order)
            if maximizing:
                if value > best:
                    best = value
                if prune:
                    alpha = max(alpha, best)
            else:
                if value < best:
                    best = value
                if prune:
                    beta = min(beta, best)
            if prune and alpha >= beta:
                break  # cutoff: the other player will never allow this position
        return best

    # --- the root: like a MAX node, but remembers which column was best ------------
    def root(self, depth: int, prune: bool, order, root_order=None) -> tuple[int, float]:
        self.nodes += 1
        alpha, beta = -math.inf, math.inf
        best_col, best = -1, -math.inf
        for col in root_order or order:
            if self.heights[col] < 0:
                continue
            value = self._child_value(col, self.root_mark, depth, 1, alpha, beta, prune, order)
            if value > best:  # strict: on ties the first column in the order is kept
                best_col, best = col, value
            if prune:
                alpha = max(alpha, best)
        return best_col, best


def _check_root(board: np.ndarray, depth: int | None = None) -> None:
    if not legal_moves(board):
        raise ValueError("no legal move: the board is full")
    if depth is not None and depth < 1:
        raise ValueError("depth must be at least 1")


def minimax(board: np.ndarray, mark: int, depth: int, eval_fn: EvalFn) -> SearchResult:
    """Plain depth-limited minimax: visits the whole tree up to `depth` plies (columns 0..6)."""
    _check_root(board, depth)
    t0 = time.perf_counter()
    s = _Searcher(board, mark, eval_fn)
    col, score = s.root(depth, prune=False, order=NATURAL_ORDER)
    return SearchResult(col, score, s.nodes, depth, time.perf_counter() - t0)


def alphabeta(board: np.ndarray, mark: int, depth: int, eval_fn: EvalFn, ordering: bool = True) -> SearchResult:
    """Minimax with alpha-beta pruning: same score as minimax, fewer nodes.

    ordering=True tries columns centre-out (config.MOVE_ORDER); False tries them 0..6.
    """
    _check_root(board, depth)
    t0 = time.perf_counter()
    s = _Searcher(board, mark, eval_fn)
    col, score = s.root(depth, prune=True, order=MOVE_ORDER if ordering else NATURAL_ORDER)
    return SearchResult(col, score, s.nodes, depth, time.perf_counter() - t0)


def iterative_deepening(
    board: np.ndarray, mark: int, eval_fn: EvalFn, time_limit_s: float, max_depth: int = 42
) -> SearchResult:
    """Alpha-beta at depth 1, 2, 3, … until the time limit; returns the deepest COMPLETED search.

      * Depth 1 always completes (even with time_limit_s = 0), so a legal move is always returned.
      * A depth that is interrupted by the deadline is thrown away (its result is incomplete).
      * The best move of the previous depth is searched first at the root (better cutoffs).
      * Stops early when the result is a proven win/loss or no empty cells are left to search.
      * ``nodes`` counts all iterations, the interrupted one included; ``time_s`` is the total time.
    """
    _check_root(board)
    t0 = time.perf_counter()
    deadline = t0 + time_limit_s
    max_depth = min(max_depth, N_CELLS - int(np.count_nonzero(board)))

    total_nodes, best_col, best_score, done_depth = 0, -1, 0.0, 0
    root_order = MOVE_ORDER
    for depth in range(1, max_depth + 1):
        s = _Searcher(board, mark, eval_fn, deadline=None if depth == 1 else deadline)
        try:
            col, score = s.root(depth, prune=True, order=MOVE_ORDER, root_order=root_order)
        except _Timeout:
            total_nodes += s.nodes
            break
        total_nodes += s.nodes
        best_col, best_score, done_depth = col, score, depth
        if abs(score) >= PROVEN_SCORE or time.perf_counter() >= deadline:
            break
        root_order = (col,) + tuple(c for c in MOVE_ORDER if c != col)

    return SearchResult(best_col, best_score, total_nodes, done_depth, time.perf_counter() - t0)
