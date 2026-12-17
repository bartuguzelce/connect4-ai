"""Kaggle-compatible agents (CLAUDE.md §6.4): ``agent(obs, config) -> int``.

    from c4.agents import make_agent, random_agent
    from c4.eval.heuristic import heuristic

    fixed_depth = make_agent(heuristic, depth=4)            # E5 "equal depth" run
    timed       = make_agent(heuristic, time_limit_s=1.0)   # E5 "equal time" run
    kaggle      = make_agent(heuristic)                     # thinks for config.actTimeout minus a margin

``obs`` and ``config`` may be Kaggle ``Struct`` objects or plain dicts. ``obs.board`` is the
42-cell list (row 0 on top), ``obs.mark`` the player to move.

Modes of make_agent:
  * ``depth`` only: fixed-depth alpha-beta; the clock is ignored (experiments compare equal depth).
  * otherwise: iterative deepening for ``min(time_limit_s, actTimeout - margin)`` seconds, up to
    ``depth`` plies if a depth is also given. With neither limit nor actTimeout: DEFAULT_TIME_S.

Every search agent keeps the SearchResult of its last move in ``agent.last_result``
(col, score, nodes, depth, time_s) so a tournament can record reached depth and time (E6).
"""

from __future__ import annotations

import random
from typing import Any, Callable

from c4 import config as c4config
from c4.board import from_kaggle
from c4.search import EvalFn, alphabeta, iterative_deepening

# Safety margin below Kaggle's per-move limit (actTimeout): a quarter of it, at least 0.1 s.
# Covers Python overhead, garbage collection and the time Kaggle itself needs around the call.
SAFETY_FRACTION = 0.25
MIN_SAFETY_S = 0.1
DEFAULT_TIME_S = 1.0

Agent = Callable[[Any, Any], int]


def _get(obj: Any, key: str, default: Any = None) -> Any:
    """Read a field from a Kaggle Struct (a dict subclass), a plain dict or any object."""
    if obj is None:
        return default
    if isinstance(obj, dict):
        return obj.get(key, default)
    return getattr(obj, key, default)


def time_budget(config: Any, time_limit_s: float | None) -> float:
    """Seconds the agent may think: the own limit, capped by actTimeout minus the safety margin."""
    limits = []
    if time_limit_s is not None:
        limits.append(float(time_limit_s))
    act = _get(config, "actTimeout")
    if act:
        act = float(act)
        limits.append(max(0.0, act - max(MIN_SAFETY_S, SAFETY_FRACTION * act)))
    return min(limits) if limits else DEFAULT_TIME_S


def make_agent(eval_fn: EvalFn, depth: int | None = None, time_limit_s: float | None = None) -> Agent:
    """Alpha-beta agent using `eval_fn` at the leaves (see the module docstring for the modes)."""

    def agent(obs: Any, config: Any) -> int:
        board = from_kaggle(_get(obs, "board"))
        mark = int(_get(obs, "mark"))
        if depth is not None and time_limit_s is None:
            result = alphabeta(board, mark, depth, eval_fn)
        else:
            result = iterative_deepening(
                board, mark, eval_fn, time_limit_s=time_budget(config, time_limit_s), max_depth=depth or 42
            )
        agent.last_result = result
        return int(result.col)

    agent.last_result = None  # SearchResult of the last move, set on every call
    agent.eval_fn = eval_fn
    return agent


def random_agent(obs: Any, config: Any) -> int:
    """Uniformly random legal move (baseline). Uses Python's `random` module: seed it for repeatable games."""
    columns = int(_get(config, "columns", c4config.COLS))
    board = _get(obs, "board")
    return random.choice([c for c in range(columns) if board[c] == 0])
