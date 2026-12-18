"""Play complete Connect Four games with Kaggle-compatible agents."""

from __future__ import annotations

from dataclasses import dataclass
from operator import index
from time import perf_counter

import numpy as np

from c4 import board, config
from c4.agents import Agent


@dataclass(frozen=True)
class MoveResult:
    """An agent move after the opening and its timing measurements."""

    ply: int
    mark: int
    col: int
    move_ms: float
    search_ms: float | None
    depth: int | None
    nodes: int | None


@dataclass(frozen=True)
class GameResult:
    """Completed game, with winner 0 for a draw."""

    winner: int
    moves: tuple[MoveResult, ...]


def play_game(first: Agent, second: Agent, opening: tuple[int, int]) -> GameResult:
    """Play a game after two forced opening columns, with first playing mark 1."""
    first_column, second_column = opening
    position = np.zeros((config.ROWS, config.COLS), dtype=np.int8)
    position = board.play(position, first_column, 1)
    position = board.play(position, second_column, 2)

    agents = (first, second)
    settings = {"rows": config.ROWS, "columns": config.COLS, "inarow": config.INAROW}
    moves: list[MoveResult] = []
    mark = 1

    while True:
        agent = agents[mark - 1]
        observation = {"board": position.ravel().tolist(), "mark": mark}
        start = perf_counter()
        col = index(agent(observation, settings))
        move_ms = (perf_counter() - start) * 1000
        ply = len(moves) + 3
        if col not in board.legal_moves(position):
            raise ValueError(f"Player {mark} chose illegal column {col} at ply {ply}")

        search = getattr(agent, "last_result", None)
        moves.append(
            MoveResult(
                ply=ply,
                mark=mark,
                col=col,
                move_ms=move_ms,
                search_ms=search.time_s * 1000 if search is not None else None,
                depth=search.depth if search is not None else None,
                nodes=search.nodes if search is not None else None,
            )
        )
        position = board.play(position, col, mark)
        if board.is_win(position, mark):
            return GameResult(winner=mark, moves=tuple(moves))
        if board.is_full(position):
            return GameResult(winner=0, moves=tuple(moves))
        mark = board.opponent(mark)
