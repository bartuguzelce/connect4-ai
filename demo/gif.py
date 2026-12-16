"""Turn a demo game (a list of moves) into an animated GIF for the slides (CLAUDE.md §9.2).

One frame per move plus a few frames on the final position; the four winning discs are
outlined. Uses matplotlib with its Pillow writer (Pillow comes with matplotlib).
"""

from __future__ import annotations

from datetime import datetime
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.animation import FuncAnimation, PillowWriter
from matplotlib.patches import Circle, Rectangle

from c4 import config, features

COLORS = {0: "#f8f6f1", 1: "#d62728", 2: "#f2c80f"}
OUT_DIR = config.ROOT_DIR / "slides"


def _winning_cells(board: np.ndarray) -> set[tuple[int, int]]:
    flat = board.ravel()
    for window in features.WINDOWS:
        values = flat[window]
        if values[0] != 0 and (values == values[0]).all():
            return {(int(i) // config.COLS, int(i) % config.COLS) for i in window}
    return set()


def save_game_gif(moves: list[dict], labels: dict[str, str], seconds_per_move: float = 0.7) -> Path:
    """moves: [{"col": c, "mark": 1 or 2}, ...] from the empty board. Returns the GIF path."""
    boards = [np.zeros((config.ROWS, config.COLS), dtype=np.int8)]
    for m in moves:
        b = boards[-1].copy()
        col = int(m["col"])
        row = int(np.max(np.flatnonzero(b[:, col] == 0)))
        b[row, col] = int(m["mark"])
        boards.append(b)
    frames = list(range(len(boards))) + [len(boards) - 1] * 3  # hold the final position

    fig, ax = plt.subplots(figsize=(5.2, 5.0))
    fig.subplots_adjust(left=0.02, right=0.98, bottom=0.04, top=0.86)

    def draw(i: int) -> None:
        ax.clear()
        board = boards[i]
        win = _winning_cells(board) if i == len(boards) - 1 else set()
        ax.add_patch(Rectangle((0, 0), config.COLS, config.ROWS, color="#1f5fa8"))
        for r in range(config.ROWS):
            for c in range(config.COLS):
                ax.add_patch(Circle((c + 0.5, config.ROWS - r - 0.5), 0.4, color=COLORS[int(board[r, c])],
                                    ec="white" if (r, c) in win else "#123a66", lw=4 if (r, c) in win else 1))
        ax.set_xlim(-0.05, config.COLS + 0.05)
        ax.set_ylim(-0.05, config.ROWS + 0.05)
        ax.set_aspect("equal")
        ax.axis("off")
        title = f"Red: {labels.get('1', '?')}   vs   Yellow: {labels.get('2', '?')}"
        if i == 0:
            sub = "start"
        else:
            m = moves[i - 1]
            sub = f"move {i}: {'Red' if int(m['mark']) == 1 else 'Yellow'} plays column {m['col']}"
            if win:
                sub += f"  —  {'Red' if board[next(iter(win))] == 1 else 'Yellow'} wins"
        fig.suptitle(f"{title}\n{sub}", fontsize=10)

    anim = FuncAnimation(fig, draw, frames=frames)
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    path = OUT_DIR / f"demo_game_{datetime.now():%Y%m%d_%H%M%S}.gif"
    anim.save(path, writer=PillowWriter(fps=1 / seconds_per_move))
    plt.close(fig)
    return path
