"""Figure for the Data section (and slide 5): a real position and its mirror image from the data.

A position and its left-right mirror have the same game-theoretic value, so they must stay on
the same side of every train/test split (mirror groups, data.mirror_group_ids). The two scores
printed under the boards come straight from the dataset: they are close but not identical,
which also shows that the labels are estimates, not exact solver values (CLAUDE.md §12.1).

The pair is chosen reproducibly (SEED) among mirror pairs in the training pool (never the final
test set) with 10-16 pieces on the board and a clearly non-zero score.

Output: results/figures/f_data_mirror_pair.png
Run:    python experiments/fig_mirror_pair.py      (~1 min)
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))  # run without installing

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Circle, Rectangle

from c4 import config, data

COLORS = {0: "white", 1: "#d62728", 2: "#f2c80f"}  # empty, first player (red), second (yellow)


def draw_board(ax, board: np.ndarray, title: str) -> None:
    rows, cols = board.shape
    ax.add_patch(Rectangle((0, 0), cols, rows, color="#1f5fa8"))
    for r in range(rows):
        for c in range(cols):
            ax.add_patch(Circle((c + 0.5, rows - r - 0.5), 0.38, color=COLORS[int(board[r, c])], ec="#123a66"))
    ax.set_xlim(-0.1, cols + 0.1)
    ax.set_ylim(-0.1, rows + 0.1)
    ax.set_aspect("equal")
    ax.set_xticks(np.arange(cols) + 0.5, [str(c) for c in range(cols)], fontsize=8)
    ax.set_yticks([])
    for side in ("top", "right", "left", "bottom"):
        ax.spines[side].set_visible(False)
    ax.set_title(title, fontsize=10)


def pick_pair(seed: int) -> tuple[np.ndarray, np.ndarray, float, float]:
    ps = data.load_evaluated()
    groups = data.mirror_group_ids(ps.boards)
    pool, _ = data.final_split(groups)
    in_pool = np.zeros(len(groups), bool)
    in_pool[pool] = True
    sizes = np.bincount(groups)
    plies = (ps.boards != 0).reshape(len(ps.boards), -1).sum(axis=1)
    ok = in_pool & (sizes[groups] == 2) & (plies >= 10) & (plies <= 16) & (np.abs(ps.score) > 0.3) & (np.abs(ps.score) < 0.9)
    rows = np.flatnonzero(ok)
    order = np.argsort(groups[rows], kind="stable")
    rows = rows[order]
    g = groups[rows]
    starts = np.flatnonzero(np.r_[True, g[1:] != g[:-1]])
    complete = starts[(starts + 1 < len(rows))]
    complete = complete[g[complete] == g[complete + 1]]  # both members passed the filter
    rng = np.random.default_rng(seed)
    k = rng.choice(complete)
    a, b = rows[k], rows[k + 1]
    return ps.boards[a], ps.boards[b], float(ps.score[a]), float(ps.score[b])


def main() -> None:
    board, mirror, s1, s2 = pick_pair(config.SEED)
    assert np.array_equal(board[:, ::-1], mirror)
    fig, axes = plt.subplots(1, 2, figsize=(8, 3.6))
    draw_board(axes[0], board, f"position A\nscore in the data: {s1:+.3f}")
    draw_board(axes[1], mirror, f"position B = mirror image of A\nscore in the data: {s2:+.3f}")
    fig.suptitle("A mirror pair from the 10M evaluated set: same value, so always in the same split",
                 fontsize=10)
    fig.text(0.5, 0.01, "red = first player, yellow = second player; scores are from the first player's view",
             ha="center", fontsize=8, color="#555555")
    fig.tight_layout(rect=(0, 0.07, 1, 0.95))
    path = config.FIGURES_DIR / "f_data_mirror_pair.png"
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=config.FIGURE_DPI)
    plt.close(fig)
    print(f"scores {s1:+.4f} / {s2:+.4f} (difference {abs(s1 - s2):.4f}) -> {path}")


if __name__ == "__main__":
    main()
