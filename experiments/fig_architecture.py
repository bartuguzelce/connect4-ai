"""Architecture diagram for the report (Section 6): modules and the eval_fn interface.

Run:  python experiments/fig_architecture.py  ->  results/figures/f_architecture.png
"""

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

from c4 import plotting

NAVY, LIGHT, YELLOW, RED, GREY = "#16325C", "#EEF2F7", "#F2B705", "#D62839", "#5C6B7A"


def box(ax, x, y, w, h, title, sub, fill, color):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0,rounding_size=0.12", fc=fill, ec="none"))
    ax.text(x + w / 2, y + h * 0.7, title, ha="center", va="center", fontsize=10.5, fontweight="bold", color=color)
    ax.text(x + w / 2, y + h * 0.32, sub, ha="center", va="center", fontsize=8.5, color=color, linespacing=1.2)


def arrow(ax, start, end):
    ax.add_patch(FancyArrowPatch(start, end, arrowstyle="-|>", mutation_scale=12, color=GREY, lw=1.3))


def main() -> None:
    plotting.apply_style()
    fig, ax = plt.subplots(figsize=(12, 4.8))
    ax.set_xlim(0, 10)
    ax.set_ylim(0, 4.2)
    ax.axis("off")

    box(ax, 0.1, 2.6, 1.9, 1.0, "Game loop", "Kaggle ConnectX or\ntournament (E5, E6)", LIGHT, "black")
    box(ax, 2.4, 2.6, 1.9, 1.0, "agents.py", "make_agent(eval_fn,\ndepth or time limit)", NAVY, "white")
    box(ax, 4.7, 2.6, 2.1, 1.0, "search.py", "minimax, alpha-beta,\nordering, iterative deepening", NAVY, "white")
    box(ax, 4.7, 1.1, 2.1, 0.9, "board.py", "rules, mirror,\ncanonical key", LIGHT, "black")
    arrow(ax, (2.0, 3.1), (2.4, 3.1))
    arrow(ax, (4.3, 3.1), (4.7, 3.1))
    arrow(ax, (5.75, 2.6), (5.75, 2.0))

    ax.text(8.45, 4.05, "eval_fn(board, mark) -> [-1, 1]", ha="center", va="center", fontsize=10, fontweight="bold", color=RED)
    box(ax, 7.3, 3.05, 2.3, 0.8, "heuristic.py", "window scoring", YELLOW, "black")
    box(ax, 7.3, 2.1, 2.3, 0.8, "fuzzy.py", "Mamdani, Sugeno", YELLOW, "black")
    box(ax, 7.3, 1.15, 2.3, 0.8, "learned.py", "NB, LR, HGB, MLP", RED, "white")
    for y in (3.45, 2.5, 1.55):
        arrow(ax, (6.8, 3.1), (7.3, y))

    box(ax, 7.3, 0.0, 2.3, 0.8, "data.py, features.py", "10M positions\n-> 50 features", LIGHT, "black")
    arrow(ax, (8.45, 0.8), (8.45, 1.15))

    ax.text(0.1, 0.55, "Fixed: the search engine.\nSwapped: the evaluation function at the leaves.", fontsize=10, va="center", color="black")

    path = plotting.save_figure(fig, "f_architecture.png")
    plt.close(fig)
    print(f"Saved {path}")


if __name__ == "__main__":
    main()
