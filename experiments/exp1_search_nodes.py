"""E1 (RQ1): how much do alpha-beta and move ordering speed up the search?

Protocol (CLAUDE.md §8):
  * 50 non-terminal positions reached by 6–12 uniformly random moves (seed config.SEED);
  * search depth 1–7 with the same evaluation function (the window heuristic);
  * three searches: minimax (depth 1–5 only: it grows ~7x per ply), alpha-beta with columns in
    natural order 0..6, alpha-beta with centre-out ordering (config.MOVE_ORDER);
  * per search: nodes visited (deterministic) and wall-clock time (machine dependent).

Correctness check while running: for each position and depth, all three searches must return
the same score (alpha-beta never changes the minimax value); the script stops if not.

Outputs:
  results/e1_nodes.csv          one row per (position, method, depth)
  results/e1_summary.csv        mean / median nodes and time per (method, depth), node reduction
  results/figures/f1_search_nodes.png   F1: nodes and time vs depth, log scale

Run:  python experiments/exp1_search_nodes.py              (~2 min)
      python experiments/exp1_search_nodes.py --plot-only  (redraw F1 from the CSV only)
"""

from __future__ import annotations

import argparse
import math

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from c4 import board as B
from c4 import config, plotting
from c4.eval.heuristic import heuristic
from c4.search import alphabeta, minimax

N_POSITIONS = 50
MIN_PLY, MAX_PLY = 6, 12
MAX_DEPTH = 7
MINIMAX_MAX_DEPTH = 5

METHODS = {
    "minimax": lambda b, m, d: minimax(b, m, d, heuristic),
    "alphabeta": lambda b, m, d: alphabeta(b, m, d, heuristic, ordering=False),
    "alphabeta_ordering": lambda b, m, d: alphabeta(b, m, d, heuristic, ordering=True),
}
LABELS = {
    "minimax": "Minimax",
    "alphabeta": "Alpha-beta (columns 0..6)",
    "alphabeta_ordering": "Alpha-beta + centre-out ordering",
}


def random_position(rng: np.random.Generator, plies: int) -> tuple[np.ndarray, int]:
    """Play `plies` random legal moves; start again if somebody wins on the way. Returns (board, mark to move)."""
    while True:
        board, mark = np.zeros((config.ROWS, config.COLS), dtype=np.int8), 1
        for _ in range(plies):
            board = B.play(board, int(rng.choice(B.legal_moves(board))), mark)
            if B.is_win(board, mark):
                break
            mark = B.opponent(mark)
        else:
            return board, mark


def make_positions(n: int, seed: int = config.SEED) -> list[tuple[np.ndarray, int, int]]:
    rng = np.random.default_rng(seed)
    out = []
    for _ in range(n):
        plies = int(rng.integers(MIN_PLY, MAX_PLY + 1))
        board, mark = random_position(rng, plies)
        out.append((board, mark, plies))
    return out


def run(n_positions: int = N_POSITIONS, max_depth: int = MAX_DEPTH, minimax_max_depth: int = MINIMAX_MAX_DEPTH) -> pd.DataFrame:
    rows = []
    for pos_id, (board, mark, plies) in enumerate(make_positions(n_positions)):
        for depth in range(1, max_depth + 1):
            scores = {}
            for method, search in METHODS.items():
                if method == "minimax" and depth > minimax_max_depth:
                    continue
                res = search(board, mark, depth)
                scores[method] = res.score
                rows.append(
                    {
                        "position": pos_id,
                        "ply": plies,
                        "mark": mark,
                        "method": method,
                        "depth": depth,
                        "nodes": res.nodes,
                        "time_s": res.time_s,
                        "col": res.col,
                        "score": res.score,
                    }
                )
            values = list(scores.values())
            if not all(math.isclose(v, values[0], abs_tol=1e-9) for v in values):
                raise AssertionError(f"position {pos_id}, depth {depth}: scores differ {scores}")
        print(f"position {pos_id + 1}/{n_positions} done")
    return pd.DataFrame(rows)


def summarise(df: pd.DataFrame) -> pd.DataFrame:
    s = (
        df.groupby(["method", "depth"])
        .agg(
            positions=("nodes", "size"),
            mean_nodes=("nodes", "mean"),
            median_nodes=("nodes", "median"),
            mean_time_s=("time_s", "mean"),
            median_time_s=("time_s", "median"),
        )
        .reset_index()
    )
    # Node reduction relative to minimax (where minimax was run) and to unordered alpha-beta.
    base_mm = s[s.method == "minimax"].set_index("depth")["mean_nodes"]
    base_ab = s[s.method == "alphabeta"].set_index("depth")["mean_nodes"]
    s["nodes_vs_minimax"] = s.apply(lambda r: r.mean_nodes / base_mm.get(r.depth, np.nan), axis=1)
    s["nodes_vs_alphabeta"] = s.apply(lambda r: r.mean_nodes / base_ab.get(r.depth, np.nan), axis=1)
    order = {m: i for i, m in enumerate(METHODS)}
    return s.sort_values(["method", "depth"], key=lambda c: c.map(order) if c.name == "method" else c).reset_index(drop=True)


def plot(summary: pd.DataFrame) -> None:
    plotting.apply_style()
    fig, (ax_n, ax_t) = plt.subplots(1, 2, figsize=(10, 4))
    for method in METHODS:
        part = summary[summary.method == method]
        ax_n.plot(part.depth, part.mean_nodes, marker="o", label=LABELS[method])
        ax_t.plot(part.depth, part.mean_time_s * 1000, marker="o", label=LABELS[method])
    ax_n.set(yscale="log", xlabel="Search depth (plies)", ylabel="Nodes visited (mean, log scale)", title="Nodes per move")
    ax_t.set(yscale="log", xlabel="Search depth (plies)", ylabel="Time per move in ms (mean, log scale)", title="Time per move")
    for ax in (ax_n, ax_t):
        ax.set_xticks(range(1, int(summary.depth.max()) + 1))
    handles, labels = ax_n.get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=3, bbox_to_anchor=(0.5, -0.1))
    fig.suptitle(f"E1: search efficiency on {summary.positions.max()} random positions (heuristic evaluation)")
    path = plotting.save_figure(fig, "f1_search_nodes.png")
    plt.close(fig)
    print(f"Saved {path}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--positions", type=int, default=N_POSITIONS)
    parser.add_argument("--max-depth", type=int, default=MAX_DEPTH)
    parser.add_argument("--plot-only", action="store_true", help="redraw F1 from results/e1_summary.csv")
    args = parser.parse_args()

    if args.plot_only:
        plot(pd.read_csv(config.RESULTS_DIR / "e1_summary.csv"))
        return

    df = run(args.positions, args.max_depth)
    summary = summarise(df)
    config.RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    df.to_csv(config.RESULTS_DIR / "e1_nodes.csv", index=False)
    summary.to_csv(config.RESULTS_DIR / "e1_summary.csv", index=False)
    print(summary.to_string(index=False))
    plot(summary)


if __name__ == "__main__":
    main()
