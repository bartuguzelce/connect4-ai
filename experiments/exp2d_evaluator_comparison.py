"""E2d: all evaluation functions on one yardstick, before the tournament (RQ3, RQ4).

The tournament (E5) measures playing strength. This experiment measures, for every evaluator
the search engine can use, the two ingredients of that strength separately:

  * ranking quality: ROC-AUC on the final test set (214,876 positions, data.final_split),
    each position evaluated for the side to move, against the binary label of the data
    (win = score > 0). The heuristic and fuzzy evaluators were not built to predict these
    labels, so their AUC measures how well their scores ORDER positions like the data does.
  * cost: median time of one call on one thread (300 random legal positions), the price
    alpha-beta pays at every leaf.

Also recorded: the share of positions scored (numerically) 0 (ties the search cannot break), mirror
consistency (a position and its mirror image have the same value) and the value each evaluator
gives to the seven possible first moves. Known theory (Allis, 1988): the first player wins with
perfect play only by starting in the centre column; the two columns next to it lead to a draw,
the others to a loss.

Evaluators: heuristic, fuzzy Mamdani and Sugeno (src/c4/eval/), and the four final learned
models with mirror averaging (LearnedEval default), plus the MLP without it for comparison.

Outputs:
  results/e2d_evaluators.csv   one row per evaluator
  results/e2d_opening.csv      value for player 1 after each first move, per evaluator
  results/figures/f2d_evaluators.png, results/figures/f2d_opening.png (drafts)

Run:  python experiments/exp2d_evaluator_comparison.py      (~2 min; needs the final models)
"""

from __future__ import annotations

import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))  # run without installing

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

from c4 import config, data, plotting
from c4.eval.fuzzy import mamdani, sugeno
from c4.eval.heuristic import heuristic
from c4.eval.learned import LearnedEval

LEARNED = ["naive_bayes", "logistic_regression", "hist_gradient_boosting", "mlp"]
NICE = {"heuristic": "Heuristic", "mamdani": "Fuzzy Mamdani", "sugeno": "Fuzzy Sugeno",
        "naive_bayes": "Naive Bayes", "logistic_regression": "Logistic Regression",
        "hist_gradient_boosting": "Hist. Gradient Boosting", "mlp": "MLP",
        "mlp_no_mirror_average": "MLP (no mirror average)"}
FAMILY = {"heuristic": "hand-crafted", "mamdani": "fuzzy", "sugeno": "fuzzy"}
N_TIMING = 300


def evaluators() -> dict:
    out = {"heuristic": heuristic, "mamdani": mamdani, "sugeno": sugeno}
    for name in LEARNED:
        out[name] = LearnedEval(config.MODELS_DIR / f"final_{name}.joblib")
    out["mlp_no_mirror_average"] = LearnedEval(config.MODELS_DIR / "final_mlp.joblib", mirror_average=False)
    return out


def score_all(f, boards: np.ndarray, marks: np.ndarray) -> np.ndarray:
    if isinstance(f, LearnedEval):
        return f.evaluate_batch(boards, marks)
    return np.array([f(b, int(m)) for b, m in zip(boards, marks)])


def random_positions(n: int, seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    out = []
    for _ in range(n):
        b = np.zeros((6, 7), dtype=np.int8)
        player = 1
        for _ in range(rng.integers(4, 30)):
            col = rng.choice([c for c in range(7) if b[0, c] == 0])
            b[max(r for r in range(6) if b[r, col] == 0), col] = player
            player = 3 - player
        out.append(b)
    return np.stack(out)


def call_time_us(f, boards: np.ndarray) -> float:
    for b in boards[:20]:
        f(b, 1)  # warm-up
    times = []
    for b in boards:
        t = time.perf_counter()
        f(b, 1)
        times.append(time.perf_counter() - t)
    return float(np.median(times) * 1e6)


def opening_values(f) -> list[float]:
    """Value for player 1 right after player 1 drops its first piece in column c."""
    values = []
    for c in range(7):
        b = np.zeros((6, 7), dtype=np.int8)
        b[5, c] = 1
        values.append(float(f(b, 1)))
    return values


def draw_scatter(table: pd.DataFrame, path: Path) -> None:
    """Colour = the evaluator (same colour as in every other figure); marker shape = its family."""
    plotting.apply_style()
    markers = {"hand-crafted": "s", "fuzzy": "^", "learned": "o"}
    fig, ax = plt.subplots(figsize=(7.5, 4.6))
    for _, r in table.iterrows():
        raw = r.evaluator == "mlp_no_mirror_average"
        c = plotting.color("mlp" if raw else r.evaluator)
        ax.scatter(r.call_us, r.roc_auc, s=70, marker=markers[r.family], zorder=3,
                   facecolors="none" if raw else c, edgecolors=c, linewidths=1.8 if raw else 1.2)
        # Labels go right of the point, except where two points sit close together.
        offset, ha = {"mlp_no_mirror_average": ((-7, -11), "right"), "sugeno": ((-8, -3), "right")}.get(
            r.evaluator, ((7, -3), "left"))
        ax.annotate(NICE[r.evaluator], (r.call_us, r.roc_auc), textcoords="offset points",
                    xytext=offset, ha=ha, fontsize=8)
    for fam, m in markers.items():
        ax.scatter([], [], marker=m, color="#555555", label=fam)
    ax.set_xscale("log")
    ax.set_xlim(left=table["call_us"].min() / 2)  # room for the label left of the fuzzy points
    ax.set_xlabel("time of one evaluation (µs, log scale)")
    ax.set_ylabel("ROC-AUC on the final test set")
    ax.set_title("Every evaluator on one yardstick: ranking quality vs. cost", fontsize=11)
    ax.legend(fontsize=8, loc="lower right", title="family", title_fontsize=8)
    fig.tight_layout()
    plotting.save_figure(fig, path.name)


def draw_opening(opening: pd.DataFrame, path: Path) -> None:
    plotting.apply_style()
    pivot = opening.pivot(index="evaluator", columns="first_move_column", values="value_for_player1")
    pivot = pivot.reindex([e for e in NICE if e in pivot.index])
    fig, ax = plt.subplots(figsize=(7.5, 4.2))
    ax.grid(False)
    im = ax.imshow(pivot.to_numpy(), cmap="RdBu", vmin=-1, vmax=1, aspect="auto")  # diverging, white at 0
    for i in range(pivot.shape[0]):
        for j in range(pivot.shape[1]):
            v = pivot.iat[i, j]
            ax.text(j, i, f"{v:+.2f}", ha="center", va="center", fontsize=7,
                    color="white" if abs(v) > 0.6 else "black")
    ax.set_xticks(range(7), [f"col {c}" for c in range(7)], fontsize=8)
    ax.set_yticks(range(pivot.shape[0]), [NICE[e] for e in pivot.index], fontsize=8)
    for side in ("top", "right", "left", "bottom"):
        ax.spines[side].set_visible(False)
    ax.set_title("Value for player 1 after its first move (theory: centre wins, cols 2/4 draw)", fontsize=10)
    fig.colorbar(im, ax=ax, fraction=0.03)
    fig.tight_layout()
    plotting.save_figure(fig, path.name)


def main() -> None:
    t0 = time.perf_counter()
    ps = data.load_evaluated()
    groups = data.mirror_group_ids(ps.boards)
    _, test = data.final_split(groups)
    boards = ps.boards[test]
    movers = data.side_to_move(boards)
    y = data.binary_target(data.score_for_mark(ps.score[test], movers))
    mirrored = np.ascontiguousarray(boards[:, :, ::-1])
    asym = ~(boards == mirrored).all(axis=(1, 2))
    del ps
    print(f"test set: {len(test):,} positions ({time.perf_counter() - t0:.0f} s)", flush=True)

    timing_boards = random_positions(N_TIMING, config.SEED)
    rows, opening_rows = [], []
    for name, f in evaluators().items():
        v = score_all(f, boards, movers)
        vm = score_all(f, mirrored[asym], movers[asym])
        rows.append({
            "evaluator": name,
            "family": FAMILY.get(name, "learned"),
            "roc_auc": roc_auc_score(y, v),
            "accuracy_sign": float(np.mean((v > 0) == (y == 1))),
            "zero_share": float(np.mean(np.abs(v) < 1e-9)),  # |v| < 1e-9: Mamdani returns ~1e-17, not 0
            "mirror_mean_abs_diff": float(np.mean(np.abs(v[asym] - vm))),
            "mirror_sign_disagreement": float(np.mean(np.sign(v[asym]) != np.sign(vm))),
            "call_us": call_time_us(f, timing_boards),
            "n_test": len(y),
        })
        empty_value = float(f(np.zeros((6, 7), dtype=np.int8), 1))
        for c, val in enumerate(opening_values(f)):
            opening_rows.append({"evaluator": name, "first_move_column": c,
                                 "value_for_player1": val, "empty_board_value_for_player1": empty_value})
        r = rows[-1]
        print(f"{name:24s} auc {r['roc_auc']:.4f}  zero {r['zero_share']:6.1%}  "
              f"mirror-diff {r['mirror_mean_abs_diff']:.4f}  call {r['call_us']:7.1f} us  "
              f"({time.perf_counter() - t0:.0f} s)", flush=True)

    table = pd.DataFrame(rows)
    opening = pd.DataFrame(opening_rows)
    table.to_csv(config.RESULTS_DIR / "e2d_evaluators.csv", index=False)
    opening.to_csv(config.RESULTS_DIR / "e2d_opening.csv", index=False)
    draw_scatter(table, config.FIGURES_DIR / "f2d_evaluators.png")
    draw_opening(opening, config.FIGURES_DIR / "f2d_opening.png")
    print(f"done in {(time.perf_counter() - t0) / 60:.1f} min")


if __name__ == "__main__":
    main()
