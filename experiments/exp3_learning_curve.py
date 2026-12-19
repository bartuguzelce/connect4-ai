"""E3 (RQ2): does more data help, and for which model?

Protocol (CLAUDE.md §8):
  1. All 9M non-terminal positions; features and binary target as in E2.
  2. One fixed test set of 200k MIRROR GROUPS (= 214,876 positions, because some groups are
     mirror pairs), used for every size: data.final_split, the project's single test set.
  3. Nested training sizes 1k, 10k, 100k, 1M and the whole remaining pool (~8.8M),
     drawn from the positions not in the test set. Sizes <= 100k are repeated with 3 seeds
     because small samples vary a lot.
  4. Three models with the hyperparameters E2 selected on 1M (kept fixed on purpose, so the
     curve shows the effect of data alone): logistic regression (simple, high bias),
     histogram gradient boosting (trees), MLP (most flexible; early stopping on a
     mirror-grouped validation split, c4.mlp).
  5. For each run: ROC-AUC and accuracy on the training data (max. 200k rows) and on the
     test set. The gap between them is the bias-variance picture of W7.

Outputs:
  results/e3_learning_curve.csv          one row per (model, size, seed)
  results/figures/f3_learning_curve.png  draft figure (final style comes from plotting.py)

Run:  python experiments/exp3_learning_curve.py           (~20-30 min)
      python experiments/exp3_learning_curve.py --quick   (small smoke test)
      python experiments/exp3_learning_curve.py --models mlp   (re-run one model; other rows kept)
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))  # run without installing

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, roc_auc_score
from sklearn.model_selection import GroupShuffleSplit
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from c4 import config, data, features, plotting
from c4.mlp import GroupedEarlyStoppingMLP

TEST_SIZE = data.FINAL_TEST_GROUPS  # mirror GROUPS in the test set (214,876 positions)
MLP_SIZES = (512, 256, 128, 64)  # E2's choice on 1M (14 Dec re-run on the pool, CLAUDE.md §12)
TRAIN_EVAL_CAP = 200_000  # training scores are computed on at most this many rows
SMALL_SIZE_SEEDS = 3


def make_model(name: str, seed: int):
    """Hyperparameters = E2's choice on 1M positions (results/e2_models.csv)."""
    if name == "logistic_regression":
        return make_pipeline(StandardScaler(), LogisticRegression(C=10.0, max_iter=3000))
    if name == "hist_gradient_boosting":
        return HistGradientBoostingClassifier(
            max_iter=500, learning_rate=0.1, max_leaf_nodes=63, random_state=seed
        )
    if name == "mlp":
        return GroupedEarlyStoppingMLP(hidden_layer_sizes=MLP_SIZES, alpha=1e-4, max_iter=200,
                                       random_state=seed)
    raise ValueError(name)


def scores(model, X: np.ndarray, y: np.ndarray) -> tuple[float, float]:
    p = model.predict_proba(X)[:, 1]
    return roc_auc_score(y, p), accuracy_score(y, (p >= 0.5).astype(np.int8))


def draw(table: pd.DataFrame, path: Path) -> None:
    """F3: test ROC-AUC (solid, error bar = SD over repeats) and training ROC-AUC (dashed) vs training size."""
    plotting.apply_style()
    agg = table.groupby(["model", "n_train"]).agg(
        test=("test_roc_auc", "mean"), test_sd=("test_roc_auc", "std"), train=("train_roc_auc", "mean")
    ).reset_index()
    fig, ax = plt.subplots(figsize=(7, 4.2))
    for name, g in agg.groupby("model"):
        c = plotting.color(name)
        ax.errorbar(g.n_train, g.test, yerr=g.test_sd.fillna(0), marker="o", capsize=3, color=c,
                    label=f"{plotting.label(name)}: test")
        ax.plot(g.n_train, g.train, linestyle="--", color=c, alpha=0.6, label=f"{plotting.label(name)}: training")
    ax.set_xscale("log")
    ax.set_xlabel("training positions (log scale)")
    ax.set_ylabel("ROC-AUC")
    n_test = int(table["n_test"].iloc[0])
    ax.set_title(f"E3: learning curves (fixed mirror-grouped test set, {n_test:,} positions)")
    ax.legend(fontsize=8, ncol=2)
    fig.tight_layout()
    plotting.save_figure(fig, path.name)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--quick", action="store_true", help="smoke test on 100k positions")
    ap.add_argument("--models", nargs="*", default=["logistic_regression", "hist_gradient_boosting", "mlp"])
    ap.add_argument("--max-size", type=int, default=None, help="largest training size (default: whole pool)")
    args = ap.parse_args()
    tag = "_quick" if args.quick else ""

    t0 = time.perf_counter()
    ps = data.load_evaluated(n=100_000 if args.quick else None)
    marks = data.side_to_move(ps.boards)
    X = features.features_in_chunks(ps.boards, marks)
    y = data.binary_target(data.score_for_mark(ps.score, marks))
    groups = data.mirror_group_ids(ps.boards)
    del ps
    print(f"data: {len(y):,} positions ({time.perf_counter() - t0:.0f} s)", flush=True)

    if args.quick:
        split = GroupShuffleSplit(n_splits=1, test_size=10_000, random_state=config.SEED)
        pool, test = next(split.split(X, y, groups))
    else:
        pool, test = data.final_split(groups)
    X_te, y_te = X[test], y[test]

    sizes = [1_000, 10_000, 100_000, 1_000_000, len(pool)]
    if args.quick:
        sizes = [1_000, 10_000, len(pool)]
    if args.max_size:
        sizes = [s for s in sizes if s <= args.max_size]
    sizes = sorted({min(s, len(pool)) for s in sizes})

    rows = []
    for size in sizes:
        seeds = range(SMALL_SIZE_SEEDS) if size <= 100_000 else range(1)
        for rep in seeds:
            rng = np.random.default_rng(config.SEED + rep)
            idx = rng.choice(pool, size=size, replace=False) if size < len(pool) else pool
            X_tr, y_tr = X[idx], y[idx]
            ev = rng.choice(len(idx), size=min(TRAIN_EVAL_CAP, len(idx)), replace=False)
            for name in args.models:
                t1 = time.perf_counter()
                model = make_model(name, config.SEED + rep).fit(X_tr, y_tr)
                fit_s = time.perf_counter() - t1
                tr_auc, tr_acc = scores(model, X_tr[ev], y_tr[ev])
                te_auc, te_acc = scores(model, X_te, y_te)
                rows.append({"model": name, "n_train": size, "seed": rep,
                             "train_roc_auc": tr_auc, "test_roc_auc": te_auc,
                             "train_accuracy": tr_acc, "test_accuracy": te_acc,
                             "fit_s": fit_s, "n_test": len(y_te)})
                print(f"n={size:>9,} seed={rep} {name:24s} train_auc {tr_auc:.4f}  "
                      f"test_auc {te_auc:.4f}  ({fit_s:.0f} s)", flush=True)
            # save after every size so a long run is never lost; rows of models not re-run are kept
            out = config.RESULTS_DIR / f"e3_learning_curve{tag}.csv"
            table = pd.DataFrame(rows)
            if out.exists():
                old = pd.read_csv(out)
                table = pd.concat([old[~old["model"].isin(args.models)], table], ignore_index=True)
            table.to_csv(out, index=False)

    draw(table, config.FIGURES_DIR / f"f3_learning_curve{tag}.png")
    print(f"done in {(time.perf_counter() - t0) / 60:.1f} min")


if __name__ == "__main__":
    main()
