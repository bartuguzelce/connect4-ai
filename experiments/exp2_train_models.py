"""E2 (RQ2): which model evaluates Connect Four positions best, and at what cost?

Protocol (CLAUDE.md §8, decisions in §12):
  0. The project's final test set (data.final_split: 200k mirror groups) is removed FIRST, so no
     final-test position or mirror image can take part in hyperparameter selection (team review
     of PR #2, 14 Dec).
  1. Sample n non-terminal positions from the remaining pool (seeded).
  2. Features: c4.features (50 values, side-to-move view). Target: binary, win = score > 0.
  3. Hold out 20 % as a test set, split by MIRROR GROUP (a position and its mirror stay together).
  4. On the other 80 %: small grid per model, GroupKFold(5) by mirror group, select by ROC-AUC.
  5. Refit the best setting on all training data, evaluate ONCE on the test set.
  6. Measure prediction time per position: batch (throughput) and single call (what alpha-beta sees).

Outputs:
  results/e2_models.csv        one row per model: CV mean/std, test scores, timings, best params
  results/e2_class_balance.csv win/loss share in train and test (base rate, W5/W7)
  results/e2_confusion.csv     confusion matrix of the best model (by CV ROC-AUC) on the test set
  results/e2_errors.csv        test error rate of the best model by game phase and position type
  models/e2_<model>.joblib     {"model", "feature_names", "classes", ...} for LearnedEval / E5

Run:  python experiments/exp2_train_models.py            (default n = 1000000)
      python experiments/exp2_train_models.py --quick    (small smoke test)
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))  # run without installing

import joblib
import numpy as np
import pandas as pd
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, roc_auc_score
from sklearn.model_selection import GridSearchCV, GroupKFold, GroupShuffleSplit
from sklearn.naive_bayes import GaussianNB
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier
from threadpoolctl import threadpool_limits

from c4 import config, data, features
from c4.mlp import GroupedEarlyStoppingMLP

SCORING = {"roc_auc": "roc_auc", "accuracy": "accuracy", "f1_macro": "f1_macro"}


def model_grid(seed: int, quick: bool) -> dict[str, tuple[object, dict]]:
    """name -> (estimator, small hyperparameter grid). Grids are kept small on purpose.

    Grid ranges were widened after the first 200k run, where four models picked a value at
    the edge of their grid (a sign that the best value may lie outside it).
    """
    s = seed
    grids = {
        "dummy": (DummyClassifier(strategy="most_frequent"), {}),
        "naive_bayes": (GaussianNB(), {"var_smoothing": [1e-6, 1e-3, 1e-2, 1e-1]}),
        "logistic_regression": (
            make_pipeline(StandardScaler(), LogisticRegression(max_iter=3000)),
            {"logisticregression__C": [0.1, 1.0, 10.0, 100.0, 1000.0]},
        ),
        "decision_tree": (
            DecisionTreeClassifier(random_state=s),
            {"max_depth": [8, 10, 12, 14, 18], "min_samples_leaf": [20]},
        ),
        "random_forest": (
            # max_samples keeps time and memory manageable on 800k training rows
            RandomForestClassifier(n_estimators=100, max_samples=0.5, n_jobs=1, random_state=s),
            {"max_depth": [16, 24, 32], "min_samples_leaf": [5]},
        ),
        "hist_gradient_boosting": (
            HistGradientBoostingClassifier(random_state=s),  # early stopping is on for n > 10k
            {"max_iter": [500, 1000, 2000], "learning_rate": [0.1], "max_leaf_nodes": [31, 63]},
        ),
        "mlp": (
            # scaler + MLP, early stopping on a MIRROR-GROUPED validation split (c4.mlp)
            GroupedEarlyStoppingMLP(max_iter=200, random_state=s),
            {
                # 512-wide settings added on 14 Dec: the E2c validation curve showed the old
                # largest setting (256, 128, 64) sat at the edge of the grid
                "hidden_layer_sizes": [(128, 64), (256, 128), (256, 128, 64), (512, 256, 128),
                                       (512, 256, 128, 64)],
                "alpha": [1e-4],
            },
        ),
    }
    if quick:  # one setting per model, fewer trees/iterations
        grids["random_forest"][0].set_params(n_estimators=20)
        grids["mlp"][0].set_params(max_iter=20)
        grids = {k: (est, {p: v[:1] for p, v in g.items()}) for k, (est, g) in grids.items()}
    return grids


def grid_edges(grid: dict, best: dict) -> str:
    """Parameters whose chosen value is the smallest or largest tried (empty string if none)."""
    edges = []
    for p, values in grid.items():
        numeric = [v for v in values if isinstance(v, (int, float))]
        if len(numeric) > 1 and best[p] in (min(numeric), max(numeric)):
            edges.append(p)
    return ";".join(edges)


def predict_time_us(model, X: np.ndarray, n_single: int = 300) -> tuple[float, float]:
    """(batch µs/position, median single-call µs/position) for predict_proba.

    The single-call time is measured with ONE thread: alpha-beta evaluates one leaf at a time
    on one core, and starting a thread pool for a single row would add overhead that a game
    engine would never pay.
    """
    batch = X[:10_000]
    model.predict_proba(batch[:100])  # warm-up
    t0 = time.perf_counter()
    model.predict_proba(batch)
    batch_us = (time.perf_counter() - t0) / len(batch) * 1e6
    times = []
    with threadpool_limits(limits=1):
        model.predict_proba(X[:1])
        for i in range(n_single):
            row = X[i : i + 1]
            t0 = time.perf_counter()
            model.predict_proba(row)
            times.append(time.perf_counter() - t0)
    return batch_us, float(np.median(times) * 1e6)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--n", type=int, default=1_000_000, help="positions sampled from the 10M set")
    ap.add_argument("--test-size", type=float, default=0.2)
    ap.add_argument("--seed", type=int, default=config.SEED)
    ap.add_argument("--quick", action="store_true", help="tiny smoke test (n=20000, 1 setting per model)")
    ap.add_argument("--models", nargs="*", help="subset of model names to run")
    args = ap.parse_args()
    n = 20_000 if args.quick else args.n
    tag = "_quick" if args.quick else ""

    # 1-2. data, features, target, mirror groups
    t0 = time.perf_counter()
    full = data.load_evaluated()
    groups_full = data.mirror_group_ids(full.boards)
    pool, _ = data.final_split(groups_full)  # the final test set never enters E2
    rng = np.random.default_rng(args.seed)
    idx = np.sort(rng.choice(pool, size=min(n, len(pool)), replace=False))
    ps = data.PositionSet(full.boards[idx], full.score[idx], full.is_terminal[idx])
    groups = groups_full[idx]
    del full, groups_full
    marks = data.side_to_move(ps.boards)
    X = features.features_in_chunks(ps.boards, marks)
    y = data.binary_target(data.score_for_mark(ps.score, marks))
    plies = (ps.boards != 0).reshape(len(ps), -1).sum(axis=1)
    print(f"data: {len(y):,} positions, {X.shape[1]} features, win rate {y.mean():.3f} "
          f"({time.perf_counter() - t0:.1f} s)")

    # 3. mirror-grouped hold-out test set
    split = GroupShuffleSplit(n_splits=1, test_size=args.test_size, random_state=args.seed)
    train_idx, test_idx = next(split.split(X, y, groups))
    assert not set(groups[train_idx]) & set(groups[test_idx]), "mirror pair split across train/test"
    X_tr, y_tr, g_tr = X[train_idx], y[train_idx], groups[train_idx]
    X_te, y_te = X[test_idx], y[test_idx]

    config.RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    config.MODELS_DIR.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(
        [
            {"split": "train", "n": len(y_tr), "win_share": y_tr.mean(), "loss_share": 1 - y_tr.mean()},
            {"split": "test", "n": len(y_te), "win_share": y_te.mean(), "loss_share": 1 - y_te.mean()},
        ]
    ).to_csv(config.RESULTS_DIR / f"e2_class_balance{tag}.csv", index=False)

    # 4-6. grid search with GroupKFold, refit, single test evaluation, timings
    cv = GroupKFold(n_splits=5, shuffle=True, random_state=args.seed)
    rows, fitted = [], {}
    for name, (est, grid) in model_grid(args.seed, args.quick).items():
        if args.models and name not in args.models:
            continue
        t0 = time.perf_counter()
        # random forests are large in memory: fewer parallel fits for them
        jobs = 3 if name == "random_forest" else -1
        search = GridSearchCV(est, grid or {}, scoring=SCORING, refit="roc_auc", cv=cv, n_jobs=jobs)
        search.fit(X_tr, y_tr, groups=g_tr)
        model = search.best_estimator_
        res, i = search.cv_results_, search.best_index_
        p_te = model.predict_proba(X_te)[:, 1]
        yhat = (p_te >= 0.5).astype(np.int8)
        batch_us, single_us = predict_time_us(model, X_te)
        row = {
            "model": name,
            "n_train": len(y_tr),
            "n_test": len(y_te),
            "cv_roc_auc_mean": res["mean_test_roc_auc"][i],
            "cv_roc_auc_std": res["std_test_roc_auc"][i],
            "cv_accuracy_mean": res["mean_test_accuracy"][i],
            "cv_accuracy_std": res["std_test_accuracy"][i],
            "cv_f1_macro_mean": res["mean_test_f1_macro"][i],
            "cv_f1_macro_std": res["std_test_f1_macro"][i],
            "test_roc_auc": roc_auc_score(y_te, p_te),
            "test_accuracy": accuracy_score(y_te, yhat),
            "test_f1_macro": f1_score(y_te, yhat, average="macro"),
            "fit_s": search.refit_time_,
            "predict_us_batch": batch_us,
            "predict_us_single": single_us,
            "best_params": str(search.best_params_),
            "best_at_grid_edge": grid_edges(grid, search.best_params_),
            "search_s": time.perf_counter() - t0,
        }
        rows.append(row)
        fitted[name] = (model, yhat)
        joblib.dump(
            {
                "model": model,
                "feature_names": features.FEATURE_NAMES,
                "classes": list(data.BINARY_CLASSES),
                "target": "binary: score from side to move > 0",
                "n_train": len(y_tr),
                "params": search.best_params_,
            },
            config.MODELS_DIR / f"e2_{name}{tag}.joblib",
        )
        print(f"{name:24s} cv_auc {row['cv_roc_auc_mean']:.4f}±{row['cv_roc_auc_std']:.4f}  "
              f"test_auc {row['test_roc_auc']:.4f}  test_acc {row['test_accuracy']:.4f}  "
              f"single {single_us:7.1f} us  ({row['search_s']:.0f} s)", flush=True)

    table = pd.DataFrame(rows)
    out = config.RESULTS_DIR / f"e2_models{tag}.csv"
    if args.models and out.exists():  # re-run of some models: keep the other rows
        old = pd.read_csv(out)
        table = pd.concat([old[~old["model"].isin(table["model"])], table], ignore_index=True)
    table.to_csv(out, index=False)

    # best model chosen by CV ROC-AUC (never by test score)
    best = table.sort_values("cv_roc_auc_mean", ascending=False).iloc[0]["model"]
    if best not in fitted:
        print(f"best model by CV ROC-AUC: {best} (not re-run; confusion matrix and errors kept)")
        return
    _, yhat = fitted[best]
    cm = confusion_matrix(y_te, yhat, labels=list(data.BINARY_CLASSES))
    pd.DataFrame(cm, index=["true_loss", "true_win"], columns=["pred_loss", "pred_win"]).assign(
        model=best
    ).to_csv(config.RESULTS_DIR / f"e2_confusion{tag}.csv")

    # error analysis on the test set: by game phase, immediate wins, and label margin
    score_te = data.score_for_mark(ps.score[test_idx], marks[test_idx])
    my_wins = X_te[:, features.FEATURE_NAMES.index("my_immediate_wins")] > 0
    err = yhat != y_te
    phase = pd.cut(plies[test_idx], bins=[0, 10, 20, 30, 42], labels=["ply 1-10", "11-20", "21-30", "31-42"])
    margin = pd.cut(np.abs(score_te), bins=[0, 0.1, 0.5, 0.9, 1.0], include_lowest=True,
                    labels=["|score| 0-0.1", "0.1-0.5", "0.5-0.9", "0.9-1"])
    parts = []
    for col, key in (("phase", phase), ("mover_has_immediate_win", my_wins), ("label_margin", margin)):
        g = pd.DataFrame({"group": key, "error": err}).groupby("group", observed=True)["error"]
        parts.append(pd.DataFrame({"by": col, "group": g.mean().index.astype(str),
                                   "n": g.size().values, "error_rate": g.mean().values}))
    pd.concat(parts).assign(model=best).to_csv(config.RESULTS_DIR / f"e2_errors{tag}.csv", index=False)
    print(f"best model by CV ROC-AUC: {best}. Results in {config.RESULTS_DIR}")


if __name__ == "__main__":
    main()
