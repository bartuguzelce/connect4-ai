"""E2c: validation curves, MLP training curve and model cost (W7.17, W9.15/39, W10.28/29/38).

  1. Validation curves (W7.17 "which configuration generalizes better?"): one hyperparameter is
     varied, everything else fixed; ROC-AUC on the training rows and on validation rows.
       * Decision tree: max_depth (W9.15 regularization: how much tree structure is justified?)
       * MLP: hidden layer sizes, from small to larger than E2's largest (256, 128, 64), to
         check whether E2's choice was limited by its grid edge.
     Data: 1M positions drawn ONLY from the training pool of the final models (the fixed
     mirror-grouped test set of E3 / train_final_models.py stays untouched), split 80/20 by
     mirror group into training and validation rows.
  2. MLP training curve (W10.28 early stopping): training loss and the internal validation
     accuracy per epoch, read from the saved final MLP (no retraining).
  3. Model cost (W10.29): number of parameters, size at FP32, multiply-accumulates per position
     for the MLP and LR; trees and leaves for HistGradientBoosting; file size on disk; and the
     MEASURED time of one LearnedEval call (features + model, one thread, median over 300 random
     positions), which is what alpha-beta pays per leaf.

Outputs:
  results/e2c_validation_curve.csv, results/e2c_mlp_training.csv, results/e2c_model_cost.csv
  results/figures/f2c_validation_curve.png, results/figures/f2c_mlp_training.png  (drafts)

Run:  python experiments/exp2c_curves_and_cost.py                 (~15 min, validation curves)
      python experiments/exp2c_curves_and_cost.py --skip-curves   (seconds: parts 2 and 3 only)
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))  # run without installing
sys.path.insert(0, str(ROOT / "experiments"))

import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import GroupShuffleSplit
from sklearn.tree import DecisionTreeClassifier

from c4 import config, data, features, plotting
from c4.mlp import GroupedEarlyStoppingMLP

CURVE_N = 1_000_000  # positions for the validation curves (from the training pool only)
TRAIN_EVAL_CAP = 200_000  # training ROC-AUC is computed on at most this many rows
TREE_DEPTHS = [2, 4, 6, 8, 10, 12, 14, 16, 20, 25, 30, None]  # None = grow until pure
MLP_SIZES = [(32,), (64, 32), (128, 64), (256, 128), (256, 128, 64), (512, 256, 128), (512, 256, 128, 64)]


def e2_choice() -> dict[str, str]:
    """Settings E2 chose for the decision tree and the MLP, read from e2_models.csv (not hard-coded)."""
    import ast

    models = pd.read_csv(config.RESULTS_DIR / "e2_models.csv").set_index("model")["best_params"]
    tree = ast.literal_eval(models["decision_tree"])
    mlp = ast.literal_eval(models["mlp"])
    return {"decision_tree": label(tree["max_depth"]), "mlp": label(tuple(mlp["hidden_layer_sizes"]))}


# --- 3. Model cost ------------------------------------------------------------
def random_positions(n: int, seed: int) -> np.ndarray:
    """Legal, non-terminal-agnostic positions from random play (only used for timing)."""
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


def learned_eval_call_us(path: Path, boards: np.ndarray) -> float:
    """Median wall time of one LearnedEval call (single thread), in microseconds."""
    from c4.eval.learned import LearnedEval  # limits native thread pools to one thread

    ev = LearnedEval(path)
    for b in boards[:20]:
        ev(b, 1)  # warm-up
    times = []
    for b in boards:
        t = time.perf_counter()
        ev(b, 1)
        times.append(time.perf_counter() - t)
    return float(np.median(times) * 1e6)


def mlp_cost(mlp) -> dict:
    """Parameters = all weights + biases; MACs per position = weights (one multiply-add each)."""
    mlp = getattr(mlp, "mlp_", mlp)  # GroupedEarlyStoppingMLP wraps an MLPClassifier
    weights = sum(w.size for w in mlp.coefs_)
    biases = sum(b.size for b in mlp.intercepts_)
    params = weights + biases
    layers = [mlp.coefs_[0].shape[0]] + [w.shape[1] for w in mlp.coefs_]
    return {"architecture": "-".join(map(str, layers)), "parameters": int(params),
            "fp32_mb": params * 4 / 1e6, "macs_per_position": int(weights)}


def model_cost_table() -> pd.DataFrame:
    rows = []
    names = ["naive_bayes", "logistic_regression", "hist_gradient_boosting", "mlp"]
    # earlier final MLPs, kept for comparison if present: download release models-v1 / models-v2
    # and rename final_mlp.joblib to final_mlp_v1.joblib / final_mlp_v2.joblib
    for old in ("mlp_v1", "mlp_v2"):
        if (config.MODELS_DIR / f"final_{old}.joblib").exists():
            names.append(old)
    boards = random_positions(300, config.SEED)
    for name in names:
        path = config.MODELS_DIR / f"final_{name}.joblib"
        model = joblib.load(path)["model"]
        row = {"model": name, "file_kb": path.stat().st_size / 1e3,
               "learned_eval_call_us": learned_eval_call_us(path, boards)}
        est = model.steps[-1][1] if hasattr(model, "steps") else model
        if name.startswith("mlp"):
            row |= mlp_cost(est)
        elif name == "logistic_regression":
            p = est.coef_.size + est.intercept_.size
            row |= {"architecture": "50-1 (linear)", "parameters": int(p), "fp32_mb": p * 4 / 1e6,
                    "macs_per_position": int(est.coef_.size)}
        elif name == "naive_bayes":
            p = est.theta_.size + est.var_.size + est.class_prior_.size
            row |= {"architecture": "2 classes x 50 Gaussians", "parameters": int(p), "fp32_mb": p * 4 / 1e6}
        else:  # HistGradientBoosting: trees and leaves (one tree per boosting iteration)
            leaves = sum(t.get_n_leaf_nodes() for it in est._predictors for t in it)
            row |= {"architecture": f"{est.n_iter_} trees", "parameters": int(leaves),
                    "note": "parameters = total leaves; a prediction walks one root-to-leaf path per tree"}
        rows.append(row)
    return pd.DataFrame(rows)


# --- 2. MLP training curve ----------------------------------------------------
def mlp_training_table() -> tuple[pd.DataFrame, dict]:
    mlp = joblib.load(config.MODELS_DIR / "final_mlp.joblib")["model"]
    mlp = mlp.steps[-1][1] if hasattr(mlp, "steps") else mlp
    curve = pd.DataFrame({"epoch": np.arange(1, len(mlp.loss_curve_) + 1),
                          "training_loss": mlp.loss_curve_,
                          "validation_accuracy": mlp.validation_scores_})
    info = {"epochs_run": int(mlp.n_iter_), "best_epoch": int(np.argmax(mlp.validation_scores_)) + 1,
            "best_validation_accuracy": float(mlp.best_validation_score_),
            "n_iter_no_change": int(mlp.n_iter_no_change), "tol": float(mlp.tol),
            "validation_fraction": float(mlp.validation_fraction)}
    return curve, info


# --- 1. Validation curves -----------------------------------------------------
def label(value) -> str:
    if value is None:
        return "none"
    if isinstance(value, tuple):
        return "-".join(map(str, value))
    return str(value)


def validation_curves(seed: int) -> pd.DataFrame:
    t0 = time.perf_counter()
    ps = data.load_evaluated()
    marks = data.side_to_move(ps.boards)
    X = features.features_in_chunks(ps.boards, marks)
    y = data.binary_target(data.score_for_mark(ps.score, marks))
    groups = data.mirror_group_ids(ps.boards)
    del ps
    pool, _ = data.final_split(groups)  # the final test set is never touched here
    rng = np.random.default_rng(seed)
    idx = np.sort(rng.choice(pool, size=CURVE_N, replace=False))
    X, y, groups = X[idx], y[idx], groups[idx]
    tr, va = next(GroupShuffleSplit(n_splits=1, test_size=0.2, random_state=seed).split(X, y, groups))
    ev = rng.choice(len(tr), size=min(TRAIN_EVAL_CAP, len(tr)), replace=False)
    print(f"validation curves: {len(tr):,} train / {len(va):,} validation ({time.perf_counter() - t0:.0f} s)",
          flush=True)

    runs = [("decision_tree", "max_depth", d,
             lambda d=d: DecisionTreeClassifier(max_depth=d, min_samples_leaf=20, random_state=seed))
            for d in TREE_DEPTHS]
    runs += [("mlp", "hidden_layer_sizes", h,
              lambda h=h: GroupedEarlyStoppingMLP(hidden_layer_sizes=h, alpha=1e-4, max_iter=200,
                                                  random_state=seed))
             for h in MLP_SIZES]
    rows = []
    for model_name, param, value, make in runs:
        t1 = time.perf_counter()
        model = make().fit(X[tr], y[tr])
        fit_s = time.perf_counter() - t1
        train_auc = roc_auc_score(y[tr][ev], model.predict_proba(X[tr][ev])[:, 1])
        val_auc = roc_auc_score(y[va], model.predict_proba(X[va])[:, 1])
        rows.append({"model": model_name, "param": param, "value": label(value),
                     "train_roc_auc": train_auc, "validation_roc_auc": val_auc, "fit_s": fit_s,
                     "n_train": len(tr), "n_validation": len(va)})
        print(f"{model_name:14s} {param}={label(value):18s} train {train_auc:.4f}  val {val_auc:.4f}  "
              f"({fit_s:.0f} s)", flush=True)
        pd.DataFrame(rows).to_csv(config.RESULTS_DIR / "e2c_validation_curve.csv", index=False)
    return pd.DataFrame(rows)


# --- Figures ------------------------------------------------------------------
def draw_validation_curves(vc: pd.DataFrame, path: Path) -> None:
    plotting.apply_style()
    choice = e2_choice()
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.4))
    for ax, (name, title, xlabel) in zip(axes, [
        ("decision_tree", "Decision tree: how deep is justified?", "max_depth"),
        ("mlp", "MLP: how large is justified?", "hidden layer sizes"),
    ]):
        g = vc[vc["model"] == name].reset_index(drop=True)
        x = np.arange(len(g))
        c = plotting.color(name)
        ax.plot(x, g["train_roc_auc"], marker="o", ls="--", color=c, alpha=0.6, label="training")
        ax.plot(x, g["validation_roc_auc"], marker="o", color=c, label="validation")
        best = int(g["validation_roc_auc"].idxmax())
        ax.scatter([best], [g.loc[best, "validation_roc_auc"]], s=140, facecolors="none", edgecolors="#222222",
                   linewidths=1.5, zorder=3, label=f"best validation ({g.loc[best, 'value']})")
        if choice[name] in set(g["value"]):
            k = int(g.index[g["value"] == choice[name]][0])
            ax.axvline(k, color="#555555", ls=":", lw=1.2, label=f"E2 choice ({choice[name]})")
        ax.set_xticks(x, g["value"], rotation=30 if name == "mlp" else 0, fontsize=8)
        ax.set_xlabel(xlabel)
        ax.set_ylabel("ROC-AUC")
        ax.set_title(title, fontsize=11)
        ax.legend(fontsize=7)
    n_tr = int(vc["n_train"].iloc[0])
    fig.suptitle(f"Validation curves ({n_tr:,} training positions, mirror-grouped validation)", fontsize=12)
    fig.tight_layout()
    plotting.save_figure(fig, path.name)


def draw_mlp_training(curve: pd.DataFrame, info: dict, path: Path) -> None:
    """Two panels on one epoch axis (one measure per y-axis, no twin axes)."""
    plotting.apply_style()
    c = plotting.color("mlp")
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(7, 5.2), sharex=True)
    ax1.plot(curve["epoch"], curve["training_loss"], color=c, marker="o", ms=3)
    ax1.set_ylabel("training loss\n(log-loss + L2)")
    ax2.plot(curve["epoch"], curve["validation_accuracy"], color=c, marker="o", ms=3)
    ax2.set_ylabel("validation accuracy\n(mirror-grouped)")
    ax2.set_xlabel("epoch")
    for ax in (ax1, ax2):
        ax.axvline(info["best_epoch"], color="#555555", ls=":", lw=1.2)
    ax2.annotate(f"best epoch {info['best_epoch']} (weights kept)",
                 (info["best_epoch"], info["best_validation_accuracy"]),
                 textcoords="offset points", xytext=(-8, -22), ha="right", fontsize=8)
    ax1.set_title(f"Final MLP: stopped after {info['epochs_run']} epochs, when validation accuracy had not "
                  f"improved by > {info['tol']:g}\nfor {info['n_iter_no_change']} epochs "
                  f"({info['validation_fraction']:.0%} of training rows held out)", fontsize=10)
    fig.tight_layout()
    plotting.save_figure(fig, path.name)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--skip-curves", action="store_true", help="only the MLP training curve and model cost")
    ap.add_argument("--curves-only", action="store_true", help="only the validation curves")
    args = ap.parse_args()
    t0 = time.perf_counter()
    if args.curves_only:
        vc = validation_curves(config.SEED)
        draw_validation_curves(vc, config.FIGURES_DIR / "f2c_validation_curve.png")
        print(f"done in {(time.perf_counter() - t0) / 60:.1f} min")
        return

    cost = model_cost_table()
    cost.to_csv(config.RESULTS_DIR / "e2c_model_cost.csv", index=False)
    print(cost.to_string(index=False))

    curve, info = mlp_training_table()
    curve.assign(**info).to_csv(config.RESULTS_DIR / "e2c_mlp_training.csv", index=False)
    draw_mlp_training(curve, info, config.FIGURES_DIR / "f2c_mlp_training.png")
    print(info)

    if not args.skip_curves:
        vc = validation_curves(config.SEED)
        draw_validation_curves(vc, config.FIGURES_DIR / "f2c_validation_curve.png")
    print(f"done in {(time.perf_counter() - t0) / 60:.1f} min")


if __name__ == "__main__":
    main()
