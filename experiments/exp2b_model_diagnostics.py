"""E2b: diagnostics of the final learned evaluation functions (W7.20, W7.23, W9.30, W9.36).

Uses the four final models (models/final_<name>.joblib, trained on 8.8M positions) and THE SAME
fixed mirror-grouped test set as E3 and train_final_models.py (200k groups = 214,876 positions).
Nothing is trained here except reading the saved models.

  1. Full metric set (W7.20): from each model's confusion matrix at threshold 0.5:
     accuracy, precision, recall (= sensitivity for "win"), specificity (= recall for "loss"),
     F1, balanced accuracy, macro-F1; plus ROC-AUC (ranking).
  2. Calibration (W7.23): "Good ROC-AUC does not guarantee calibrated probabilities."
     Reliability table (10 equal-width bins of predicted P(win): mean prediction vs observed win
     share) and two scores: Brier score (mean squared error of the probability) and log-loss.
  3. Feature importance (W9.30, W9.36):
     * permutation importance on a fixed test subsample: shuffle one feature (or one group of
       features) and record the drop in ROC-AUC, repeated several times;
       the 42 board cells are also permuted as ONE block, because single cells are tiny pieces
       of a pattern;
     * impurity importance of the E2 decision tree (models/e2_decision_tree.joblib), which
       describes how much each feature reduced Gini impurity inside that fitted tree.
     Importance describes what a fitted model relies on, not what causes a win (W9.30).

Outputs:
  results/e2b_metrics.csv          one row per model: confusion counts and all metrics
  results/e2b_calibration.csv      reliability table per model and bin
  results/e2b_importance.csv       permutation importance (mean, sd) per model and feature/group,
                                   plus the decision tree's impurity importance
  results/figures/f2b_calibration.png, results/figures/f2b_importance.png (drafts)

Run:  python experiments/exp2b_model_diagnostics.py        (~5 min)
"""

from __future__ import annotations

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
from sklearn.metrics import brier_score_loss, confusion_matrix, f1_score, log_loss, roc_auc_score

from c4 import config, data, features, plotting

MODELS = ["naive_bayes", "logistic_regression", "hist_gradient_boosting", "mlp"]
NICE = {"naive_bayes": "Naive Bayes", "logistic_regression": "Logistic Regression",
        "hist_gradient_boosting": "Hist. Gradient Boosting", "mlp": "MLP"}
N_BINS = 10
IMPORTANCE_ROWS = 50_000  # test subsample for permutation importance
IMPORTANCE_REPEATS = 5
CELL_COLS = list(range(42))  # features 0..41 are the board cells


# --- 1. Metrics ---------------------------------------------------------------
def threshold_metrics(y: np.ndarray, p: np.ndarray, threshold: float = 0.5) -> dict:
    """All W7.20 metrics from the confusion matrix (positive class = win = 1)."""
    pred = (p >= threshold).astype(np.int8)
    tn, fp, fn, tp = confusion_matrix(y, pred, labels=[0, 1]).ravel()
    recall = tp / (tp + fn)
    specificity = tn / (tn + fp)
    precision = tp / (tp + fp)
    return {
        "tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp),
        "accuracy": (tp + tn) / len(y),
        "precision": precision,
        "recall": recall,
        "specificity": specificity,
        "f1": 2 * precision * recall / (precision + recall),
        "balanced_accuracy": (recall + specificity) / 2,
        "macro_f1": f1_score(y, pred, average="macro"),
        "roc_auc": roc_auc_score(y, p),
    }


# --- 2. Calibration -----------------------------------------------------------
def reliability_table(y: np.ndarray, p: np.ndarray, n_bins: int = N_BINS) -> pd.DataFrame:
    """Equal-width bins of predicted probability: count, mean prediction, observed win share."""
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    idx = np.clip(np.digitize(p, edges[1:-1]), 0, n_bins - 1)  # bin 0..n_bins-1, p = 1 in last bin
    rows = []
    for b in range(n_bins):
        sel = idx == b
        rows.append({
            "bin": b, "bin_low": edges[b], "bin_high": edges[b + 1], "n": int(sel.sum()),
            "mean_predicted": float(p[sel].mean()) if sel.any() else np.nan,
            "observed_win_share": float(y[sel].mean()) if sel.any() else np.nan,
        })
    return pd.DataFrame(rows)


def expected_calibration_error(table: pd.DataFrame) -> float:
    """Weighted mean |mean prediction - observed share| over bins (weights = bin sizes)."""
    t = table[table["n"] > 0]
    return float((t["n"] * (t["mean_predicted"] - t["observed_win_share"]).abs()).sum() / t["n"].sum())


# --- 3. Permutation importance ------------------------------------------------
def permutation_importance(predict_proba, X: np.ndarray, y: np.ndarray, groups: dict[str, list[int]],
                           repeats: int, seed: int) -> pd.DataFrame:
    """Drop in ROC-AUC when the columns of a group are shuffled together (rows permuted jointly).

    Shuffling breaks the link between those features and the label while keeping their
    distribution. A large drop means the model relies on them.
    """
    rng = np.random.default_rng(seed)
    base = roc_auc_score(y, predict_proba(X)[:, 1])
    rows = []
    for name, cols in groups.items():
        drops = []
        for _ in range(repeats):
            Xp = X.copy()
            Xp[:, cols] = X[rng.permutation(len(X))][:, cols]
            drops.append(base - roc_auc_score(y, predict_proba(Xp)[:, 1]))
        rows.append({"feature": name, "importance_mean": float(np.mean(drops)),
                     "importance_sd": float(np.std(drops, ddof=1)) if repeats > 1 else 0.0})
    return pd.DataFrame(rows)


def importance_groups() -> dict[str, list[int]]:
    """Every engineered feature alone, plus all 42 board cells as one block."""
    names = features.FEATURE_NAMES
    groups = {"all_42_cells": CELL_COLS}
    groups |= {n: [i] for i, n in enumerate(names) if i not in CELL_COLS}
    return groups


# --- Figures ------------------------------------------------------------------
def draw_calibration(cal: pd.DataFrame, metrics: pd.DataFrame, path: Path) -> None:
    plotting.apply_style()
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4.4), gridspec_kw={"width_ratios": [3, 2]})
    ax1.plot([0, 1], [0, 1], color="#555555", ls="--", lw=1, label="perfect calibration")
    for name in MODELS:
        g = cal[(cal["model"] == name) & (cal["n"] > 0)]
        m = metrics.set_index("model").loc[name]
        ax1.plot(g["mean_predicted"], g["observed_win_share"], marker="o", ms=4, color=plotting.color(name),
                 label=f"{plotting.label(name)} (Brier {m.brier:.3f}, ECE {m.ece:.3f})")
    ax1.set_xlabel("mean predicted P(win) in bin")
    ax1.set_ylabel("observed share of wins in bin")
    ax1.set_title("Reliability diagram (final models, test set)", fontsize=11)
    ax1.legend(fontsize=7)
    for name in MODELS:
        g = cal[cal["model"] == name]
        ax2.plot((g["bin_low"] + g["bin_high"]) / 2, g["n"] / g["n"].sum() * 100, marker="o", ms=3,
                 color=plotting.color(name), label=plotting.label(name))
    ax2.set_xlabel("predicted P(win) (bin centre)")
    ax2.set_ylabel("share of test positions (%)")
    ax2.set_title("How confident are the predictions?", fontsize=11)
    ax2.legend(fontsize=7)
    fig.tight_layout()
    plotting.save_figure(fig, path.name)


def draw_importance(imp: pd.DataFrame, path: Path) -> None:
    plotting.apply_style()
    perm = imp[imp["method"] == "permutation_auc_drop"]
    tree = imp[imp["method"] == "impurity_decision_tree"].sort_values("importance_mean")
    order = (perm[perm["model"] == "mlp"].sort_values("importance_mean")["feature"]).tolist()
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4.8))
    y = np.arange(len(order))
    h = 0.8 / len(MODELS)
    for k, name in enumerate(MODELS):
        g = perm[perm["model"] == name].set_index("feature").reindex(order)
        ax1.barh(y + (k - 1.5) * h, g["importance_mean"], h * 0.9, xerr=g["importance_sd"],
                 color=plotting.color(name), label=plotting.label(name))
    ax1.set_yticks(y, order, fontsize=8)
    ax1.set_xlabel("drop in test ROC-AUC when shuffled")
    ax1.set_title("Permutation importance (final models)", fontsize=11)
    handles, labels = ax1.get_legend_handles_labels()
    ax1.legend(handles[::-1], labels[::-1], fontsize=7)  # same top-to-bottom order as the bars
    ax1.grid(axis="y", visible=False)
    top = tree.tail(12)
    ax2.barh(range(len(top)), top["importance_mean"], 0.7, color=plotting.color("decision_tree"))
    ax2.set_yticks(range(len(top)), top["feature"], fontsize=8)
    ax2.set_xlabel("share of Gini impurity reduction")
    ax2.set_title("Impurity importance (E2 decision tree, top 12)", fontsize=11)
    ax2.grid(axis="y", visible=False)
    fig.tight_layout()
    plotting.save_figure(fig, path.name)


def main() -> None:
    t0 = time.perf_counter()
    ps = data.load_evaluated()
    marks = data.side_to_move(ps.boards)
    X = features.features_in_chunks(ps.boards, marks)
    y = data.binary_target(data.score_for_mark(ps.score, marks))
    groups = data.mirror_group_ids(ps.boards)
    del ps
    _, test = data.final_split(groups)
    X_te, y_te = X[test], y[test]
    del X
    print(f"test set: {len(test):,} positions ({time.perf_counter() - t0:.0f} s)", flush=True)

    rng = np.random.default_rng(config.SEED)
    sub = rng.choice(len(y_te), size=min(IMPORTANCE_ROWS, len(y_te)), replace=False)
    metric_rows, cal_parts, imp_parts = [], [], []
    for name in MODELS:
        bundle = joblib.load(config.MODELS_DIR / f"final_{name}.joblib")
        assert list(bundle["feature_names"]) == features.FEATURE_NAMES
        model = bundle["model"]
        p = model.predict_proba(X_te)[:, 1]
        cal = reliability_table(y_te, p).assign(model=name)
        row = {"model": name, "n_test": len(y_te)} | threshold_metrics(y_te, p)
        row |= {"brier": brier_score_loss(y_te, p), "log_loss": log_loss(y_te, np.clip(p, 1e-7, 1 - 1e-7)),
                "ece": expected_calibration_error(cal)}
        metric_rows.append(row)
        cal_parts.append(cal)
        imp = permutation_importance(model.predict_proba, X_te[sub], y_te[sub], importance_groups(),
                                     IMPORTANCE_REPEATS, config.SEED)
        imp_parts.append(imp.assign(model=name, method="permutation_auc_drop"))
        print(f"{name:24s} auc {row['roc_auc']:.4f}  bal_acc {row['balanced_accuracy']:.4f}  "
              f"brier {row['brier']:.4f}  ece {row['ece']:.4f}  ({time.perf_counter() - t0:.0f} s)", flush=True)

    tree = joblib.load(config.MODELS_DIR / "e2_decision_tree.joblib")["model"]
    imp_parts.append(pd.DataFrame({"feature": features.FEATURE_NAMES,
                                   "importance_mean": tree.feature_importances_,
                                   "importance_sd": 0.0}).assign(model="decision_tree_e2",
                                                                  method="impurity_decision_tree"))

    metrics = pd.DataFrame(metric_rows)
    cal = pd.concat(cal_parts, ignore_index=True)
    imp = pd.concat(imp_parts, ignore_index=True)
    metrics.to_csv(config.RESULTS_DIR / "e2b_metrics.csv", index=False)
    cal.to_csv(config.RESULTS_DIR / "e2b_calibration.csv", index=False)
    imp.to_csv(config.RESULTS_DIR / "e2b_importance.csv", index=False)
    draw_calibration(cal, metrics, config.FIGURES_DIR / "f2b_calibration.png")
    draw_importance(imp, config.FIGURES_DIR / "f2b_importance.png")
    print(f"done in {(time.perf_counter() - t0) / 60:.1f} min")


if __name__ == "__main__":
    main()
