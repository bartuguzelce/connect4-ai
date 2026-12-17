"""Draft figures for E2, drawn only from the CSVs that exp2_train_models.py wrote (no training).

  F2    results/figures/f2_models.png      model table: CV and test scores, training and prediction cost
  F-CM  results/figures/f_cm_confusion.png confusion matrix of the best model on the test set
  F-ERR results/figures/f2_errors.png      where the best model is wrong (error analysis, W7)

Shared style and colours: c4.plotting (one fixed colour per model across all figures).

Run:  python experiments/exp2_figures.py
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))  # run without installing

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from c4 import config, plotting

NICE = {
    "dummy": "Dummy (majority)",
    "naive_bayes": "Naive Bayes",
    "logistic_regression": "Logistic Regression",
    "decision_tree": "Decision Tree",
    "random_forest": "Random Forest",
    "hist_gradient_boosting": "Hist. Gradient Boosting",
    "mlp": "MLP",
}


def save(fig, name: str) -> None:
    plotting.save_figure(fig, name)


def f2_table(models: pd.DataFrame) -> None:
    """F2: one row per model, best test ROC-AUC highlighted."""
    cols = ["Model", "CV ROC-AUC\n(mean ± sd)", "Test\nROC-AUC", "Test\naccuracy", "Test\nmacro-F1",
            "Fit time\n(s)", "Prediction\n(µs, model only)"]
    cells = []
    for _, r in models.iterrows():
        cells.append([
            NICE.get(r.model, r.model),
            f"{r.cv_roc_auc_mean:.4f} ± {r.cv_roc_auc_std:.4f}",
            f"{r.test_roc_auc:.4f}",
            f"{r.test_accuracy:.3f}",
            f"{r.test_f1_macro:.3f}",
            f"{r.fit_s:.1f}",
            f"{r.predict_us_single:.0f}",
        ])
    fig, ax = plt.subplots(figsize=(11, 0.32 * len(cells) + 0.9))
    ax.axis("off")
    widths = [0.21, 0.17, 0.1, 0.1, 0.1, 0.1, 0.12]
    table = ax.table(cellText=cells, colLabels=cols, colWidths=widths, loc="center", cellLoc="center")
    table.auto_set_font_size(False)
    table.set_fontsize(9)
    table.scale(1, 1.5)
    for c in range(len(cols)):
        table[0, c].set_height(table[0, c].get_height() * 1.8)  # two-line headers
    for r in range(1, len(cells) + 1):
        table[r, 0].set_text_props(ha="left")
        table[r, 0].PAD = 0.04
    best = int(models["test_roc_auc"].to_numpy().argmax())
    for c in range(len(cols)):
        table[0, c].set_facecolor("#e8e8e8")
        table[best + 1, c].set_facecolor("#dbeaf7")
    n_train, n_test = int(models["n_train"].iloc[0]), int(models["n_test"].iloc[0])
    ax.set_title(f"E2: model comparison ({n_train:,} training / {n_test:,} test positions, "
                 "mirror-grouped split)", fontsize=10)
    save(fig, "f2_models.png")


def f_cm(cm: pd.DataFrame) -> None:
    """F-CM: counts and row-normalised shares (recall per true class)."""
    model = cm["model"].iloc[0]
    m = cm[["pred_loss", "pred_win"]].to_numpy()
    share = m / m.sum(axis=1, keepdims=True)
    fig, ax = plt.subplots(figsize=(4.6, 4))
    ax.grid(False)
    ax.imshow(share, cmap="Blues", vmin=0, vmax=1)
    for i in range(2):
        for j in range(2):
            ax.text(j, i, f"{m[i, j]:,}\n({share[i, j]:.1%})", ha="center", va="center",
                    color="white" if share[i, j] > 0.5 else "black", fontsize=10)
    ax.set_xticks([0, 1], ["predicted loss", "predicted win"])
    ax.set_yticks([0, 1], ["true loss", "true win"])
    ax.set_title(f"Confusion matrix: {NICE.get(model, model)} (test set)", fontsize=10)
    save(fig, "f_cm_confusion.png")


def f2_errors(err: pd.DataFrame) -> None:
    """F-ERR: test error rate of the best model by label margin, game phase and tactical type."""
    model = err["model"].iloc[0]
    panels = [
        ("label_margin", "label margin |score|", "How sure is the label?"),
        ("phase", "game phase (ply)", "When in the game?"),
        ("mover_has_immediate_win", "side to move can win now", "Tactical position?"),
    ]
    fig, axes = plt.subplots(1, 3, figsize=(12, 3.8), sharey=True)
    for ax, (by, xlabel, title) in zip(axes, panels):
        g = err[err["by"] == by]
        ax.bar(range(len(g)), g["error_rate"] * 100, color=plotting.color(model), width=0.7)
        for k, (rate, n) in enumerate(zip(g["error_rate"], g["n"])):
            ax.text(k, rate * 100 + 0.8, f"{rate:.1%}\nn={n:,}", ha="center", fontsize=7)
        names = g["group"].astype(str).replace({"False": "no", "True": "yes"})
        ax.set_xticks(range(len(g)), names, fontsize=8)
        ax.set_xlabel(xlabel)
        ax.set_title(title, fontsize=10)
        ax.grid(axis="x", visible=False)
    axes[0].set_ylabel("test error rate (%)")
    axes[0].set_ylim(0, max(err["error_rate"]) * 100 * 1.25)
    fig.suptitle(f"Where is the {plotting.label(model)} wrong? (E2 test set)", fontsize=12)
    fig.tight_layout()
    save(fig, "f2_errors.png")


def main() -> None:
    plotting.apply_style()
    r = config.RESULTS_DIR
    f2_table(pd.read_csv(r / "e2_models.csv"))
    f_cm(pd.read_csv(r / "e2_confusion.csv", index_col=0))
    f2_errors(pd.read_csv(r / "e2_errors.csv"))
    print("wrote f2_models.png, f_cm_confusion.png, f2_errors.png")


if __name__ == "__main__":
    main()
