"""Train the final learned evaluation models on the whole training pool and save them for E5.

Same data as E3's largest point: all non-terminal positions except E3's fixed
mirror-grouped test set (200k groups = 214,876 positions), same features, target and hyperparameters (E2's choice on 1M).
So the test ROC-AUC stored with each model is directly comparable with
results/e3_learning_curve.csv.

Output: models/final_<name>.joblib with
  {"model", "feature_names", "classes", "target", "n_train", "params", "test_roc_auc"}
  (the format LearnedEval reads, CLAUDE.md §6.6) and results/final_models.csv.

Models for E5 (CLAUDE.md §12, 8 Dec): naive_bayes, logistic_regression, hist_gradient_boosting
(the best tree model in E2; random forest is slower to evaluate and its file is ~300 MB) and mlp.
Naive Bayes is not part of E3, so its hyperparameter comes directly from E2.

MLP size (CLAUDE.md §12, 8 Dec, models-v2): 512-256-128 instead of E2's 256-128-64. The validation
curve of exp2c_curves_and_cost.py (1M positions from this training pool, mirror-grouped
validation) showed E2's choice sat at the edge of its grid: 256-128-64 -> 0.9818, 512-256-128 ->
0.9830 validation ROC-AUC, no further gain at 512-256-128-64. Cost: ~3.5x more multiply-adds
per position. The models-v1 MLP (256-128-64) stays available in release models-v1.

Run:  python experiments/train_final_models.py --models mlp      (~30 min for the MLP)
      python experiments/train_final_models.py --models naive_bayes logistic_regression hist_gradient_boosting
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
import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, roc_auc_score
from sklearn.model_selection import GroupShuffleSplit
from sklearn.naive_bayes import GaussianNB

from c4 import config, data, features
from exp3_learning_curve import TEST_SIZE
from exp3_learning_curve import make_model as make_e3_model

MODELS = ["naive_bayes", "logistic_regression", "hist_gradient_boosting", "mlp"]


FINAL_MLP_SIZES = (512, 256, 128)


def make_model(name: str, seed: int):
    """E3's models (hyperparameters chosen in E2), plus Naive Bayes with E2's var_smoothing.
    The MLP uses the larger architecture chosen by the validation curve (see module docstring)."""
    if name == "naive_bayes":
        return GaussianNB(var_smoothing=1e-3)
    if name == "mlp":
        return make_e3_model("mlp", seed).set_params(mlpclassifier__hidden_layer_sizes=FINAL_MLP_SIZES)
    return make_e3_model(name, seed)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--models", nargs="+", default=["mlp"], choices=MODELS)
    args = ap.parse_args()

    t0 = time.perf_counter()
    ps = data.load_evaluated()
    marks = data.side_to_move(ps.boards)
    X = features.features_in_chunks(ps.boards, marks)
    y = data.binary_target(data.score_for_mark(ps.score, marks))
    groups = data.mirror_group_ids(ps.boards)
    del ps
    split = GroupShuffleSplit(n_splits=1, test_size=TEST_SIZE, random_state=config.SEED)
    pool, test = next(split.split(X, y, groups))
    print(f"data: {len(pool):,} train / {len(test):,} test ({time.perf_counter() - t0:.0f} s)", flush=True)

    rows = []
    for name in args.models:
        t1 = time.perf_counter()
        model = make_model(name, config.SEED).fit(X[pool], y[pool])
        fit_s = time.perf_counter() - t1
        p = model.predict_proba(X[test])[:, 1]
        auc = roc_auc_score(y[test], p)
        acc = accuracy_score(y[test], (p >= 0.5).astype(np.int8))
        path = config.MODELS_DIR / f"final_{name}.joblib"
        joblib.dump(
            {
                "model": model,
                "feature_names": features.FEATURE_NAMES,
                "classes": list(data.BINARY_CLASSES),
                "target": "binary: score from side to move > 0",
                "n_train": len(pool),
                "params": model.get_params(deep=False) if not hasattr(model, "steps") else
                          model.steps[-1][1].get_params(),
                "test_roc_auc": auc,
            },
            path,
        )
        rows.append({"model": name, "n_train": len(pool), "test_roc_auc": auc,
                     "test_accuracy": acc, "fit_s": fit_s, "file": path.name})
        print(f"{name}: test_auc {auc:.4f}  test_acc {acc:.4f}  fit {fit_s / 60:.1f} min -> {path}", flush=True)

    out = config.RESULTS_DIR / "final_models.csv"
    old = pd.read_csv(out) if out.exists() else pd.DataFrame()
    new = pd.DataFrame(rows)
    if not old.empty:
        old = old[~old["model"].isin(new["model"])]
    pd.concat([old, new]).to_csv(out, index=False)


if __name__ == "__main__":
    main()
