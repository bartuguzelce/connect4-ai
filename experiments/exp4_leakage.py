"""E4 (W7 data leakage): how much does a wrong split inflate the validation score?

Connect Four is left-right symmetric: a position and its mirror image have the same value.
Mirror augmentation doubles the data, but if it is done BEFORE splitting, a position can sit in
the training fold while its mirror image sits in the validation fold. The model is then
validated on positions it has, in effect, already seen.

Protocol (CLAUDE.md §8):
  1. Sample positions from the 10M evaluated set; features and binary target as in E2.
  2. First set aside a HOLD-OUT set of mirror groups (never augmented, never used in CV).
     It plays the role of "new positions in a real game": the honest reference score.
  3. Four CV conditions on the remaining pool (5 folds each):
        data      = original pool          or  mirror-augmented pool
        splitter  = KFold (random rows)    or  GroupKFold by mirror group
     "augmented + KFold" is the leaky protocol (augmentation before the split, rows split at
     random). "augmented + GroupKFold" is the correct one: a position and its mirror always
     fall in the same fold, which is the same as augmenting only after the split.
  4. Five models with the hyperparameters E2 selected (results/e2_models.csv).
  5. Per fold: score on the validation fold (what CV reports) AND on the hold-out set (the
     truth). Inflation = CV score - hold-out score. Also: validation accuracy split by
     whether the row's mirror image was in the training fold ("seen") or not.

Outputs:
  results/e4_leakage.csv           one row per (data, splitter, model, fold)
  results/figures/f4_leakage.png   draft F4 (final style comes from plotting.py)

Run:  python experiments/exp4_leakage.py            (~10-15 min)
      python experiments/exp4_leakage.py --quick    (small smoke test)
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
from joblib import Parallel, delayed
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score
from sklearn.model_selection import GroupKFold, GroupShuffleSplit, KFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier
from threadpoolctl import threadpool_limits

from c4 import config, data, features, plotting
from c4.mlp import GroupedEarlyStoppingMLP

N_POSITIONS = 250_000  # sampled originals: hold-out + CV pool
HOLDOUT_FRACTION = 0.2  # share of mirror groups set aside as the honest reference
N_FOLDS = 5
MODELS = ["logistic_regression", "decision_tree", "random_forest", "hist_gradient_boosting", "mlp"]


def make_model(name: str, seed: int, quick: bool = False):
    """Hyperparameters = E2's choice on 1M positions (results/e2_models.csv, best_params)."""
    if name == "logistic_regression":
        return make_pipeline(StandardScaler(), LogisticRegression(C=10.0, max_iter=3000))
    if name == "decision_tree":
        return DecisionTreeClassifier(max_depth=14, min_samples_leaf=20, random_state=seed)
    if name == "random_forest":
        return RandomForestClassifier(n_estimators=20 if quick else 100, max_depth=32, min_samples_leaf=5,
                                      max_samples=0.5, n_jobs=1, random_state=seed)
    if name == "hist_gradient_boosting":
        return HistGradientBoostingClassifier(max_iter=500, learning_rate=0.1, max_leaf_nodes=63,
                                              random_state=seed)
    if name == "mlp":
        # early stopping on a mirror-grouped validation split (c4.mlp), so the MLP's own
        # stopping rule cannot leak; the leak measured here comes from the CV split only
        return GroupedEarlyStoppingMLP(hidden_layer_sizes=(512, 256, 128, 64), alpha=1e-4,
                                       max_iter=20 if quick else 200, random_state=seed)
    raise ValueError(name)


def mirror_seen_in_train(groups: np.ndarray, train: np.ndarray, test: np.ndarray) -> np.ndarray:
    """For each test row: is another member of its mirror group in the training rows?"""
    return np.isin(groups[test], groups[train])


def metrics(y: np.ndarray, p: np.ndarray, prefix: str) -> dict[str, float]:
    pred = (p >= 0.5).astype(np.int8)
    return {
        f"{prefix}_roc_auc": roc_auc_score(y, p) if len(np.unique(y)) == 2 else np.nan,
        f"{prefix}_accuracy": accuracy_score(y, pred),
        f"{prefix}_f1_macro": f1_score(y, pred, average="macro"),
    }


def run_fold(name, X, y, groups, train, test, X_hold, y_hold, seed, quick) -> dict:
    """Fit one model on one training fold; score it on the validation fold and on the hold-out."""
    with threadpool_limits(limits=2):  # several folds run in parallel: avoid oversubscription
        t0 = time.perf_counter()
        model = make_model(name, seed, quick).fit(X[train], y[train])
        fit_s = time.perf_counter() - t0
        p_val = model.predict_proba(X[test])[:, 1]
        p_hold = model.predict_proba(X_hold)[:, 1]
    seen = mirror_seen_in_train(groups, train, test)
    row = {"model": name, "fit_s": fit_s, "n_train": len(train), "n_val": len(test),
           "seen_share": seen.mean()}
    row |= metrics(y[test], p_val, "cv")
    row |= metrics(y_hold, p_hold, "holdout")
    pred = (p_val >= 0.5).astype(np.int8)
    row["cv_accuracy_seen"] = accuracy_score(y[test][seen], pred[seen]) if seen.any() else np.nan
    row["cv_accuracy_unseen"] = accuracy_score(y[test][~seen], pred[~seen]) if (~seen).any() else np.nan
    return row


def prepare(boards: np.ndarray, y: np.ndarray, augment: bool):
    """Features, labels and mirror-group ids for one data condition."""
    if augment:
        boards, y, _ = data.mirror_augment(boards, y)
    X = features.features_in_chunks(boards, data.side_to_move(boards))
    return X, y, data.mirror_group_ids(boards)


def draw(table: pd.DataFrame, path: Path) -> None:
    """F4. Left: CV ROC-AUC minus hold-out ROC-AUC (inflation) per model and protocol.
    Right: validation accuracy of the leaky protocol on rows whose mirror was / was not trained on."""
    plotting.apply_style()
    agg = table.groupby(["data", "splitter", "model"], sort=False).mean(numeric_only=True).reset_index()
    agg["gap"] = agg["cv_roc_auc"] - agg["holdout_roc_auc"]
    models = list(dict.fromkeys(table["model"]))
    # The two protocols that matter are coloured (leaky = red with hatching, correct = blue);
    # the two without augmentation are context in light and mid grey.
    conds = [
        (("original", "kfold"), "original + KFold", "#cfcfcf", None),
        (("original", "group_kfold"), "original + GroupKFold", "#9a9a9a", None),
        (("augmented", "kfold"), "augmented before split + KFold (leaky)", "#ec4647", "//"),
        (("augmented", "group_kfold"), "augmented + GroupKFold (correct)", "#257de0", None),
    ]
    ticks = [plotting.label(m).replace(" ", "\n", 1) for m in models]
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4.4), gridspec_kw={"width_ratios": [3, 2]})
    x = np.arange(len(models))
    w = 0.2
    for i, (cond, text, colour, hatch) in enumerate(conds):
        g = agg[(agg["data"] == cond[0]) & (agg["splitter"] == cond[1])].set_index("model").reindex(models)
        ax1.bar(x + (i - 1.5) * w, g["gap"] * 100, w * 0.92, label=text, color=colour, hatch=hatch,
                edgecolor="white", linewidth=0.5)
    ax1.axhline(0, color="#333333", lw=0.8)
    ax1.set_xticks(x, ticks, fontsize=8)
    ax1.set_ylabel("(CV ROC-AUC − hold-out ROC-AUC) × 100")
    ax1.set_title("How much does cross-validation overstate the real score?", fontsize=11)
    ax1.legend(fontsize=7)
    ax1.grid(axis="x", visible=False)

    leaky = agg[(agg["data"] == "augmented") & (agg["splitter"] == "kfold")].set_index("model").reindex(models)
    ax2.bar(x - 0.2, leaky["cv_accuracy_seen"], 0.37, color="#ec4647", hatch="//", edgecolor="white",
            linewidth=0.5, label="its mirror image was in the training fold")
    ax2.bar(x + 0.2, leaky["cv_accuracy_unseen"], 0.37, color="#9a9a9a", label="it was not")
    lo = float(np.nanmin(leaky[["cv_accuracy_seen", "cv_accuracy_unseen"]].to_numpy()))
    ax2.set_ylim(max(0.0, lo - 0.05), 1.0)
    ax2.set_xticks(x, ticks, fontsize=8)
    ax2.set_ylabel("validation accuracy")
    ax2.set_title("Leaky protocol: was the mirror image seen?", fontsize=11)
    ax2.legend(fontsize=7)
    ax2.grid(axis="x", visible=False)
    fig.tight_layout()
    plotting.save_figure(fig, path.name)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--quick", action="store_true", help="smoke test on 20k positions")
    ap.add_argument("--n", type=int, default=None, help=f"sampled positions (default {N_POSITIONS:,})")
    ap.add_argument("--models", nargs="*", default=MODELS, choices=MODELS)
    ap.add_argument("--jobs", type=int, default=5, help="folds fitted in parallel")
    args = ap.parse_args()
    tag = "_quick" if args.quick else ""
    n = args.n or (20_000 if args.quick else N_POSITIONS)

    t0 = time.perf_counter()
    ps = data.load_evaluated(n=n)
    y_all = data.binary_target(data.score_for_mark(ps.score, data.side_to_move(ps.boards)))
    groups_all = data.mirror_group_ids(ps.boards)
    split = GroupShuffleSplit(n_splits=1, test_size=HOLDOUT_FRACTION, random_state=config.SEED)
    pool, hold = next(split.split(ps.boards, y_all, groups_all))
    X_hold = features.features_batch(ps.boards[hold], data.side_to_move(ps.boards[hold]))
    y_hold = y_all[hold]
    print(f"data: {len(pool):,} pool / {len(hold):,} hold-out positions", flush=True)

    rows = []
    for augment in (False, True):
        X, y, groups = prepare(ps.boards[pool], y_all[pool], augment)
        dname = "augmented" if augment else "original"
        pairs = len(groups) - len(np.unique(groups))
        print(f"{dname}: {len(y):,} rows, {pairs:,} rows share a mirror group with another row", flush=True)
        splitters = {
            "kfold": KFold(N_FOLDS, shuffle=True, random_state=config.SEED),
            "group_kfold": GroupKFold(N_FOLDS, shuffle=True, random_state=config.SEED),
        }
        for sname, splitter in splitters.items():
            folds = list(splitter.split(X, y, groups))
            jobs = [(name, k, tr, te) for name in args.models for k, (tr, te) in enumerate(folds)]
            out = Parallel(n_jobs=args.jobs)(
                delayed(run_fold)(name, X, y, groups, tr, te, X_hold, y_hold, config.SEED + k, args.quick)
                for name, k, tr, te in jobs
            )
            for (name, k, _, _), row in zip(jobs, out):
                rows.append({"data": dname, "splitter": sname, "fold": k} | row)
            res = pd.DataFrame(rows)
            res = res[(res["data"] == dname) & (res["splitter"] == sname)]
            for name, g in res.groupby("model", sort=False):
                print(f"  {dname:9s} {sname:11s} {name:24s} cv_auc {g.cv_roc_auc.mean():.4f}  "
                      f"holdout_auc {g.holdout_roc_auc.mean():.4f}  seen {g.seen_share.mean():.1%}", flush=True)
            pd.DataFrame(rows).to_csv(config.RESULTS_DIR / f"e4_leakage{tag}.csv", index=False)

    table = pd.DataFrame(rows)
    draw(table, config.FIGURES_DIR / f"f4_leakage{tag}.png")
    print(f"done in {(time.perf_counter() - t0) / 60:.1f} min")


if __name__ == "__main__":
    main()
