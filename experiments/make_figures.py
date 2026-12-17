"""Redraw every data / model figure (Bartu's part) from the result CSVs, with the shared style.

No training and no data loading: each figure is drawn from the CSV its experiment wrote
(results/*.csv), so the numbers cannot change, only the look. Colours come from c4.plotting:
one fixed colour per model in every figure.

  F2, F-CM, F-ERR   e2_models.csv, e2_confusion.csv, e2_errors.csv   (exp2_figures.py)
  F3                e3_learning_curve.csv                             (exp3_learning_curve.py)
  F4                e4_leakage.csv                                    (exp4_leakage.py)
  E2b               e2b_calibration.csv, e2b_metrics.csv, e2b_importance.csv
  E2c               e2c_validation_curve.csv, e2c_mlp_training.csv
  E2d               e2d_evaluators.csv, e2d_opening.csv
  Figure 1          f_data_mirror_pair.png needs the 10M data file (fig_mirror_pair.py);
                    redrawn only with --with-data.

Run:  python experiments/make_figures.py              (~10 s)
      python experiments/make_figures.py --with-data  (+ the mirror-pair figure, ~1 min)
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "src"))  # run without installing
sys.path.insert(0, str(HERE))

import pandas as pd

from c4 import config

import exp2_figures
import exp2b_model_diagnostics as e2b
import exp2c_curves_and_cost as e2c
import exp2d_evaluator_comparison as e2d
import exp3_learning_curve as e3
import exp4_leakage as e4

R, F = config.RESULTS_DIR, config.FIGURES_DIR
INFO_COLUMNS = ["epochs_run", "best_epoch", "best_validation_accuracy", "n_iter_no_change", "tol",
                "validation_fraction"]


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--with-data", action="store_true", help="also redraw the mirror-pair figure (needs the 10M CSV)")
    args = ap.parse_args()

    exp2_figures.main()  # F2 table, F-CM, F-ERR
    e3.draw(pd.read_csv(R / "e3_learning_curve.csv"), F / "f3_learning_curve.png")
    e4.draw(pd.read_csv(R / "e4_leakage.csv"), F / "f4_leakage.png")
    e2b.draw_calibration(pd.read_csv(R / "e2b_calibration.csv"), pd.read_csv(R / "e2b_metrics.csv"),
                         F / "f2b_calibration.png")
    e2b.draw_importance(pd.read_csv(R / "e2b_importance.csv"), F / "f2b_importance.png")
    e2c.draw_validation_curves(pd.read_csv(R / "e2c_validation_curve.csv", dtype={"value": str}),
                               F / "f2c_validation_curve.png")
    curve = pd.read_csv(R / "e2c_mlp_training.csv")
    info = curve.iloc[0][INFO_COLUMNS].to_dict()
    info.update(epochs_run=int(info["epochs_run"]), best_epoch=int(info["best_epoch"]),
                n_iter_no_change=int(info["n_iter_no_change"]))
    e2c.draw_mlp_training(curve[["epoch", "training_loss", "validation_accuracy"]], info,
                          F / "f2c_mlp_training.png")
    e2d.draw_scatter(pd.read_csv(R / "e2d_evaluators.csv"), F / "f2d_evaluators.png")
    e2d.draw_opening(pd.read_csv(R / "e2d_opening.csv"), F / "f2d_opening.png")
    if args.with_data:
        import fig_mirror_pair

        fig_mirror_pair.main()
    print(f"figures redrawn in {F}")


if __name__ == "__main__":
    main()
