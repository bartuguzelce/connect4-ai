# Appendix B. Reproducibility

<!-- Author: Bartu. Structure follows the reproducibility record of the Week 14 lecture
     (data → training and testing → evaluation). Deniz: add the CPU model of the E5/E6 machine to the Hardware row. -->

All code, results and figures are in the GitHub repository `bartuguzelce/connect4-ai` (private; access on request). Every experiment is one command that writes a CSV to `results/` and a figure to `results/figures/`; every number in the report comes from one of these CSVs. Trained models are published as GitHub releases rather than committed to the repository.

## B.1 Record

| Stage | What is fixed and where |
|---|---|
| **Data** | Kaggle dataset `judbut/1-million-scored-connect-4-positions` (version titled "10M Connect 4 positions & evaluations", 23 Nov 2026), file `C4_dataset_evaluated.csv`, 9,999,999 rows, SHA-256 `1f915840355033202622d5120210c74a2988d8d9256a7e5ecd2511360d1bac18`. Inclusion rule: non-terminal positions only (8,999,999). Pre-processing: `src/c4/data.py`; format checks: `experiments/exp0_data_audit.py` and `tests/test_data.py`. |
| **Splits** | One test set of 200,000 mirror groups (214,876 positions), defined by `data.final_split` with seed 42 and held out before any model selection; training pool 8,785,123 positions. Cross-validation: `GroupKFold(5, shuffle=True, random_state=42)` by mirror group. |
| **Models** | Hyperparameters in `experiments/exp2_train_models.py` (grids) and `experiments/exp3_learning_curve.py` (selected values); final models from `experiments/train_final_models.py`, released as `models-v3` (repository commit `fac3f8f`). Earlier versions `models-v1` and `models-v2` are kept for comparison. |
| **Software** | Python 3.11.18; numpy 2.4.6, pandas 3.1.2, scikit-learn 1.9.1, matplotlib 3.11.2, joblib 1.6.0, kaggle-environments 1.33.3, pytest 9.2.0 (all pinned in `requirements.txt`). Model files load only with the pinned scikit-learn version. |
| **Hardware** | Apple M5 (10 cores), 16 GB RAM, macOS 27.2.1. E2 needed at most 3.2 GB of memory; the runs on all 8.8M positions need more (not measured), but fit in 16 GB. The committed tournament results (E5, E6) come from a second machine (Windows, Python 3.11.9), with four parallel processes in both modes; the settings and model hashes are stored in `e5_depth.json` and `e5_time.json`. |
| **Seeds** | `SEED = 42` in `src/c4/config.py`, used for every sample, split and model. |
| **Evaluation** | Metrics: ROC-AUC (primary), accuracy, macro-F1, precision, recall, specificity, balanced accuracy at threshold 0.5, Brier score and expected calibration error (10 equal-width bins). Timing: median of single-position calls on one thread. |
| **Tests** | `pytest` (148 tests) checks the data format, features, splits, grouped early stopping, all evaluators, the board rules, the search engine, the agents, the tournament loop and the experiment helpers. |

A fixed seed repeats the same samples and splits, but it does not guarantee bit-identical results on other hardware or library builds: multi-threaded numerical libraries can add floating-point operations in a different order. We therefore expect differences in the last digit of some metrics on another machine, not in the conclusions. The equal-time tournament is the exception: a faster or busier computer searches to a different depth in 0.25 s, so single win rates change between runs. Equal-depth games do not depend on speed, only on the rounding differences described above.

## B.2 Reproducing the results

```bash
git clone https://github.com/bartuguzelce/connect4-ai.git && cd connect4-ai
python3.11 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt && pip install -e .
pytest

# data (needs a Kaggle API token, see README)
kaggle datasets download judbut/1-million-scored-connect-4-positions -p data/raw/1m --unzip
kaggle datasets download tbrewer/connect-4 -p data/raw/uci --unzip   # only for the data audit
python -m c4.data                                                    # CSV -> .npy cache, ~10 s
```

| Step | Command | Output | Time* |
|---|---|---|---|
| Data audit (E0) | `python experiments/exp0_data_audit.py` | `e0_data_audit.csv` | 30 s |
| Model comparison (E2) | `python experiments/exp2_train_models.py` | `e2_models.csv`, `e2_confusion.csv`, `e2_errors.csv`, `e2_class_balance.csv` | 25 min |
| Learning curves (E3) | `python experiments/exp3_learning_curve.py` | `e3_learning_curve.csv`, `f3_learning_curve.png` | 1.5–2 h |
| Leakage (E4) | `python experiments/exp4_leakage.py` | `e4_leakage.csv`, `f4_leakage.png` | 6 min |
| Final models | `python experiments/train_final_models.py --models naive_bayes logistic_regression hist_gradient_boosting mlp` | `models/final_*.joblib`, `final_models.csv` | 1.5 h |
| Diagnostics (E2b) | `python experiments/exp2b_model_diagnostics.py` | `e2b_*.csv`, `f2b_*.png` | 1 min |
| Evaluator comparison (E2d) | `python experiments/exp2d_evaluator_comparison.py` | `e2d_evaluators.csv`, `e2d_opening.csv`, `f2d_*.png` (`e2d_evaluators_fuzzy_v1.csv` keeps the run with the first fuzzy version, before PR #6) | 1 min |
| Curves and cost (E2c) | `python experiments/exp2c_curves_and_cost.py` | `e2c_*.csv`, `f2c_*.png` | 8 min |
| Figures (redraw only) | `python experiments/make_figures.py --with-data` (all data and model figures from the CSVs, shared style of `c4.plotting`) | `f2*.png`, `f3_learning_curve.png`, `f4_leakage.png`, `f_cm_confusion.png`, `f_data_mirror_pair.png` | 10 s |
| Search efficiency (E1) | `python experiments/exp1_search_nodes.py` (`--plot-only` redraws F1 from the CSV) | `e1_nodes.csv`, `e1_summary.csv`, `f1_search_nodes.png` | 2 min (node counts identical on two machines; times differ) |
| Tournament smoke test | `python experiments/exp5_smoke.py` | `e5_smoke_games.csv`, `e5_smoke_moves.csv` (24 games, heuristic and fuzzy at depth 4) | 2 s |
| Tournament (E5) | `python experiments/exp5_tournament.py --mode depth --workers 4`, then `--mode time --seconds 0.25 --workers 4` | `e5_depth*`, `e5_time*` (games, moves, settings), `e5_tournament.csv`, `f5_tournament.png` | 40 min + 1 h (Windows machine) |
| Speed vs. strength (E6) | `python experiments/exp6_speed_vs_strength.py` | `e6_speed_strength.csv`, `f6_speed_strength.png` | 2 s |

\*Wall-clock time on the hardware above. The final models can instead be downloaded:
`gh release download models-v3 --repo bartuguzelce/connect4-ai --dir models --pattern "*.joblib"`.

Run order matters only where a step reads another step's output: the diagnostics (E2b), the cost table of E2c, the evaluator comparison (E2d) and the tournament need the final models; E2b also needs `models/e2_decision_tree.joblib`, which only E2 writes; and `exp2_figures.py` needs the CSVs of E2.
