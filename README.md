# Connect X (Goal 4): A Game-Playing Agent with Evaluation Functions Built from Search, Fuzzy Logic and Machine Learning

Term project — Artificial Intelligence, Fenerbahçe University, 2026–2027 Fall.

| Team member | GitHub | Work |
|---|---|---|
| Ataberk Alkan | [ataberkk24](https://github.com/ataberkk24) | Game engine, alpha-beta search, agents, search experiment (E1) |
| Bartu Güzelce | [bartuguzelce](https://github.com/bartuguzelce) | Data, features, learned models and their validation (E2–E4) |
| Deniz Mercan | [mikorliva05](https://github.com/mikorliva05) | Heuristic, fuzzy logic, tournament and speed–strength analysis (E5–E6) |

A fixed alpha-beta search engine plays Connect Four (6×7, four in a row) while the
**evaluation function** is swapped between three families: a hand-crafted heuristic,
fuzzy logic (Mamdani / Sugeno), and models learned from Kaggle data
(Naive Bayes, Logistic Regression, Decision Tree, Random Forest, Gradient Boosting, MLP).

## 1. Setup

Requires **Python 3.11**.

```bash
python3.11 -m venv .venv          # or: uv venv --python 3.11
source .venv/bin/activate
pip install -r requirements.txt
pip install -e .                  # makes `import c4` work from experiments/
pytest                            # should pass
```

## 2. Data

Datasets are **not** committed. They go into `data/raw/` (git-ignored).

| Dataset | Source | Local folder | Use |
|---|---|---|---|
| 10M Connect 4 positions & evaluations (`C4_dataset_evaluated.csv`, 9,999,999 rows; also contains the noisier 1M `connect4_dataset_scored.csv`) | [Kaggle](https://www.kaggle.com/datasets/judbut/1-million-scored-connect-4-positions) | `data/raw/1m/` | **all training and testing** |
| `tbrewer/connect-4` (finished games, not the UCI 8-ply set its page refers to) | [Kaggle](https://www.kaggle.com/datasets/tbrewer/connect-4) | `data/raw/uci/` | data audit only |

SHA-256 of `C4_dataset_evaluated.csv` used for the report:
`1f915840355033202622d5120210c74a2988d8d9256a7e5ecd2511360d1bac18`.

Kaggle downloads need an API token: Kaggle → *Settings* → *API* → *Generate New Token*.
Kaggle shows a token string (starts with `KGAT_`). Store it **once, in your own terminal**:

```bash
mkdir -p ~/.kaggle && echo <YOUR_TOKEN> > ~/.kaggle/access_token && chmod 600 ~/.kaggle/access_token
```

(Older accounts get a `kaggle.json` file instead: save it as `~/.kaggle/kaggle.json` and
`chmod 600` it.) Never commit a token. Check that it works: `kaggle datasets list -s connect`.

```bash
kaggle datasets download tbrewer/connect-4 -p data/raw/uci --unzip
kaggle datasets download judbut/1-million-scored-connect-4-positions -p data/raw/1m --unzip
```

Then convert the 10M CSV once into fast `.npy` files (`data/processed/evaluated/`, ~10 s):

```bash
python -m c4.data
```

> **macOS + uv:** if `python -m c4...` says `No module named 'c4'` while `pytest` works, the
> editable-install `.pth` file was marked hidden and Python skips it. Run `export PYTHONPATH=src`
> in that terminal (or create the venv with `python3.11 -m venv .venv` instead of `uv venv`).

## 3. Reproduce all experiments

Every experiment is a single command that writes a CSV to `results/` and a 300-dpi
figure to `results/figures/`. Seed: `SEED = 42` in `src/c4/config.py`.

| # | Question | Command | Output | Time* |
|---|---|---|---|---|
| E0 | Data audit: format, label quality, mirror pairs | `python experiments/exp0_data_audit.py` | `e0_data_audit.csv` | 30 s |
| E1 | Search efficiency (minimax vs. alpha-beta vs. ordering) | `python experiments/exp1_search_nodes.py` (`--plot-only` redraws F1 from the CSV) | `e1_nodes.csv`, `e1_summary.csv`, F1 | 2 min |
| E2 | Model comparison (mirror-grouped 5-fold CV on the training pool) | `python experiments/exp2_train_models.py` | `e2_models.csv`, `e2_confusion.csv`, `e2_errors.csv` | 25 min |
| E3 | Learning curve (does more data help?) | `python experiments/exp3_learning_curve.py` | `e3_learning_curve.csv`, F3 | 1.5–2 h |
| E4 | Leakage from mirror augmentation | `python experiments/exp4_leakage.py` | `e4_leakage.csv`, F4 | 6 min |
| Final | Final models for the tournament (or download release `models-v3`, see below) | `python experiments/train_final_models.py --models naive_bayes logistic_regression hist_gradient_boosting mlp` | `models/final_*.joblib`, `final_models.csv` | 1.5 h |
| E2b | Final-model diagnostics: full metric set, calibration, feature importance | `python experiments/exp2b_model_diagnostics.py` | `e2b_*.csv`, `f2b_*.png` | 1 min |
| E2c | Validation curves, MLP training curve, model cost (`--skip-curves`: seconds) | `python experiments/exp2c_curves_and_cost.py` | `e2c_*.csv`, `f2c_*.png` | 8 min |
| E2d | Every evaluator (heuristic, fuzzy, learned) on one yardstick: test ROC-AUC, call time, opening moves | `python experiments/exp2d_evaluator_comparison.py` | `e2d_evaluators.csv`, `e2d_opening.csv`, `f2d_*.png` (`e2d_evaluators_fuzzy_v1.csv`: earlier run with the first fuzzy version) | 1 min |
| Figures | Redraws every data and model figure from the CSVs (no training) with the shared style; `--with-data` adds the mirror-pair figure | `python experiments/make_figures.py --with-data` | `f2*.png`, `f3_learning_curve.png`, `f4_leakage.png`, `f_cm_confusion.png`, `f_data_mirror_pair.png` | 10 s |
| Fuzzy figure | Open-three membership functions of both fuzzy evaluators | `python experiments/plot_fuzzy_memberships.py` | `fuzzy_threat_memberships.png` | 2 s |
| E5 smoke | Small equal-depth tournament (heuristic, Mamdani, Sugeno at depth 4, 24 games) | `python experiments/exp5_smoke.py` | `e5_smoke_games.csv`, `e5_smoke_moves.csv` | 2 s |
| E5 | Tournament: 9 agents, equal depth 4 and equal time 0.25 s per move | `python experiments/exp5_tournament.py --mode depth --workers 4`, then `--mode time --seconds 0.25 --workers 4` | `e5_depth*`, `e5_time*`, `e5_tournament.csv`, F5 | 40 min + 1 h (Windows machine) |
| E6 | Speed vs. strength | `python experiments/exp6_speed_vs_strength.py` | `e6_speed_strength.csv`, F6 | 2 s |

\*Wall-clock time on an Apple M5 (10 cores, 16 GB). E2b, the E2c cost table and E5 need the final
models. E2b also reads `models/e2_decision_tree.joblib` (impurity importance), which only E2 writes:
run E2 first. The rows `mlp_v1` / `mlp_v2` of `e2c_model_cost.csv` appear only if the older MLPs
from releases `models-v1` / `models-v2` are saved as `models/final_mlp_v1.joblib` / `final_mlp_v2.joblib`
(optional; the report does not use them). The committed E5 results come from a second machine (Windows, Python 3.11.9;
settings in `e5_depth.json` and `e5_time.json`). Full reproducibility record: `report/appendix_b_reproducibility.md`.

### E5 tournament and E6 speed analysis

After installing the dependencies and placing the four models-v3 files in `models/`, run:

```bash
python experiments/exp5_tournament.py --mode depth --workers 4
python experiments/exp5_tournament.py --mode time --seconds 0.25 --workers 4
python experiments/exp6_speed_vs_strength.py
```

The depth run uses depth 4. The time run uses iterative deepening with the requested budget.
These settings apply to the seven alpha-beta evaluators, with random and stock Kaggle negamax as fixed
references. Each of the 49 ordered two-move openings is played in both player orders per matchup
(98 games per pair, 3,528 per mode). Run both modes sequentially on the same machine when comparing
move times. The time budget and worker count are configurable.

Completed games are checkpointed. To continue an interrupted run, repeat the same command. The completed
run writes game and move CSVs, a settings JSON, the E5 summary, and F5. E6 reads the E5 CSVs and the
single-position evaluation costs from E2d. It writes the speed–strength CSV and F6. Win rates divide wins
by all games, including draws. Wilson intervals are descriptive because colors share opening positions.

For a quick timing check, pass `--openings 1 --output-dir results/e5-pilot` to each E5 command, and
`--output-dir results/e5-pilot` to E6. Use a separate directory for each set of run settings.

### Trained models (needed for E5/E6)

The final learned evaluation functions are not in git (`models/` is ignored). Download them
from the GitHub release `models-v3` (repository collaborators only; `models-v1` / `models-v2` keep
the earlier MLPs 256-128-64 / 512-256-128 for comparison):

```bash
gh release download models-v3 --repo bartuguzelce/connect4-ai --dir models --pattern "*.joblib"
```

| File | Model | Test ROC-AUC |
|---|---|---|
| `final_naive_bayes.joblib` | Gaussian Naive Bayes | 0.899 |
| `final_logistic_regression.joblib` | Logistic Regression | 0.959 |
| `final_hist_gradient_boosting.joblib` | HistGradientBoosting | 0.980 |
| `final_mlp.joblib` | MLP (512-256-128-64), mirror-grouped early stopping | 0.994 |

Use them with `LearnedEval("models/final_mlp.joblib")` (`src/c4/eval/learned.py`). They were
saved with scikit-learn 1.9.1: use the pinned `requirements.txt`, other versions may fail to load them.
To rebuild them instead (~1.5 h, mostly the MLP; needs the data cache):
`python experiments/train_final_models.py --models naive_bayes logistic_regression hist_gradient_boosting mlp`.
Test ROC-AUC values come from `results/final_models.csv`.

## Demo: play against the AI

```bash
python demo/server.py            # then open http://127.0.0.1:8765
```

A local page (served only on 127.0.0.1, standard library only) with an alpha-beta search and a
choice of evaluation function (MLP, gradient boosting, logistic regression, Naive Bayes,
heuristic, fuzzy Mamdani / Sugeno):

- **You vs AI** or **AI vs AI** (two evaluators play each other; start, pause or step);
- **search budget:** fixed depth 1–7, or a fixed **time per move** (iterative deepening; the
  reached depth is shown), the same for every AI, so speed and accuracy can be compared live;
- the search score of every column, and a panel with **every evaluator's** static view of the
  current position;
- **Save game as GIF** writes the game to `slides/demo_game_<time>.gif` (git-ignored; rename the
  one you keep for the slides);
- **difficulty levels** (Easy: Naive Bayes, depth 2 · Medium: logistic regression, depth 4 ·
  Hard: MLP, depth 6) and a **Hint** button (the AI's move for your side);
- the eight engineered **features the learned models see**, with each one's permutation importance
  from `results/e2b_importance.csv` for the selected model;
- a **position code** (the columns played, e.g. `3324`) to copy a position or set one up;
- an **evaluation graph**: every evaluator's static value of each position of the game so far
  (the evaluators that are playing are shown; click a name to add or hide the others).

The learned evaluators need the final models (`models-v3`, see above).
The demo has its own small search (`demo/demo_search.py`: negamax alpha-beta with centre-first
ordering), written before the team's engine (`src/c4/search.py`) was merged. It is kept
separate on purpose: no experiment uses it, and every reported result comes from `src/c4/search.py`.

## 4. Repository layout

```
src/c4/          config, board, search, agents, features, data, tournament, plotting
src/c4/eval/     heuristic.py, fuzzy.py, learned.py  — all share eval_fn(board, mark) -> float in [-1, 1]
experiments/     one script per experiment (E0–E6), plus figure scripts
results/         CSVs + figures (committed)
data/, models/   git-ignored
tests/           pytest
```

See `CLAUDE.md` for the full plan, interface contract and schedule.
