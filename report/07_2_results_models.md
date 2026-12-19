## 7.2 Learned evaluation models

<!-- Author: Bartu. Numbers: results/e2_models.csv (E2), results/e3_learning_curve.csv (E3),
     results/e4_leakage.csv (E4), results/e2b_*.csv (final-model diagnostics),
     results/e2c_*.csv (validation curves, cost), results/e2_errors.csv (E2 MLP errors). -->

This section answers RQ2: which learned model ranks positions best, and whether a large dataset helps. Because alpha-beta only compares leaf values with each other, the ranking quality of a model matters more than the accuracy of its hard win/loss decisions; we therefore use ROC-AUC as the main metric and report accuracy and macro-F1 alongside it.

### 7.2.1 Model comparison (E2)

**Table 3.** Mirror-grouped five-fold cross-validation and held-out comparison on a 1M sample of the training pool (results/e2_models.csv).

| Model | CV ROC-AUC (mean ± sd) | Test ROC-AUC | Test accuracy | Test macro-F1 |
|---|---|---|---|---|
| MLP 512-256-128-64 | 0.9814 ± 0.0002 | **0.9828** | **0.933** | **0.916** |
| Hist. Gradient Boosting | 0.9760 ± 0.0003 | 0.9753 | 0.919 | 0.898 |
| Random Forest | 0.9676 ± 0.0002 | 0.9679 | 0.905 | 0.880 |
| Logistic Regression | 0.9589 ± 0.0004 | 0.9589 | 0.896 | 0.868 |
| Decision Tree | 0.9522 ± 0.0002 | 0.9531 | 0.887 | 0.857 |
| Gaussian Naive Bayes | 0.9009 ± 0.0008 | 0.9009 | 0.749 | 0.731 |
| Majority-class baseline | 0.5000 | 0.5000 | 0.724 | 0.420 |

Every learned model ranks positions far better than the baseline, and the MLP is best on every metric. The more flexible models (MLP, gradient boosting) can represent interactions between features that a linear model cannot, while Naive Bayes suffers from its independence assumption: open threes and immediate wins describe the same threat from different angles. Cross-validation and held-out scores differ by at most 0.0015, which indicates that model selection was not optimistic. The baseline shows why accuracy alone is misleading here: by always predicting *win* it reaches 72.4 % accuracy while being unable to rank any position (ROC-AUC 0.5). Naive Bayes shows the reverse case: it ranks reasonably well (ROC-AUC 0.90) but its accuracy at the 0.5 threshold is barely above the baseline, because its probabilities are poorly calibrated (Section 7.2.4).

### 7.2.2 Does more data help? (E3)

![Figure 2](../results/figures/f3_learning_curve.png)

**Figure 2.** Learning curves on the fixed test set of 214,876 positions: test ROC-AUC (solid) and training ROC-AUC (dashed) against the number of training positions; sizes up to 100k are averaged over three samples (results/e3_learning_curve.csv).

Logistic Regression stops improving after about 10,000 positions (test ROC-AUC 0.958 at 10k, 0.959 at 8.8M), and its training and test scores are almost equal. The MLP behaves very differently: with 1,000 positions it fits the training data much better than the test data (0.978 against 0.911), and as the data grow this gap closes while the test score keeps rising, to 0.994 with all 8.8M positions. In bias–variance terms (Week 7), the linear model is limited by bias: it has learned all it can represent, and more data cannot change that. The MLP is limited by variance on small data, where it memorises, and more data forces it to learn patterns that generalise. The answer to RQ2 is therefore conditional: the large dataset pays off, but only for a high-capacity model, which is where the choice of the 10M dataset shows its value. Validation curves confirm the picture from the other direction: a decision tree generalises best at depth 14 and gets worse when grown deeper (validation ROC-AUC 0.9531 against 0.9482 without a depth limit), while the MLP keeps improving with size up to 512-256-128-64 and then levels off (results/e2c_validation_curve.csv).

### 7.2.3 How much does a leaky split inflate the scores? (E4)

![Figure 3](../results/figures/f4_leakage.png)

**Figure 3.** Left: cross-validation ROC-AUC minus the ROC-AUC on an untouched hold-out set, for four protocols (red, hatched: mirror augmentation before a random KFold split, the leaky protocol; blue: augmentation with GroupKFold, the correct one). Right: validation accuracy of the leaky protocol, split by whether the row's mirror image was in the training fold (results/e4_leakage.csv).

When the mirror augmentation is applied before splitting and rows are assigned to folds at random, cross-validation overstates the real score: by 0.0034 ROC-AUC for the decision tree, 0.0012 for the random forest and the MLP, 0.0010 for gradient boosting and 0.0004 for Logistic Regression. With mirror-grouped splits the gap stays between 0.0003 and 0.0006 for every model, which is within the noise of a single hold-out set. The leak is small because a mirror image is not a copy of a row in feature space: the 42 cell features change places and only the 8 engineered features stay the same, so only models that can memorise individual positions profit from it. The effect is real but model-dependent and could not have been predicted in advance; the grouped protocol is the safeguard that makes all other results in this section trustworthy.

### 7.2.4 What did the models learn, and can their probabilities be trusted?

These diagnostics use the four final models on the final test set (results/e2b_metrics.csv, e2b_calibration.csv, e2b_importance.csv).

- **Feature importance (Weeks 9 and 14).** Shuffling `my_immediate_wins` lowers the test ROC-AUC by 0.24 to 0.32 in every model, far more than any other feature. The MLP relies on the raw cells almost three times as much as the other models (a drop of 0.175 against 0.03 to 0.06 for the other models when all 42 cells are shuffled together), which suggests that it learns board patterns beyond the engineered features and helps explain why it is the most accurate model. Importance describes what a fitted model uses, not what causes a win, and correlated features can mask each other.
- **Calibration (Weeks 7 and 14).** The MLP's probabilities are well calibrated (expected calibration error 0.003, Brier score 0.027), whereas Naive Bayes is strongly over-confident (expected calibration error 0.197): its independence assumption counts the same evidence several times. Since alpha-beta only uses the order of leaf values, poor calibration should matter less for play than poor ranking.
- **Where the errors are.** The errors of the E2 MLP concentrate on positions whose label is uncertain: 42.3 % error when |score| ≤ 0.1 against 0.8 % when |score| > 0.9 (results/e2_errors.csv). Combined with the label noise described in Section 4.5, this suggests that much of the remaining error comes from the data rather than from the model.

### 7.2.5 All evaluators on one yardstick (E2d)

![Figure 4](../results/figures/f2d_evaluators.png)

**Figure 4.** Ranking quality on the final test set against the time of one evaluation, for every evaluator the search engine can use; marker shape shows the family, and each evaluator keeps the same colour in every figure (results/e2d_evaluators.csv).

Before the tournament we scored the hand-crafted and fuzzy evaluators with the same labels as the learned models. They were not designed to predict these labels, so the comparison measures how well their scores order positions like the data does. The learned models rank far better (MLP 0.995, Logistic Regression 0.959) than the heuristic (0.836) and the fuzzy evaluators (Mamdani and Sugeno both 0.825). The first fuzzy version looked only at open threes and scored exactly zero on 37.5 % of the test positions, ties that the search cannot break; adding centre control and open twos as positional inputs (Section 5.2) cut this to 4.3 %, as rare as for the heuristic (4.2 %), and raised the ROC-AUC from 0.814 (Mamdani) and 0.799 (Sugeno) (results/e2d_evaluators_fuzzy_v1.csv). The cost points the other way: one heuristic evaluation takes about 8 µs, the fuzzy ones about 13–15 µs and the MLP about 170 µs. Averaging the MLP over the board and its mirror image (Section 5.3.4) raised its test ROC-AUC from 0.9940 to 0.9946 for about 35 µs more per call. A check of the opening moves shows what the MLP has learned: after the first move it rates the centre column highest (+1.00), the two neighbouring columns next (+0.50 each) and the outer columns lowest (−0.98), the same order as the solved game, in which only the centre wins for the first player and the neighbouring columns lead to a draw (Allis, 1988).

The final MLP is therefore the most accurate and the best-calibrated learned evaluator, and one call costs about as much as Logistic Regression (about 170 µs each) and a quarter of gradient boosting (about 630 µs), but about twenty times as much as the heuristic. Whether its better judgement outweighs the deeper search the heuristic can afford in the same time is exactly what the tournament in Section 7.3 tests (RQ3).
