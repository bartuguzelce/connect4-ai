## 7.2 Learned evaluation models

<!-- Author: Bartu. Numbers: results/e2_models.csv (E2), results/e3_learning_curve.csv (E3),
     results/e4_leakage.csv (E4), results/e2b_*.csv (final-model diagnostics),
     results/e2_errors.csv (E2 MLP errors), results/e2d_*.csv (all evaluators).
     Table and figure numbers are provisional; the editor renumbers them. -->

RQ2 asks which learned model ranks positions best and whether a large dataset helps. Alpha-beta only compares leaf values with each other, so a model's ranking quality matters more than its hard win/loss decisions; ROC-AUC is therefore the main metric.

### Model comparison (E2)

**Table 1.** Selected setting, mirror-grouped five-fold cross-validation and held-out scores on a 1M sample of the training pool (results/e2_models.csv).

| Model (selected setting) | CV ROC-AUC | Test ROC-AUC | Test accuracy | Test macro-F1 |
|---|---|---|---|---|
| MLP (512-256-128-64) | 0.9814 ± 0.0002 | **0.9828** | **0.933** | **0.916** |
| Hist. Gradient Boosting (500 iterations, 63 leaves) | 0.9760 ± 0.0003 | 0.9753 | 0.919 | 0.898 |
| Random Forest (depth 32) | 0.9676 ± 0.0002 | 0.9679 | 0.905 | 0.880 |
| Logistic Regression (C = 10) | 0.9589 ± 0.0004 | 0.9589 | 0.896 | 0.868 |
| Decision Tree (depth 14) | 0.9522 ± 0.0002 | 0.9531 | 0.887 | 0.857 |
| Gaussian Naive Bayes (smoothing 1e−3) | 0.9009 ± 0.0008 | 0.9009 | 0.749 | 0.731 |
| Majority-class baseline | 0.5000 | 0.5000 | 0.724 | 0.420 |

The MLP is best on every metric, and every model ranks positions far better than the baseline, which is 72.4 % accurate by always predicting *win* but cannot rank any position (ROC-AUC 0.5). Naive Bayes shows the opposite case: it ranks reasonably (0.90), but its accuracy is barely above the baseline. Its independence assumption counts the same threat twice, through open threes and immediate wins, which makes its probabilities over-confident (expected calibration error 0.197, against 0.003 for the final MLP; results/e2b_metrics.csv). Cross-validation and held-out scores differ by at most 0.0014, so model selection was not optimistic.

### Does more data help? (E3)

![Figure 2](../results/figures/f3_learning_curve.png)

**Figure 2.** Test ROC-AUC (solid) and training ROC-AUC (dashed) against the number of training positions, on the fixed test set of 214,876 positions; sizes up to 100k are averaged over three samples (results/e3_learning_curve.csv).

Logistic Regression stops improving after about 10,000 positions (0.958 at 10k, 0.959 at 8.8M), with training and test scores almost equal: it is limited by bias. The MLP overfits small samples (training 0.978, test 0.911 at 1,000 positions); as the data grow the gap closes and the test score keeps rising, to 0.994 with all 8.8M positions: it is limited by variance (Week 7). The answer to RQ2 is therefore conditional: the 10M dataset pays off, but only for a model with enough capacity to use it.

### How much does a leaky split inflate the scores? (E4)

![Figure 3](../results/figures/f4_leakage.png)

**Figure 3.** Left: cross-validation ROC-AUC minus the ROC-AUC on an untouched hold-out set, for four protocols (red, hatched: mirror augmentation before a random KFold split; blue: augmentation with GroupKFold). Right: validation accuracy of the leaky protocol, split by whether the row's mirror image was in the training fold (results/e4_leakage.csv).

Augmenting with mirror images before a random split overstates the cross-validation ROC-AUC by 0.0034 for the decision tree and by 0.0004 to 0.0012 for the other models; with grouped splits the gap stays between 0.0003 and 0.0006, within the noise of one hold-out set. The leak is small because a mirror image is not a copy in feature space (the 42 cell features change places), so only a model that memorises positions profits from it. Its size could not be predicted in advance, and the grouped protocol is what makes the other results trustworthy.

### What the models learned

Shuffling `my_immediate_wins` lowers the test ROC-AUC of every final model by 0.24 to 0.32, more than any other feature (results/e2b_importance.csv). The MLP relies on the raw cells about three times as much as the other models (a drop of 0.175 against 0.03 to 0.06 when all 42 cells are shuffled), which suggests that it learns board patterns beyond the engineered features. Its errors concentrate where the labels are uncertain: 42.3 % when |score| ≤ 0.1 against 0.8 % when |score| > 0.9 (results/e2_errors.csv), so much of the remaining error comes from label noise (Section 4.3).

### All evaluators on one yardstick (E2d)

![Figure 4](../results/figures/f2d_evaluators.png)

**Figure 4.** Ranking quality on the final test set against the time of one evaluation, for every evaluator the engine can use; marker shape shows the family, and each evaluator keeps one colour in every figure (results/e2d_evaluators.csv).

Scored with the same labels, the learned models rank far better (MLP 0.995, Logistic Regression 0.959) than the heuristic (0.836) and the fuzzy evaluators (0.825 each, up from 0.814 and 0.799 before positional inputs were added in Section 5.2; results/e2d_evaluators_fuzzy_v1.csv). The cost points the other way: one call takes about 8 µs for the heuristic, 13–15 µs for a fuzzy evaluator, 170 µs for the MLP and 630 µs for gradient boosting. The MLP also orders the first moves like the solved game: centre highest (+1.00), the neighbouring columns next (+0.50) and the outer columns lowest (−0.98) (results/e2d_opening.csv; Allis, 1988). Whether its better judgement beats the deeper search that a cheaper evaluator affords in the same time is the tournament's question (Section 7.3, RQ3).
