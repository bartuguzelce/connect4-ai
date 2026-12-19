## 5.3 Learned evaluation

<!-- Author: Bartu. Code: src/c4/features.py, experiments/exp2_train_models.py,
     experiments/train_final_models.py, src/c4/mlp.py, src/c4/eval/learned.py.
     Numbers: results/e2_models.csv, results/e2c_model_cost.csv, results/e2d_evaluators.csv. -->

A learned evaluator is a classifier wrapped in the engine's interface `eval_fn(board, mark)`, so it replaces the heuristic or a fuzzy evaluator without any change to the search. Four modules build it.

**From board to features (`features.py`).** `board_features(board, mark)` returns 50 numbers from `mark`'s point of view: the 42 cells (+1 own piece, −1 opponent, 0 empty) and 8 engineered features for both players where it applies: open twos and threes (four-cell windows with two or three own pieces and the rest empty), the difference in centre-column pieces, the number of pieces, and the number of immediate wins. A flattened board hides which cells are neighbours (Week 11), so the window features give this local structure to every model; a convolutional network could learn it by itself and is left as future work. The 69 windows are stored once as an index array, so the features of millions of boards are computed with vectorised NumPy operations. The same function builds the training data and the features used during play, so no model can use information that is unavailable at prediction time (Week 7).

**Models and selection (`exp2_train_models.py`, `train_final_models.py`).** We compared seven classifiers from the course, from a majority-class baseline to a multilayer perceptron (Table 1, Section 7.2). For each, a small grid was searched on a sample of 1,000,000 pool positions with five-fold cross-validation split by mirror group, and the setting with the best mean ROC-AUC was kept. The four models used in the tournament, Naive Bayes, Logistic Regression, Histogram Gradient Boosting (the best tree model) and the MLP, were then retrained on all 8,785,123 pool positions. The Random Forest was left out: it was less accurate than gradient boosting and the slowest per prediction (1.9 ms per position, results/e2_models.csv), which would cost search depth in every game.

**Leak-free early stopping (`mlp.py`).** The MLP has four ReLU layers of 512, 256, 128 and 64 units (198,657 parameters) and is trained with Adam and an L2 penalty of 1e−4 (Week 10). It stops when the accuracy on a held-out tenth of its training data has not improved for ten epochs, and keeps the best epoch. scikit-learn picks that tenth at random, which can put a position in training and its mirror image in validation. Our `GroupedEarlyStoppingMLP` splits it by mirror group instead and fits the feature scaling on the training part only (Week 7). A team code review found this risk, and the final MLP was retrained with the fix.

**Using a model during play (`learned.py`).** Every model learns from the side to move's view. `LearnedEval` keeps this convention and flips the sign for the other player, which is valid because the game is zero-sum (simplified from `learned.py`):

```python
def __call__(self, board, mark):
    mover = side_to_move(board)                                  # who is to move on this board
    boards = np.stack([board, board[:, ::-1]])                   # the board and its mirror image
    p_win = self.model.predict_proba(features_batch(boards, mover))[:, self.win_col]
    value = float(np.mean(2.0 * p_win - 1.0))                    # P(win) - P(loss), averaged
    return value if mark == mover else -value                    # flip for the other player
```

For a binary target `2·P(win) − 1` equals P(win) − P(loss) and lies in [−1, 1], the range the search expects. The board and its mirror image are scored in one call because an audit showed that the trained MLP alone is not symmetric: it gives them opposite signs on 3.8 % of the test positions (results/e2d_evaluators.csv). Averaging makes the evaluation symmetric by construction, the prediction-time counterpart of mirror augmentation (Week 11). `LearnedEval` also limits the numerical libraries to one thread, because for a single position starting a thread pool takes longer than the prediction itself.
