## 5.3 Learned evaluation

<!-- Author: Bartu. Code: src/c4/features.py, experiments/exp2_train_models.py,
     experiments/train_final_models.py, src/c4/mlp.py, src/c4/eval/learned.py.
     Numbers: results/e2_models.csv, results/final_models.csv, results/e2c_model_cost.csv. -->

A learned evaluation function is a classifier that receives a board and returns a value in [−1, 1] for a given player. The search engine calls it through the same interface as the heuristic and the fuzzy evaluators, `eval_fn(board, mark)`, so the three families can be swapped without changing the search. Building one takes four steps, each implemented in one module: turning a board into features, choosing and training a model, training the network without leakage, and calling the model during play.

### 5.3.1 From board to features (`features.py`)

`board_features(board, mark)` returns 50 numbers that describe the board from the point of view of `mark`:

- **42 cell values:** +1 for `mark`'s pieces, −1 for the opponent's pieces, 0 for empty cells.
- **8 engineered features**, computed for both players where it applies: the number of open twos (a four-cell window with two own pieces and two empty cells), open threes (three own pieces and one empty cell), the difference in center-column pieces, the number of pieces on the board, and the number of immediate wins (playable cells that would complete four in a row now).

The cell values alone would ask a multilayer perceptron to rediscover what a "line of four" is, because flattening the board into a vector removes the information about which cells are neighbours (Week 11). The window features give this local structure to every model explicitly. A convolutional network could learn such patterns by itself; we left it as future work because it would require a deep-learning framework beyond the course's scikit-learn toolset and our schedule.

The 69 possible four-cell windows (24 horizontal, 21 vertical, 24 diagonal) are stored once as an index array, so all features of many boards are computed with vectorised NumPy operations and no Python loops. The same function produces the training data and the features used during play, which guarantees that a model only uses information available at prediction time (Week 7).

### 5.3.2 Models and model selection (`exp2_train_models.py`, `train_final_models.py`)

We compared seven classifiers from the course (Table 2). Hyperparameters were chosen on a sample of 1,000,000 positions drawn from the training pool only (Section 4.4): 80 % of the sample was used for a small grid search with five-fold cross-validation split by mirror group, and the configuration with the highest mean ROC-AUC was selected; the remaining 20 % gave a held-out comparison of the selected models (Section 7). The final test set took no part in this selection.

**Table 2.** Models, grids and the selected configuration (results/e2_models.csv).

| Model (course week) | Grid searched | Selected |
|---|---|---|
| Majority-class baseline (W7) | — | — |
| Gaussian Naive Bayes (W5) | `var_smoothing` ∈ {1e−6, 1e−3, 1e−2, 1e−1} | 1e−3 |
| Logistic Regression + scaling (W6) | C ∈ {0.1, 1, 10, 100, 1000} | C = 10 |
| Decision Tree (W9) | max depth ∈ {8, 10, 12, 14, 18}, min. 20 samples per leaf | depth 14 |
| Random Forest, 100 trees (W9) | max depth ∈ {16, 24, 32}, min. 5 samples per leaf | depth 32 |
| Histogram Gradient Boosting (W9) | iterations ∈ {500, 1000, 2000}, leaves ∈ {31, 63}, early stopping | 500, 63 leaves |
| Multilayer Perceptron (W10) | hidden layers ∈ {128-64, 256-128, 256-128-64, 512-256-128, 512-256-128-64} | 512-256-128-64 |

With the selected configurations, the final models were retrained on the whole training pool of 8,785,123 positions. Four of them enter the tournament: Naive Bayes, Logistic Regression, Histogram Gradient Boosting (the most accurate tree model) and the MLP. The Random Forest was left out because it was both less accurate than gradient boosting and the slowest model per prediction (1.9 ms per position, against 1.0 ms for gradient boosting and under 0.1 ms for the other models; model time only, results/e2_models.csv), which would cost search depth in every game.

### 5.3.3 Training the network without leakage (`mlp.py`)

The MLP has four hidden layers of 512, 256, 128 and 64 ReLU units (198,657 parameters; results/e2c_model_cost.csv) and is trained with Adam and an L2 penalty of 1e−4 (Week 10). Training stops early when the accuracy on a held-out tenth of the training data has not improved by more than 1e−4 for ten epochs, and the weights of the best epoch are kept. scikit-learn chooses this held-out tenth at random, which can put a position in the training part and its mirror image in the validation part, the same leakage as in Section 4.4. Our class `GroupedEarlyStoppingMLP` therefore splits the early-stopping data by mirror group; it recovers the groups from the 42 cell features themselves, fits the feature scaling on the training part only (Week 7), and trains one epoch at a time. A team review of the code pointed out this risk, and the final MLP was retrained with the corrected procedure.

### 5.3.4 Using a model during play (`learned.py`)

All models are trained from the point of view of the side to move. Using one perspective keeps every one of the 8.8 million positions in a single training set, instead of splitting them between a first-player and a second-player model. During play, `LearnedEval` keeps this convention and uses the zero-sum property of the game for the other player (simplified from `learned.py`):

```python
def __call__(self, board, mark):
    mover = int(data.side_to_move(board[None])[0])          # who is to move on this board
    x = features.board_features(board, mover)[None]          # same features as in training
    value = 2.0 * self.model.predict_proba(x)[0, self._win_col] - 1.0   # P(win) − P(loss)
    return value if mark == mover else -value                # zero-sum: flip for the other player
```

Because P(loss) = 1 − P(win) for a binary target, `2·P(win) − 1` equals P(win) − P(loss) and always lies in [−1, 1], the range required by the search engine. When a model file is loaded, `LearnedEval` also checks that the model was trained on the current feature list, so a model can never be used with features it was not trained on.

A model audit before the tournament showed that the MLP does not always give a position and its mirror image the same value: the signs disagree on 3.8 % of the asymmetric test positions, and after the first move it scored column 2 at +0.87 but the mirror move, column 4, at +0.12 (results/e2d_evaluators.csv, results/e2d_opening.csv). `LearnedEval` therefore evaluates the board and its mirror image in a single model call and returns the average (`mirror_average=True`, the default). The evaluation becomes symmetric by construction, which is the prediction-time counterpart of mirror augmentation (Week 11), and part of the label noise the network has learned averages out.

One engineering detail matters for game play. For a single position, scikit-learn may start a pool of parallel threads for each prediction, and starting the pool takes longer than the prediction itself. Alpha-beta evaluates one leaf at a time, so `LearnedEval` limits the numerical libraries to a single thread. Section 7 compares the resulting cost of one evaluation with the accuracy of each model.
