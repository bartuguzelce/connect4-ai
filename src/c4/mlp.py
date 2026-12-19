"""MLP with early stopping on a MIRROR-GROUPED validation split (team review of PR #2, 14 Dec).

scikit-learn's MLPClassifier(early_stopping=True) holds out a RANDOM 10 % of the training rows to
decide when to stop. With Connect Four data that split can put a position in the training part
and its mirror image in the validation part, so the stopping signal is measured on rows the
network has, in effect, already seen (the same leakage E4 measures, W7.18).

GroupedEarlyStoppingMLP does the same job with the split done by mirror group:
  1. The mirror group of each row is computed from the row itself: the first 42 features are the
     board cells from the side to move's view (c4.features), so a position and its mirror image
     have mirrored cell grids and the same canonical form (data.mirror_group_ids). No extra
     argument is needed, so the estimator works unchanged inside GridSearchCV, cross_val_score...
  2. 10 % of the GROUPS are held out for early stopping.
  3. The feature scaler (StandardScaler) is fitted on the training part only (W7.5).
  4. Training runs one epoch at a time (MLPClassifier.partial_fit, Adam, shuffled mini-batches),
     and validation accuracy is measured after every epoch, as scikit-learn does internally.
     partial_fit re-creates its random generator from `random_state` on EVERY call, so an integer
     seed would give every epoch the same mini-batch order. The inner network therefore gets one
     RandomState object, which keeps advancing: a new shuffle each epoch, as in MLPClassifier.fit.
  5. Same stopping rule as scikit-learn: stop when validation accuracy has not improved by more
     than `tol` for more than `n_iter_no_change` epochs; keep the weights of the best epoch.

The fitted object exposes predict_proba / predict / classes_ like any classifier, plus
loss_curve_, validation_scores_, best_validation_score_, n_iter_ and best_epoch_ (W10.28).
"""

from __future__ import annotations

import copy

import numpy as np
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.model_selection import GroupShuffleSplit
from sklearn.neural_network import MLPClassifier
from sklearn.preprocessing import StandardScaler

from c4 import config, data

N_CELL_FEATURES = config.ROWS * config.COLS  # features 0..41 = board cells (c4.features)


def mirror_groups_from_features(X: np.ndarray) -> np.ndarray:
    """Mirror-group id per row, from the 42 cell features (+1 own / -1 opponent / 0 empty)."""
    cells = np.rint(np.asarray(X)[:, :N_CELL_FEATURES]).astype(np.int8)
    return data.mirror_group_ids(cells.reshape(-1, config.ROWS, config.COLS))


class GroupedEarlyStoppingMLP(ClassifierMixin, BaseEstimator):
    """StandardScaler + MLPClassifier, early stopping on a mirror-grouped validation split."""

    def __init__(self, hidden_layer_sizes=(100,), alpha=1e-4, learning_rate_init=1e-3,
                 batch_size="auto", max_iter=200, validation_fraction=0.1, n_iter_no_change=10,
                 tol=1e-4, random_state=None):
        self.hidden_layer_sizes = hidden_layer_sizes
        self.alpha = alpha
        self.learning_rate_init = learning_rate_init
        self.batch_size = batch_size
        self.max_iter = max_iter
        self.validation_fraction = validation_fraction
        self.n_iter_no_change = n_iter_no_change
        self.tol = tol
        self.random_state = random_state

    def fit(self, X, y):
        X = np.asarray(X, dtype=np.float32)
        y = np.asarray(y)
        groups = mirror_groups_from_features(X)
        split = GroupShuffleSplit(n_splits=1, test_size=self.validation_fraction,
                                  random_state=self.random_state)
        tr, va = next(split.split(X, y, groups))
        self.scaler_ = StandardScaler().fit(X[tr])
        X_tr, X_va = self.scaler_.transform(X[tr]), self.scaler_.transform(X[va])
        y_tr, y_va = y[tr], y[va]
        classes = np.unique(y)

        rng = np.random.RandomState(self.random_state)  # one generator for all epochs (see 4.)
        self.mlp_ = MLPClassifier(hidden_layer_sizes=self.hidden_layer_sizes, alpha=self.alpha,
                                  learning_rate_init=self.learning_rate_init,
                                  batch_size=self.batch_size, shuffle=True, random_state=rng)
        self.loss_curve_, self.validation_scores_ = [], []
        best, best_weights, no_improvement = -np.inf, None, 0
        for epoch in range(1, self.max_iter + 1):
            self.mlp_.partial_fit(X_tr, y_tr, classes=classes)  # one pass over shuffled mini-batches
            score = float(np.mean(self.mlp_.predict(X_va) == y_va))
            self.loss_curve_.append(float(self.mlp_.loss_))
            self.validation_scores_.append(score)
            no_improvement = no_improvement + 1 if score < best + self.tol else 0
            if score > best:
                best = score
                self.best_epoch_ = epoch
                best_weights = (copy.deepcopy(self.mlp_.coefs_), copy.deepcopy(self.mlp_.intercepts_))
            if no_improvement > self.n_iter_no_change:
                break
        self.mlp_.coefs_, self.mlp_.intercepts_ = best_weights  # keep the best epoch's weights
        self.n_iter_ = epoch
        self.best_validation_score_ = best
        self.n_validation_ = len(va)
        self.validation_index_ = va  # rows used for early stopping (for checks)
        self.classes_ = self.mlp_.classes_
        return self

    def predict_proba(self, X):
        return self.mlp_.predict_proba(self.scaler_.transform(np.asarray(X, dtype=np.float32)))

    def predict(self, X):
        return self.classes_[np.argmax(self.predict_proba(X), axis=1)]
