"""Tests for c4.mlp (mirror-grouped early stopping) and data.final_split."""

import numpy as np
from sklearn.base import clone
from sklearn.model_selection import GridSearchCV, GroupKFold

from c4 import data, features
from c4.mlp import GroupedEarlyStoppingMLP, mirror_groups_from_features


def random_positions(n, seed=0):
    rng = np.random.default_rng(seed)
    out = []
    for _ in range(n):
        b = np.zeros((6, 7), dtype=np.int8)
        player = 1
        for _ in range(rng.integers(2, 25)):
            col = rng.choice([c for c in range(7) if b[0, c] == 0])
            b[max(r for r in range(6) if b[r, col] == 0), col] = player
            player = 3 - player
        out.append(b)
    return np.stack(out)


def toy_data(n=600, seed=0):
    """Positions plus their mirror images, features and a learnable label."""
    boards, = data.mirror_augment(random_positions(n, seed))[:1]
    marks = data.side_to_move(boards)
    X = features.features_batch(boards, marks)
    name = features.FEATURE_NAMES.index
    y = (X[:, name("my_open2")] + X[:, name("my_open3")] >= X[:, name("opp_open2")] + X[:, name("opp_open3")])
    return boards, X, y.astype(int)


def test_groups_from_features_match_groups_from_boards():
    boards, X, _ = toy_data()
    from_features = mirror_groups_from_features(X)
    from_boards = data.mirror_group_ids(boards)
    # same partition of rows (ids may be numbered differently)
    pairs = set(zip(from_features.tolist(), from_boards.tolist()))
    assert len(pairs) == len(set(from_features.tolist())) == len(set(from_boards.tolist()))


def test_early_stopping_validation_never_splits_a_mirror_pair():
    _, X, y = toy_data()
    model = GroupedEarlyStoppingMLP(hidden_layer_sizes=(8,), max_iter=30, random_state=0).fit(X, y)
    groups = mirror_groups_from_features(X)
    val = np.zeros(len(X), bool)
    val[model.validation_index_] = True
    assert not set(groups[val]) & set(groups[~val])
    assert 0 < model.n_validation_ < len(X)


def test_best_epoch_weights_are_kept():
    _, X, y = toy_data(seed=1)
    model = GroupedEarlyStoppingMLP(hidden_layer_sizes=(8,), max_iter=40, n_iter_no_change=3,
                                    random_state=0).fit(X, y)
    assert model.best_validation_score_ == max(model.validation_scores_)
    assert model.validation_scores_[model.best_epoch_ - 1] == model.best_validation_score_
    va = model.validation_index_
    assert np.mean(model.predict(X[va]) == y[va]) == model.best_validation_score_
    assert len(model.loss_curve_) == model.n_iter_
    p = model.predict_proba(X)
    assert p.shape == (len(X), 2) and np.allclose(p.sum(axis=1), 1)


def test_works_inside_grid_search_like_any_estimator():
    boards, X, y = toy_data(seed=2)
    clone(GroupedEarlyStoppingMLP(hidden_layer_sizes=(4,)))
    search = GridSearchCV(GroupedEarlyStoppingMLP(max_iter=5, random_state=0),
                          {"hidden_layer_sizes": [(4,), (8,)]}, cv=GroupKFold(3), scoring="roc_auc")
    search.fit(X, y, groups=data.mirror_group_ids(boards))
    assert search.best_params_["hidden_layer_sizes"] in [(4,), (8,)]


def test_final_split_keeps_mirror_groups_together_and_is_reproducible():
    boards, _, _ = toy_data(n=400, seed=3)
    groups = data.mirror_group_ids(boards)
    pool, test = data.final_split(groups, test_groups=50)
    assert len(set(groups[test])) == 50
    assert not set(groups[pool]) & set(groups[test])
    assert len(pool) + len(test) == len(groups)
    pool2, test2 = data.final_split(groups, test_groups=50)
    assert np.array_equal(test, test2) and np.array_equal(pool, pool2)


def test_each_epoch_gets_a_new_minibatch_order():
    """partial_fit re-seeds an integer random_state on every call; a RandomState object advances."""
    from sklearn.utils import shuffle

    _, X, y = toy_data(seed=4)
    model = GroupedEarlyStoppingMLP(hidden_layer_sizes=(4,), max_iter=3, random_state=0).fit(X, y)
    rng = model.mlp_.random_state
    assert isinstance(rng, np.random.RandomState)
    idx = np.arange(50)
    assert not np.array_equal(shuffle(idx, random_state=rng), shuffle(idx, random_state=rng))
