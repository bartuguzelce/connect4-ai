"""Tests for c4.eval.learned.LearnedEval.

A tiny model is trained inside the test (no downloaded data needed). An extra test uses the
real final model when models/final_mlp.joblib exists.
"""

import joblib
import numpy as np
import pytest
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from c4 import config, data, features
from c4.eval.learned import LearnedEval


def random_positions(n, seed=0):
    rng = np.random.default_rng(seed)
    out = []
    for _ in range(n):
        b = np.zeros((6, 7), dtype=np.int8)
        player = 1
        for _ in range(rng.integers(1, 25)):
            col = rng.choice([c for c in range(7) if b[0, c] == 0])
            b[max(r for r in range(6) if b[r, col] == 0), col] = player
            player = 3 - player
        out.append(b)
    return np.stack(out)


@pytest.fixture(scope="module")
def tiny_model_path(tmp_path_factory):
    """LR trained on a toy label: 'win' if the mover has more open threes than the opponent."""
    boards = random_positions(400)
    movers = data.side_to_move(boards)
    X = features.features_batch(boards, movers)
    name = features.FEATURE_NAMES.index
    y = (X[:, name("my_open3")] + X[:, name("my_open2")] > X[:, name("opp_open3")] + X[:, name("opp_open2")])
    model = make_pipeline(StandardScaler(), LogisticRegression()).fit(X, y.astype(int))
    path = tmp_path_factory.mktemp("models") / "tiny.joblib"
    joblib.dump({"model": model, "feature_names": features.FEATURE_NAMES, "classes": [0, 1]}, path)
    return path


def test_value_is_two_p_win_minus_one_for_the_mover(tiny_model_path):
    ev = LearnedEval(tiny_model_path, single_thread=False, mirror_average=False)
    b = random_positions(1, seed=5)[0]
    mover = int(data.side_to_move(b[None])[0])
    p = ev.model.predict_proba(features.board_features(b, mover)[None])[0, 1]
    assert ev(b, mover) == pytest.approx(2 * p - 1)
    assert -1.0 <= ev(b, mover) <= 1.0


def test_mirror_average_is_the_mean_of_board_and_mirror(tiny_model_path):
    raw = LearnedEval(tiny_model_path, single_thread=False, mirror_average=False)
    sym = LearnedEval(tiny_model_path, single_thread=False)
    for b in random_positions(20, seed=11):
        mover = int(data.side_to_move(b[None])[0])
        expected = (raw(b, mover) + raw(b[:, ::-1], mover)) / 2
        assert sym(b, mover) == pytest.approx(expected, abs=1e-6)
        assert sym(b, 1) == pytest.approx(sym(np.ascontiguousarray(b[:, ::-1]), 1), abs=1e-6)  # symmetric
        assert -1.0 <= sym(b, mover) <= 1.0


def test_other_mark_gets_the_negated_value(tiny_model_path):
    ev = LearnedEval(tiny_model_path, single_thread=False)
    for b in random_positions(20, seed=9):
        assert ev(b, 1) == pytest.approx(-ev(b, 2))


def test_batch_matches_single_calls(tiny_model_path):
    ev = LearnedEval(tiny_model_path, single_thread=False)
    boards = random_positions(30, seed=3)
    marks = np.where(np.arange(30) % 2 == 0, 1, 2)
    batch = ev.evaluate_batch(boards, marks)
    single = [ev(b, m) for b, m in zip(boards, marks)]
    # float32 features: batch and single-row matrix products may round differently (~1e-7)
    np.testing.assert_allclose(batch, single, atol=1e-5)


def test_rejects_a_model_trained_on_other_features(tmp_path, tiny_model_path):
    bundle = joblib.load(tiny_model_path)
    bundle["feature_names"] = bundle["feature_names"][:-1] + ["something_else"]
    bad = tmp_path / "bad.joblib"
    joblib.dump(bundle, bad)
    with pytest.raises(ValueError):
        LearnedEval(bad, single_thread=False)


FINAL_MLP = config.MODELS_DIR / "final_mlp.joblib"


@pytest.mark.skipif(not FINAL_MLP.exists(), reason="final model not trained on this machine")
def test_final_model_sees_an_immediate_win():
    ev = LearnedEval(FINAL_MLP, single_thread=False)
    b = np.zeros((6, 7), dtype=np.int8)
    b[5, 0:3] = 1  # player 1: three on the bottom row, column 3 wins
    b[5, 5:7] = 2
    b[4, 6] = 2  # 3 pieces each -> player 1 to move
    assert ev(b, 1) > 0.9
    assert ev(b, 2) < -0.9
