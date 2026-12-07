"""Tests for the helpers of experiments/exp2b_model_diagnostics.py."""

import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "experiments"))
from exp2b_model_diagnostics import (  # noqa: E402
    expected_calibration_error,
    permutation_importance,
    reliability_table,
    threshold_metrics,
)


def test_threshold_metrics_match_the_week7_worked_example():
    # W7 slide 19/20: TN = 21, FP = 4, FN = 3, TP = 12 (positive = 1)
    y = np.array([0] * 25 + [1] * 15)
    p = np.array([0.1] * 21 + [0.9] * 4 + [0.1] * 3 + [0.9] * 12)
    m = threshold_metrics(y, p)
    assert (m["tn"], m["fp"], m["fn"], m["tp"]) == (21, 4, 3, 12)
    assert m["accuracy"] == pytest.approx(0.825)
    assert m["precision"] == pytest.approx(0.75)
    assert m["recall"] == pytest.approx(0.80)
    assert m["specificity"] == pytest.approx(0.84)
    assert m["f1"] == pytest.approx(24 / 31)
    assert m["balanced_accuracy"] == pytest.approx(0.82)


def test_reliability_table_of_a_calibrated_predictor_is_close_to_the_diagonal():
    rng = np.random.default_rng(0)
    p = rng.uniform(size=200_000)
    y = (rng.uniform(size=p.size) < p).astype(int)  # wins happen with exactly probability p
    table = reliability_table(y, p)
    assert table["n"].sum() == p.size
    assert np.allclose(table["mean_predicted"], table["observed_win_share"], atol=0.01)
    assert expected_calibration_error(table) < 0.01


def test_overconfident_predictor_has_a_large_calibration_error():
    rng = np.random.default_rng(1)
    y = rng.integers(0, 2, size=10_000)
    p = np.where(y == 1, 0.99, 0.01)
    p[:2_000] = 1 - p[:2_000]  # 20 % confidently wrong
    assert expected_calibration_error(reliability_table(y, p)) > 0.15


def test_permutation_importance_finds_the_only_useful_feature():
    rng = np.random.default_rng(2)
    X = rng.normal(size=(4_000, 3))
    y = (X[:, 1] > 0).astype(int)

    def predict_proba(Z):
        p = 1 / (1 + np.exp(-5 * Z[:, 1]))
        return np.column_stack([1 - p, p])

    imp = permutation_importance(predict_proba, X, y, {"a": [0], "b": [1], "c": [2]}, repeats=3, seed=0)
    imp = imp.set_index("feature")["importance_mean"]
    assert imp["b"] > 0.4
    assert abs(imp["a"]) < 1e-9 and abs(imp["c"]) < 1e-9
