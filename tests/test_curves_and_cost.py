"""Tests for the helpers of experiments/exp2c_curves_and_cost.py."""

import sys
import warnings
from pathlib import Path

import numpy as np
from sklearn.exceptions import ConvergenceWarning
from sklearn.neural_network import MLPClassifier

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "experiments"))
from exp2c_curves_and_cost import label, mlp_cost  # noqa: E402


def test_mlp_cost_counts_weights_and_biases():
    rng = np.random.default_rng(0)
    X, y = rng.normal(size=(200, 50)), rng.integers(0, 2, size=200)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", ConvergenceWarning)
        mlp = MLPClassifier(hidden_layer_sizes=(8, 4), max_iter=5, random_state=0).fit(X, y)
    cost = mlp_cost(mlp)
    weights = 50 * 8 + 8 * 4 + 4 * 1  # binary output = one unit
    biases = 8 + 4 + 1
    assert cost["architecture"] == "50-8-4-1"
    assert cost["macs_per_position"] == weights
    assert cost["parameters"] == weights + biases
    assert cost["fp32_mb"] == (weights + biases) * 4 / 1e6


def test_week10_slide29_example_parameter_count():
    # W10 slide 29: 784 -> 128 -> 64 -> 10 has 109,386 parameters
    layers = [784, 128, 64, 10]
    params = sum(a * b + b for a, b in zip(layers, layers[1:]))
    assert params == 109_386


def test_labels_for_hyperparameter_values():
    assert label(None) == "none"
    assert label((256, 128, 64)) == "256-128-64"
    assert label(14) == "14"
