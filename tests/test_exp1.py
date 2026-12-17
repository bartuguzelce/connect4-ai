"""Small, fast run of experiment E1 (the full run is experiments/exp1_search_nodes.py)."""

import importlib.util

import numpy as np

from c4 import board as B
from c4 import config

_spec = importlib.util.spec_from_file_location("exp1", config.ROOT_DIR / "experiments" / "exp1_search_nodes.py")
exp1 = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(exp1)


def test_positions_are_reproducible_legal_and_not_over():
    a, b = exp1.make_positions(10), exp1.make_positions(10)
    for (b1, m1, p1), (b2, m2, p2) in zip(a, b):
        assert np.array_equal(b1, b2) and m1 == m2 and p1 == p2
        assert exp1.MIN_PLY <= p1 <= exp1.MAX_PLY
        assert np.count_nonzero(b1) == p1
        assert not B.is_win(b1, 1) and not B.is_win(b1, 2)
        assert m1 == (1 if p1 % 2 == 0 else 2)


def test_small_run_has_all_methods_and_equal_scores():
    df = exp1.run(n_positions=3, max_depth=3, minimax_max_depth=2)
    assert set(df.method) == set(exp1.METHODS)
    assert df[df.method == "minimax"].depth.max() == 2
    assert df[df.method == "alphabeta_ordering"].depth.max() == 3
    # run() raises if scores differ; check node relations directly as well.
    pivot = df.pivot_table(index=["position", "depth"], columns="method", values="nodes")
    both = pivot.dropna()
    assert (both["alphabeta"] <= both["minimax"]).all()
    s = exp1.summarise(df)
    assert {"mean_nodes", "nodes_vs_minimax", "nodes_vs_alphabeta"} <= set(s.columns)
