import numpy as np
import pytest

from c4.eval.fuzzy import mamdani, sugeno
from c4.eval.heuristic import heuristic


@pytest.mark.parametrize("evaluate", [heuristic, mamdani, sugeno])
def test_evaluator_returns_zero_on_empty_board(evaluate):
    board = np.zeros((6, 7), dtype=np.int8)

    assert evaluate(board, 1) == pytest.approx(0.0)


@pytest.mark.parametrize("evaluate", [heuristic, mamdani, sugeno])
def test_evaluator_respects_perspective_and_mirror_symmetry(evaluate):
    board = np.zeros((6, 7), dtype=np.int8)
    board[-1] = [1, 1, 1, 0, 2, 2, 0]
    mirrored = board[:, ::-1]

    player_one_score = evaluate(board, 1)
    player_two_score = evaluate(board, 2)

    assert 0.0 < player_one_score <= 1.0
    assert -1.0 <= player_two_score < 0.0
    assert evaluate(mirrored, 1) == pytest.approx(player_one_score)
    assert evaluate(mirrored, 2) == pytest.approx(player_two_score)

@pytest.mark.parametrize("evaluate", [mamdani, sugeno])
def test_fuzzy_prefers_a_center_opening_to_an_edge_opening(evaluate):
    center = np.zeros((6, 7), dtype=np.int8)
    center[-1, 3] = 1
    edge = np.zeros_like(center)
    edge[-1, 0] = 1

    assert evaluate(edge, 1) == pytest.approx(0.0)
    assert 0.0 < evaluate(center, 1) <= 1.0
    assert evaluate(center, 2) == pytest.approx(-evaluate(center, 1))


@pytest.mark.parametrize("evaluate", [mamdani, sugeno])
def test_fuzzy_values_an_open_two_when_threats_and_center_are_even(evaluate):
    board = np.zeros((6, 7), dtype=np.int8)
    board[-1] = [1, 1, 0, 0, 0, 2, 0]

    score = evaluate(board, 1)

    assert 0.0 < score <= 1.0
    assert evaluate(board, 2) == pytest.approx(-score)
    assert evaluate(board[:, ::-1], 1) == pytest.approx(score)
