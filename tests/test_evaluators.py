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