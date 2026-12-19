"""Tests for the helpers of experiments/exp0_data_audit.py."""

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "experiments"))
from exp0_data_audit import floating_share, has_four  # noqa: E402


def test_has_four_finds_every_direction():
    lines = {
        "horizontal": [(5, 0), (5, 1), (5, 2), (5, 3)],
        "vertical": [(2, 6), (3, 6), (4, 6), (5, 6)],
        "diagonal_down_right": [(2, 0), (3, 1), (4, 2), (5, 3)],
        "diagonal_up_right": [(5, 2), (4, 3), (3, 4), (2, 5)],
    }
    for cells in lines.values():
        b = np.zeros((1, 6, 7), dtype=np.int8)
        for r, c in cells:
            b[0, r, c] = 2
        assert has_four(b, 2)[0] and not has_four(b, 1)[0]


def test_three_is_not_four():
    b = np.zeros((1, 6, 7), dtype=np.int8)
    b[0, 5, 0:3] = 1
    assert not has_four(b, 1)[0]


def test_floating_share_detects_pieces_above_empty_cells():
    ok = np.zeros((6, 7), dtype=np.int8)
    ok[5, 3] = 1
    ok[4, 3] = 2  # stacked on the bottom piece
    floating = np.zeros((6, 7), dtype=np.int8)
    floating[3, 0] = 1  # nothing below it
    assert floating_share(np.stack([ok, ok])) == 0.0
    assert floating_share(np.stack([ok, floating])) == 0.5
    assert floating_share(ok[None, ::-1, :]) == 1.0  # the same board read upside down
