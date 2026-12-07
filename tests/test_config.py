"""Smoke tests: the package imports and the constants match the ConnectX rules."""

from c4 import config


def test_board_constants_match_connectx():
    assert (config.ROWS, config.COLS, config.INAROW) == (6, 7, 4)


def test_move_order_is_a_permutation_of_columns():
    assert sorted(config.MOVE_ORDER) == list(range(config.COLS))
    assert config.MOVE_ORDER[0] == config.COLS // 2  # center first


def test_paths_point_inside_repo():
    assert (config.ROOT_DIR / "CLAUDE.md").exists()
    assert config.RAW_DIR.is_relative_to(config.ROOT_DIR)
