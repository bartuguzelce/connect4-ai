"""Tests for c4.agents (CLAUDE.md §6.4): Kaggle signature, legal moves, time limit, real ConnectX game."""

import random
import time

import numpy as np
import pytest

from c4 import board as B
from c4 import config
from c4.agents import make_agent, random_agent
from c4.eval.heuristic import heuristic
from c4.search import SearchResult


class Struct(dict):
    """Minimal stand-in for kaggle_environments' Struct: a dict with attribute access."""

    __getattr__ = dict.__getitem__


def obs_of(board: np.ndarray, mark: int, as_struct: bool = True):
    o = {"board": [int(v) for v in board.ravel()], "mark": mark}
    return Struct(o) if as_struct else o


CONFIG = Struct(rows=6, columns=7, inarow=4, actTimeout=2, timeout=2)

# Player 1 to move, col 3 wins at once.
WIN_NOW = np.zeros((6, 7), dtype=np.int8)
WIN_NOW[5, :3] = 1
WIN_NOW[4, :3] = 2


def almost_full():
    b = np.ones((6, 7), dtype=np.int8)
    b[0, 4] = 0
    return b


@pytest.mark.parametrize("as_struct", [True, False])
def test_depth_agent_returns_legal_int_for_dict_and_struct(as_struct):
    agent = make_agent(heuristic, depth=3)
    col = agent(obs_of(WIN_NOW, 1, as_struct), CONFIG if as_struct else dict(CONFIG))
    assert type(col) is int
    assert col == 3


def test_agent_stores_last_search_result():
    agent = make_agent(heuristic, depth=2)
    agent(obs_of(WIN_NOW, 1), CONFIG)
    res = agent.last_result
    assert isinstance(res, SearchResult)
    assert res.depth == 2 and res.nodes > 0 and res.time_s > 0


def test_time_agent_respects_act_timeout():
    agent = make_agent(heuristic)  # no depth, no limit -> uses config.actTimeout minus a margin
    cfg = Struct(CONFIG, actTimeout=0.5)
    t0 = time.perf_counter()
    col = agent(obs_of(np.zeros((6, 7), dtype=np.int8), 1), cfg)
    assert time.perf_counter() - t0 < 0.5
    assert col in range(7)


def test_time_limit_is_capped_by_act_timeout():
    agent = make_agent(heuristic, time_limit_s=10.0)
    cfg = Struct(CONFIG, actTimeout=0.4)
    t0 = time.perf_counter()
    agent(obs_of(np.zeros((6, 7), dtype=np.int8), 1), cfg)
    assert time.perf_counter() - t0 < 0.4


def test_time_agent_without_act_timeout_uses_own_limit():
    agent = make_agent(heuristic, time_limit_s=0.2)
    t0 = time.perf_counter()
    agent(obs_of(np.zeros((6, 7), dtype=np.int8), 1), {})  # tournament may pass a bare config
    assert time.perf_counter() - t0 < 0.4
    assert agent.last_result.depth >= 1


def test_agent_with_depth_and_time_uses_both():
    agent = make_agent(heuristic, depth=3, time_limit_s=5.0)
    agent(obs_of(np.zeros((6, 7), dtype=np.int8), 1), CONFIG)
    assert agent.last_result.depth <= 3


def test_agents_play_only_legal_moves():
    random.seed(config.SEED)
    b = almost_full()
    for _ in range(20):
        assert random_agent(obs_of(b, 1), CONFIG) == 4
    assert make_agent(heuristic, depth=3)(obs_of(b, 1), CONFIG) == 4


def test_random_agent_covers_all_open_columns():
    random.seed(config.SEED)
    b = np.zeros((6, 7), dtype=np.int8)
    b[:, 2] = [2, 1, 2, 1, 2, 1]  # col 2 full
    seen = {random_agent(obs_of(b, 1), CONFIG) for _ in range(300)}
    assert seen == {0, 1, 3, 4, 5, 6}


def test_full_game_in_kaggle_connectx():
    """Smoke test in the real Kaggle environment: no INVALID / TIMEOUT / ERROR states."""
    kaggle_environments = pytest.importorskip("kaggle_environments")
    random.seed(config.SEED)
    for agents in ([make_agent(heuristic, depth=3), random_agent], [random_agent, make_agent(heuristic, time_limit_s=0.2)]):
        env = kaggle_environments.make("connectx", debug=True)
        env.run(agents)
        final = env.steps[-1]
        assert [s.status for s in final] == ["DONE", "DONE"]
        # The search agent should not lose to random play.
        search_idx = 0 if agents[1] is random_agent else 1
        assert final[search_idx].reward >= 0


def test_kaggle_board_is_parsed_with_row_0_on_top():
    # A piece at flat index 38 (= row 5, col 3) is on the bottom row: col 3 is still playable 5 times.
    flat = [0] * 42
    flat[38] = 1
    assert B.legal_moves(B.from_kaggle(flat)) == list(range(7))
    assert B.from_kaggle(flat)[5, 3] == 1
