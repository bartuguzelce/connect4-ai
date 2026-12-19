"""Tests for the demo server's helpers (demo/server.py); no network or model files needed."""

import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "demo"))
import server  # noqa: E402

from c4.eval.heuristic import heuristic  # noqa: E402


def moves(cols):
    return [{"col": c, "mark": i % 2 + 1} for i, c in enumerate(cols)]


def test_history_has_one_value_per_position():
    h = server.evaluation_history(moves([3, 3, 2]), 1, names=["heuristic"])
    assert h["plies"] == [0, 1, 2, 3]
    assert len(h["values"]["heuristic"]) == 4
    assert h["values"]["heuristic"][0] == pytest.approx(heuristic(np.zeros((6, 7), dtype=np.int8), 1), abs=1e-4)


def test_history_uses_the_requested_point_of_view():
    h = server.evaluation_history(moves([3]), 2, names=["heuristic"])["values"]["heuristic"]
    board = np.zeros((6, 7), dtype=np.int8)
    board[5, 3] = 1
    assert h[1] == pytest.approx(heuristic(board, 2), abs=1e-4)


def test_history_stops_at_the_end_of_the_game():
    h = server.evaluation_history(moves([0, 1, 0, 1, 0, 1, 0]), 1, names=["heuristic"])  # red wins on move 7
    assert h["plies"] == list(range(7))


def test_history_rejects_illegal_moves():
    with pytest.raises(ValueError):
        server.evaluation_history(moves([0] * 7), 1, names=["heuristic"])  # column 0 holds only 6
    with pytest.raises(ValueError):
        server.evaluation_history([{"col": 3, "mark": 2}], 1, names=["heuristic"])  # yellow cannot start


def test_parse_board_rejects_bad_shapes_and_values():
    with pytest.raises(ValueError):
        server.parse_board([[0] * 7] * 5)
    with pytest.raises(ValueError):
        server.parse_board([[3] * 7] * 6)
    assert server.parse_board([[0] * 7] * 6).shape == (6, 7)


def test_features_endpoint_names():
    assert server.ENGINEERED[0] == "my_open2" and len(server.ENGINEERED) == 8


@pytest.fixture
def server_without_models(tmp_path, monkeypatch):
    """A live demo server on a free port whose models folder is empty (no files downloaded)."""
    import json
    import threading
    import urllib.request
    from http.server import HTTPServer

    monkeypatch.setattr(server.config, "MODELS_DIR", tmp_path)
    server.evaluator.cache_clear()
    httpd = HTTPServer(("127.0.0.1", 0), server.Handler)
    threading.Thread(target=httpd.serve_forever, daemon=True).start()

    def post(path, body):
        req = urllib.request.Request(f"http://127.0.0.1:{httpd.server_port}{path}", data=json.dumps(body).encode(),
                                     headers={"Content-Type": "application/json"})
        with urllib.request.urlopen(req, timeout=10) as res:
            return res.status, json.loads(res.read())

    yield post
    httpd.shutdown()
    server.evaluator.cache_clear()


def test_endpoints_work_without_model_files(server_without_models):
    """Reported by Deniz on PR #2: without models, the game history must not try to load the MLP."""
    post = server_without_models
    board = [[0] * 7 for _ in range(6)]
    assert set(server.available()) == {"heuristic", "mamdani", "sugeno"}
    status, h = post("/api/history", {"moves": [{"col": 3, "mark": 1}], "mark": 1})
    assert status == 200 and set(h["values"]) == {"heuristic", "mamdani", "sugeno"}
    assert post("/api/evaluate_all", {"board": board, "mark": 1})[0] == 200
    assert post("/api/features", {"board": board, "mark": 1, "evaluator": "heuristic"})[0] == 200
    status, move = post("/api/move", {"board": board, "mark": 1, "evaluator": "heuristic", "depth": 2})
    assert status == 200 and 0 <= move["col"] < 7
    assert post("/api/evaluate", {"board": board, "mark": 1, "evaluator": "sugeno"})[0] == 200
