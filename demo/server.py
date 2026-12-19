"""Local demo: play Connect Four against the project's evaluators in the browser.

    python demo/server.py            then open http://127.0.0.1:8765

Everything runs on this computer (the server only listens on 127.0.0.1). The page sends the
board to the server, which answers with the AI's move, chosen by an alpha-beta search
(demo/demo_search.py, demo-only) over the selected evaluation function, either to a fixed depth
or for a fixed time per move (iterative deepening):
  * learned: MLP, Hist. Gradient Boosting, Logistic Regression, Naive Bayes (models/final_*.joblib,
    download with: gh release download models-v3 --repo bartuguzelce/connect4-ai --dir models)
  * hand-crafted heuristic, fuzzy Mamdani, fuzzy Sugeno (src/c4/eval/)
Also: AI vs AI games (the page alternates two evaluators), all evaluators' static view of the
current position, the engineered features the learned models see (with their permutation
importance from results/e2b_importance.csv), a graph of every evaluator's value after each move,
and export of a finished game as a GIF into slides/.
Only the Python standard library is used for the server.
"""

from __future__ import annotations

import csv
import json
import sys
from functools import lru_cache
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))  # run without installing
sys.path.insert(0, str(ROOT / "demo"))

import numpy as np

from c4 import config, features
from c4.eval.fuzzy import mamdani, sugeno
from c4.eval.heuristic import heuristic
from c4.eval.learned import LearnedEval
from demo_search import _evaluate_many, best_move, best_move_timed, play, status
from gif import save_game_gif

HOST, PORT = "127.0.0.1", 8765
PAGE = Path(__file__).with_name("index.html")
LEARNED = {"mlp": "MLP (learned)", "hist_gradient_boosting": "Gradient Boosting (learned)",
           "logistic_regression": "Logistic Regression (learned)", "naive_bayes": "Naive Bayes (learned)"}
HAND = {"heuristic": ("Heuristic", heuristic), "mamdani": ("Fuzzy Mamdani", mamdani),
        "sugeno": ("Fuzzy Sugeno", sugeno)}
MAX_DEPTH = 7
MAX_TIME_S = 5.0
ENGINEERED = features.FEATURE_NAMES[config.ROWS * config.COLS:]  # the 8 non-cell features
IMPORTANCE_CSV = ROOT / "results" / "e2b_importance.csv"


def available() -> dict[str, str]:
    names = {k: v for k, v in LEARNED.items() if (config.MODELS_DIR / f"final_{k}.joblib").exists()}
    names |= {k: v[0] for k, v in HAND.items()}
    return names


@lru_cache(maxsize=None)
def evaluator(name: str):
    """Load an evaluator only when it is asked for; a learned model needs its file in models/."""
    if name in HAND:
        return HAND[name][1]
    if name in LEARNED:
        path = config.MODELS_DIR / f"final_{name}.joblib"
        if not path.exists():
            raise ValueError(f"{LEARNED[name]} is not available: download the models first (see README)")
        return LearnedEval(path)
    raise ValueError(f"unknown evaluator {name}")


@lru_cache(maxsize=1)
def importance() -> dict[str, dict[str, float]]:
    """Permutation importance (test AUC drop) per learned model and feature, from E2b."""
    table: dict[str, dict[str, float]] = {}
    if IMPORTANCE_CSV.exists():
        with IMPORTANCE_CSV.open() as fh:
            for row in csv.DictReader(fh):
                if row["method"] == "permutation_auc_drop":
                    table.setdefault(row["model"], {})[row["feature"]] = float(row["importance_mean"])
    return table


def evaluation_history(moves: list[dict], mark: int, names=None) -> dict:
    """Static value of every position of a game (from `mark`'s side) for each evaluator.

    Position k is the board after the first k moves (k = 0 is the empty board). Finished
    positions are left out: evaluators are only defined on non-terminal boards (§6.2).
    """
    names = list(available()) if names is None else list(names)
    board = np.zeros((config.ROWS, config.COLS), dtype=np.int8)
    boards, plies = [], []
    for k in range(len(moves) + 1):
        if status(board) != "ongoing":
            break
        boards.append(board)
        plies.append(k)
        if k < len(moves):
            col, who = int(moves[k]["col"]), int(moves[k]["mark"])
            if who != k % 2 + 1 or not 0 <= col < config.COLS or board[0, col] != 0:
                raise ValueError(f"move {k + 1} is not legal")
            board = play(board, col, who)
    values = {n: [round(float(v), 4) for v in _evaluate_many(evaluator(n), boards, mark)] for n in names}
    return {"plies": plies, "values": values}


def parse_board(raw) -> np.ndarray:
    board = np.array(raw, dtype=np.int8)
    if board.shape != (config.ROWS, config.COLS) or not np.isin(board, [0, 1, 2]).all():
        raise ValueError("board must be 6 x 7 with values 0, 1, 2 (row 0 = top)")
    return board


class Handler(BaseHTTPRequestHandler):
    def _send(self, code: int, body: bytes, ctype: str) -> None:
        self.send_response(code)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def _json(self, code: int, payload: dict) -> None:
        self._send(code, json.dumps(payload).encode(), "application/json")

    def log_message(self, fmt, *args):  # keep the terminal quiet
        pass

    def do_GET(self):
        if self.path in ("/", "/index.html"):
            self._send(200, PAGE.read_bytes(), "text/html; charset=utf-8")
        elif self.path == "/api/evaluators":
            self._json(200, {"evaluators": available(), "max_depth": MAX_DEPTH, "max_time_s": MAX_TIME_S})
        else:
            self._json(404, {"error": "not found"})

    def do_POST(self):
        try:
            length = int(self.headers.get("Content-Length", 0))
            req = json.loads(self.rfile.read(length) or b"{}")
            board = parse_board(req.get("board", [[0] * config.COLS] * config.ROWS))
            if self.path == "/api/move":
                f = evaluator(req["evaluator"])  # loaded only where an evaluator is really used
                mark = int(req["mark"])
                if status(board) != "ongoing":
                    return self._json(400, {"error": "game is over"})
                if req.get("time_limit"):
                    limit = max(0.05, min(MAX_TIME_S, float(req["time_limit"])))
                    result = best_move_timed(board, mark, limit, f)
                else:
                    result = best_move(board, mark, max(1, min(MAX_DEPTH, int(req.get("depth", 5)))), f)
                return self._json(200, {"col": result.col, "score": result.score, "nodes": result.nodes,
                                        "depth": result.depth, "ms": round(result.time_s * 1000, 1),
                                        "root_scores": {str(k): v for k, v in result.root_scores.items()}})
            if self.path == "/api/evaluate_all":
                mark = int(req.get("mark", 1))
                st = status(board)
                values = {} if st != "ongoing" else {name: float(evaluator(name)(board, mark)) for name in available()}
                return self._json(200, {"status": st, "values": values})
            if self.path == "/api/features":
                mark = int(req["mark"])  # side to move: the learned models see the board from its side
                x = features.board_features(board, mark)[config.ROWS * config.COLS:]
                imp = importance().get(req.get("evaluator", ""), {})
                return self._json(200, {"features": {n: float(v) for n, v in zip(ENGINEERED, x)},
                                        "importance": {n: imp[n] for n in ENGINEERED if n in imp},
                                        "cells_importance": imp.get("all_42_cells")})
            if self.path == "/api/history":
                return self._json(200, evaluation_history(req.get("moves", []), int(req.get("mark", 1))))
            if self.path == "/api/gif":
                path = save_game_gif(req["moves"], {str(k): v for k, v in req.get("labels", {}).items()})
                return self._json(200, {"path": str(path.relative_to(ROOT))})
            if self.path == "/api/evaluate":
                f = evaluator(req["evaluator"])
                mark = int(req["mark"])
                st = status(board)
                value = None if st != "ongoing" else float(f(board, mark))
                return self._json(200, {"status": st, "value": value})
            return self._json(404, {"error": "not found"})
        except (ValueError, KeyError, TypeError) as exc:
            return self._json(400, {"error": str(exc)})


def main() -> None:
    server = HTTPServer((HOST, PORT), Handler)
    print(f"Connect Four demo on http://{HOST}:{PORT}  (evaluators: {', '.join(available())})", flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    main()
