"""E5: play a paired round robin and report win rates with Wilson intervals.

Every ordered two-move opening is used once per side assignment by default.
The depth or time limit applies to the seven alpha-beta agents. Random and the
stock Kaggle negamax agent play with their original settings as references.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import multiprocessing as mp
import os
import platform
import random
import sqlite3
import sys
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict
from importlib.metadata import distribution
from importlib.util import module_from_spec, spec_from_file_location
from itertools import combinations, product
from pathlib import Path
from time import perf_counter
from types import SimpleNamespace

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

from c4 import config, plotting, tournament
from c4.agents import Agent, make_agent, random_agent
from c4.eval.fuzzy import mamdani, sugeno
from c4.eval.heuristic import heuristic
from c4.eval.learned import LearnedEval

HAND = {"heuristic": heuristic, "mamdani": mamdani, "sugeno": sugeno}
LEARNED = ("naive_bayes", "logistic_regression", "hist_gradient_boosting", "mlp")
AGENTS = ("random", "negamax", *HAND, *LEARNED)
MODES = ("depth", "time")
OPENING_COUNT = config.COLS ** 2

_worker_agents: dict[str, Agent] = {}


def initialize_agents(names: list[str], mode: str, depth: int, seconds: float) -> None:
    """Load one set of agents in each worker process."""
    agents: dict[str, Agent] = {}
    if "random" in names:
        agents["random"] = random_agent
    if "negamax" in names:
        # Load the installed ConnectX module without initializing unrelated Kaggle games.
        path = distribution("kaggle-environments").locate_file("kaggle_environments/envs/connectx/connectx.py")
        spec = spec_from_file_location("kaggle_connectx_reference", path)
        module = module_from_spec(spec)
        spec.loader.exec_module(module)
        negamax_agent = module.negamax_agent

        def kaggle_negamax(obs, settings):
            return negamax_agent(SimpleNamespace(**obs), SimpleNamespace(**settings))

        agents["negamax"] = kaggle_negamax
    for name in names:
        if name in HAND or name in LEARNED:
            evaluate = HAND[name] if name in HAND else LearnedEval(config.MODELS_DIR / f"final_{name}.joblib")
            options = {"depth": depth} if mode == "depth" else {"time_limit_s": seconds}
            agents[name] = make_agent(evaluate, **options)
    _worker_agents.clear()
    _worker_agents.update(agents)


def make_schedule(names: list[str], count: int, seed: int) -> list[tuple]:
    """Use a common sample of distinct openings, paired by player order."""
    openings = list(product(range(config.COLS), repeat=2))
    if count < len(openings):
        openings = random.Random(seed).sample(openings, count)
    fixtures = (
        (first, second, opening)
        for a, b in combinations(names, 2)
        for opening in openings
        for first, second in ((a, b), (b, a))
    )
    return [(i, first, second, opening, seed + (i - 1) // 2)
            for i, (first, second, opening) in enumerate(fixtures, start=1)]


def run_game(fixture: tuple) -> tuple[dict, list[dict]]:
    game_id, first, second, opening, seed = fixture
    random.seed(seed)
    start = perf_counter()
    result = tournament.play_game(_worker_agents[first], _worker_agents[second], opening)
    names = ("", first, second)
    game = {
        "game_id": game_id, "first_agent": first, "second_agent": second,
        "opening_first_col": opening[0], "opening_second_col": opening[1],
        "winner_mark": result.winner, "winner_agent": names[result.winner],
        "plies": len(result.moves) + 2, "game_s": perf_counter() - start,
    }
    moves = [{"game_id": game_id, "agent": names[move.mark], **asdict(move)} for move in result.moves]
    return game, moves


def signature(args: argparse.Namespace) -> str:
    """Keep incompatible schedules, model files, and timing environments out of a resumed run."""
    model_hashes = {}
    for name in args.agents:
        if name in LEARNED:
            path = config.MODELS_DIR / f"final_{name}.joblib"
            if not path.is_file():
                raise SystemExit(f"Missing {path.name}. Download models-v3 as described in README.md.")
            model_hashes[name] = hashlib.sha256(path.read_bytes()).hexdigest()
    return json.dumps(
        {"mode": args.mode, "depth": args.depth, "seconds": args.seconds,
         "seed": args.seed, "openings": args.openings, "agents": args.agents, "workers": args.workers,
         "host": platform.node(), "platform": platform.platform(), "python": platform.python_version(),
         "model_sha256": model_hashes}, sort_keys=True
    )


def collect(args: argparse.Namespace) -> None:
    """Checkpoint completed games in SQLite and export the finished run to CSV."""
    metadata = signature(args)
    prefix = args.output_dir / f"e5_{args.mode}"
    scheduled = make_schedule(args.agents, args.openings, args.seed)
    with sqlite3.connect(prefix.with_name(f".{prefix.name}.sqlite3")) as database:
        database.execute("CREATE TABLE IF NOT EXISTS settings (metadata TEXT NOT NULL)")
        database.execute("CREATE TABLE IF NOT EXISTS games (id INTEGER PRIMARY KEY, game TEXT, moves TEXT)")
        saved = database.execute("SELECT metadata FROM settings").fetchone()
        if saved is None:
            database.execute("INSERT INTO settings VALUES (?)", (metadata,))
            database.commit()
        elif saved[0] != metadata:
            raise SystemExit("Checkpoint parameters differ. Choose another --output-dir for this run.")
        done = {row[0] for row in database.execute("SELECT id FROM games")}
        pending = [fixture for fixture in scheduled if fixture[0] not in done]
        print(f"E5 {args.mode}: {len(done)}/{len(scheduled)} complete, {args.workers} worker(s)", flush=True)

        def save(results):
            for completed, (game, moves) in enumerate(results, start=len(done) + 1):
                with database:
                    database.execute("INSERT INTO games VALUES (?, ?, ?)",
                                     (game["game_id"], json.dumps(game), json.dumps(moves)))
                if completed % 25 == 0 or completed == len(scheduled):
                    print(f"E5 {args.mode}: {completed}/{len(scheduled)} games", flush=True)

        if pending:
            worker_args = (args.agents, args.mode, args.depth, args.seconds)
            if args.workers == 1:
                initialize_agents(*worker_args)
                save(map(run_game, pending))
            else:
                pool = ProcessPoolExecutor(max_workers=args.workers, mp_context=mp.get_context("spawn"),
                                           initializer=initialize_agents, initargs=worker_args)
                try:
                    save(pool.map(run_game, pending))
                finally:
                    pool.shutdown(cancel_futures=True)

        game_rows, move_rows = [], []
        for game_json, move_json in database.execute("SELECT game, moves FROM games ORDER BY id"):
            game_rows.append(json.loads(game_json))
            move_rows.extend(json.loads(move_json))
    for rows, suffix in ((game_rows, "games"), (move_rows, "moves")):
        pd.DataFrame(rows).assign(mode=args.mode).to_csv(
            prefix.with_name(f"{prefix.name}_{suffix}.csv"), index=False
        )
    exported_settings = json.loads(metadata)
    exported_settings.pop("host")
    prefix.with_suffix(".json").write_text(
        json.dumps(exported_settings, sort_keys=True) + "\n", encoding="utf-8"
    )


def wilson(wins: int, games: int) -> tuple[float, float]:
    """Two-sided 95% Wilson interval for the proportion of games won."""
    z = 1.959963984540054
    rate = wins / games
    scale = 1 + z * z / games
    center = (rate + z * z / (2 * games)) / scale
    radius = z * math.sqrt(rate * (1 - rate) / games + z * z / (4 * games * games)) / scale
    return min(rate, max(0.0, center - radius)), max(rate, min(1.0, center + radius))


def summarize(games: pd.DataFrame, mode: str) -> list[dict]:
    pair_a = games[["first_agent", "second_agent"]].min(axis=1)
    pair_b = games[["first_agent", "second_agent"]].max(axis=1)
    rows = []
    for (a, b), group in games.groupby([pair_a, pair_b], sort=False):
        for agent, opponent in ((a, b), (b, a)):
            wins = int((group["winner_agent"] == agent).sum())
            losses = int((group["winner_agent"] == opponent).sum())
            n = len(group)
            low, high = wilson(wins, n)
            rows.append({"mode": mode, "agent": agent, "opponent": opponent, "games": n,
                         "wins": wins, "draws": n - wins - losses, "losses": losses,
                         "win_rate": wins / n, "wilson_low": low, "wilson_high": high})
    return rows


def draw_f5(summary: pd.DataFrame, path: Path) -> None:
    plotting.apply_style()
    modes = [mode for mode in MODES if mode in set(summary["mode"])]
    fig, axes = plt.subplots(1, len(modes), figsize=(6.5 * len(modes), 5.6), squeeze=False,
                             layout="constrained")
    for mode, ax in zip(modes, axes[0]):
        data = summary[summary["mode"] == mode]
        names = [name for name in AGENTS if name in set(data["agent"])]
        matrix = data.pivot(index="agent", columns="opponent", values="win_rate").reindex(
            index=names, columns=names
        )
        image = ax.imshow(matrix.to_numpy(dtype=float), cmap="Blues", vmin=0, vmax=1)
        for i, agent in enumerate(names):
            for j, opponent in enumerate(names):
                rate = matrix.loc[agent, opponent]
                if pd.notna(rate):
                    ax.text(j, i, f"{rate:.0%}", ha="center", va="center",
                            color="white" if rate >= 0.65 else "black", fontsize=8)
        labels = [plotting.label(name) for name in names]
        ax.set_xticks(range(len(names)), labels, rotation=45, ha="right")
        ax.set_yticks(range(len(names)), labels)
        ax.set(xlabel="Opponent", ylabel="Agent", title=f"Equal {mode}")
        ax.grid(False)
    fig.colorbar(image, ax=list(axes[0]), shrink=0.8, label="Win rate (draws included in game count)")
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=config.FIGURE_DPI, bbox_inches="tight")  # keeps the panel titles inside the image
    plt.close(fig)


def export_f5(output_dir: Path) -> None:
    rows = []
    for mode in MODES:
        path = output_dir / f"e5_{mode}_games.csv"
        if path.is_file():
            rows.extend(summarize(pd.read_csv(path), mode))
    if not rows:
        raise SystemExit(f"No finished E5 game CSVs found in {output_dir}")
    summary = pd.DataFrame(rows)
    summary.to_csv(output_dir / "e5_tournament.csv", index=False)
    draw_f5(summary, output_dir / "figures" / "f5_tournament.png")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--mode", choices=MODES, default="depth")
    parser.add_argument("--depth", type=int, default=4)
    parser.add_argument("--seconds", type=float, default=0.25, help="Seconds per alpha-beta move in time mode")
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--agents", nargs="+", choices=AGENTS, default=list(AGENTS))
    parser.add_argument("--openings", type=int, default=OPENING_COUNT)
    parser.add_argument("--seed", type=int, default=config.SEED)
    parser.add_argument("--output-dir", type=Path, default=config.RESULTS_DIR)
    parser.add_argument("--plot-only", action="store_true", help="Regenerate F5 from completed game CSVs")
    args = parser.parse_args()

    if not args.plot_only:
        if len(set(args.agents)) != len(args.agents) or len(args.agents) < 2:
            parser.error("--agents needs at least two distinct names")
        if not 1 <= args.openings <= OPENING_COUNT:
            parser.error(f"--openings must be between 1 and {OPENING_COUNT}")
        if args.depth < 1 or not math.isfinite(args.seconds) or args.seconds <= 0 or args.workers < 1:
            parser.error("--depth, --seconds, and --workers must be positive")
        for variable in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
            os.environ[variable] = "1"
        args.output_dir.mkdir(parents=True, exist_ok=True)
        collect(args)
    export_f5(args.output_dir)


if __name__ == "__main__":
    main()
