"""Run a small E5 tournament at equal depth with heuristic, Mamdani, and Sugeno.

Run: python experiments/exp5_smoke.py
Each sampled two-move opening is played once per color assignment for every pair.
The game CSV records the opening and result. The move CSV records agent moves,
wall-clock call time, engine search time, completed depth, and visited nodes.
"""

from __future__ import annotations

import argparse
import csv
import sys
from dataclasses import asdict
from itertools import combinations, product
from pathlib import Path
from random import Random

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from c4 import config, tournament
from c4.agents import make_agent
from c4.eval.fuzzy import mamdani, sugeno
from c4.eval.heuristic import heuristic

EVALUATORS = {"heuristic": heuristic, "mamdani": mamdani, "sugeno": sugeno}
GAMES_FILE = "e5_smoke_games.csv"
MOVES_FILE = "e5_smoke_moves.csv"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--openings", type=int, default=4, help="Distinct opening sequences per pair")
    parser.add_argument("--depth", type=int, default=4, help="Search depth for all agents")
    parser.add_argument("--seed", type=int, default=config.SEED, help="Opening sampling seed")
    parser.add_argument("--output-dir", type=Path, default=config.RESULTS_DIR)
    args = parser.parse_args()

    all_openings = list(product(range(config.COLS), repeat=2))
    if not 1 <= args.openings <= len(all_openings):
        parser.error(f"--openings must be between 1 and {len(all_openings)}")
    if args.depth < 1:
        parser.error("--depth must be positive")

    openings = Random(args.seed).sample(all_openings, args.openings)
    agents = {name: make_agent(evaluate, depth=args.depth) for name, evaluate in EVALUATORS.items()}
    games = []
    moves = []
    for a, b in combinations(agents, 2):
        for opening in openings:
            for first, second in ((a, b), (b, a)):
                result = tournament.play_game(agents[first], agents[second], opening)
                game_id = len(games) + 1
                names = ("", first, second)
                games.append(
                    {
                        "game_id": game_id,
                        "seed": args.seed,
                        "depth_limit": args.depth,
                        "opening_first_col": opening[0],
                        "opening_second_col": opening[1],
                        "first_agent": first,
                        "second_agent": second,
                        "winner_mark": result.winner,
                        "winner_agent": names[result.winner],
                        "plies": len(result.moves) + len(opening),
                    }
                )
                moves.extend(
                    {"game_id": game_id, "agent": names[move.mark], **asdict(move)}
                    for move in result.moves
                )

    args.output_dir.mkdir(parents=True, exist_ok=True)
    for filename, rows in ((GAMES_FILE, games), (MOVES_FILE, moves)):
        path = args.output_dir / filename
        with path.open("w", encoding="utf-8", newline="") as file:
            writer = csv.DictWriter(file, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
        print(f"Saved {len(rows)} rows to {path}")


if __name__ == "__main__":
    main()
