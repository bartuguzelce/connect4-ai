"""E0: data audit. Every dataset number quoted in the report (CLAUDE.md §12.1) comes from here.

Checks, per file where it applies:
  * size: rows, terminal share, exact duplicate boards
  * encoding: is "pos_01 = top-left" right? (pieces must not float: gravity check under the
    top-left reading vs the bottom-left reading); does +1 always move first?
  * perspective: on boards that already contain a four, does the score's sign match the winner?
    (+ = first player wins)
  * label quality: on non-terminal positions where the side to move can win in one move, the
    true value is a win for the mover. How often does the label agree?
  * score distribution and binary base rate (main data)
  * mirror pairs: how many positions have their mirror image in the data, and how different
    are the two scores (an exact solver would give identical scores)?

Output: results/e0_data_audit.csv with columns dataset, check, value, note.

Run:  python experiments/exp0_data_audit.py      (~2 min, needs the raw CSVs and the .npy cache)
"""

from __future__ import annotations

import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))  # run without installing

import numpy as np
import pandas as pd

from c4 import config, data, features

TBREWER_CSV = config.RAW_UCI_DIR / "c4_game_database.csv"


def has_four(boards: np.ndarray, mark: int, chunk: int = 1_000_000) -> np.ndarray:
    """True where `mark` has four in a row (vectorised over the 69 windows)."""
    flat = boards.reshape(len(boards), -1)
    out = np.empty(len(boards), dtype=bool)
    for s in range(0, len(boards), chunk):
        out[s:s + chunk] = (flat[s:s + chunk][:, features.WINDOWS] == mark).all(axis=2).any(axis=1)
    return out


def floating_share(boards: np.ndarray) -> float:
    """Share of boards with a piece above an empty cell (row 0 = top)."""
    filled = boards != 0
    # a cell is filled while the cell below it (next row) is empty
    floating = (filled[:, :-1, :] & ~filled[:, 1:, :]).any(axis=(1, 2))
    return float(floating.mean())


def duplicate_share(boards: np.ndarray) -> float:
    """1 - unique boards / rows."""
    flat = np.ascontiguousarray(boards).reshape(len(boards), -1)
    n_unique = len(np.unique(flat.view(np.dtype((np.void, flat.shape[1]))).ravel()))
    return 1.0 - n_unique / len(boards)


def audit_file(name: str, ps: data.PositionSet, rows: list) -> None:
    """Checks shared by all three files."""
    b, s = ps.boards, ps.score

    def add(check, value, note=""):
        rows.append({"dataset": name, "check": check, "value": value, "note": note})

    add("rows", len(b))
    add("distinct_score_values", int(len(np.unique(s))))
    add("duplicate_board_share", duplicate_share(b), "1 - unique boards / rows")
    add("floating_piece_share_top_left_reading", floating_share(b), "pos_01 = top-left (our reading)")
    add("floating_piece_share_bottom_left_reading", floating_share(b[:, ::-1, :]), "pos_01 = bottom-left")
    diff = (b == 1).sum(axis=(1, 2)) - (b == 2).sum(axis=(1, 2))
    add("first_player_moves_first_share", float(np.isin(diff, [0, 1]).mean()), "count(+1) - count(-1) in {0, 1}")

    p1, p2 = has_four(b, 1), has_four(b, 2)
    finished = p1 | p2
    add("has_four_share", float(finished.mean()), "board already contains a four in a row")
    one = finished & (p1 != p2)
    if one.any():
        winner = np.where(p1[one], 1.0, -1.0)
        add("score_sign_matches_winner_share", float((np.sign(s[one]) == winner).mean()),
            "on boards with exactly one four: + = first player")

    # label quality: non-terminal, side to move can win immediately -> true value = win for mover
    live = ~finished
    movers = data.side_to_move(b[live])
    X = features.features_in_chunks(b[live], movers)
    can_win = X[:, features.FEATURE_NAMES.index("my_immediate_wins")] > 0
    s_mover = data.score_for_mark(s[live], movers)
    add("one_move_win_positions", int(can_win.sum()), "non-terminal, side to move can win now")
    add("one_move_win_share", float(can_win.mean()), "of boards without a four")
    for m in (1, 2):
        sel = can_win & (movers == m)
        if sel.any():
            add(f"one_move_win_mean_score_mover{m}", float(s[live][sel].mean()),
                "raw score (first player's view)")
            add(f"one_move_win_label_wrong_share_mover{m}", float((s_mover[sel] <= 0).mean()),
                "label says the mover does not win")


def audit_main_data(rows: list) -> None:
    """Score distribution, base rate and mirror pairs of the main training data."""
    ps = data.load_evaluated(drop_terminal=True)
    name = "evaluated_10M_non_terminal"
    s = ps.score

    def add(check, value, note=""):
        rows.append({"dataset": name, "check": check, "value": value, "note": note})

    add("rows", len(s))
    a = np.abs(s)
    add("score_abs_gt_0.9_share", float((a > 0.9).mean()))
    add("score_exactly_0_share", float((s == 0).mean()))
    add("score_abs_le_0.1_share", float((a <= 0.1).mean()))
    marks = data.side_to_move(ps.boards)
    y = data.binary_target(data.score_for_mark(s, marks))
    add("binary_win_share", float(y.mean()), "win = score from side to move > 0 (base rate)")

    groups = data.mirror_group_ids(ps.boards)
    sizes = np.bincount(groups)
    add("mirror_groups", int(len(sizes)))
    add("max_group_size", int(sizes.max()), "2 = a position and its mirror")
    paired = sizes[groups] > 1
    add("rows_in_mirror_pairs", int(paired.sum()))
    add("rows_in_mirror_pairs_share", float(paired.mean()))
    add("mirror_pairs", int((sizes == 2).sum()))
    order = np.argsort(groups[paired], kind="stable")
    pair_scores = s[paired][order].reshape(-1, 2)  # max group size is 2: consecutive rows = one pair
    d = np.abs(pair_scores[:, 0] - pair_scores[:, 1])
    add("mirror_pair_mean_abs_score_diff", float(d.mean()), "an exact solver would give 0")
    add("mirror_pair_sign_disagreement_share", float((np.sign(pair_scores[:, 0]) != np.sign(pair_scores[:, 1])).mean()))


def main() -> None:
    t0 = time.perf_counter()
    rows: list[dict] = []
    for name, loader in [
        ("tbrewer_c4_game_database", lambda: data.load_csv(TBREWER_CSV)),
        ("scored_1M", lambda: data.load_csv(data.SCORED_CSV)),
        ("evaluated_10M", lambda: data.load_evaluated(drop_terminal=False)),
    ]:
        audit_file(name, loader(), rows)
        print(f"{name}: done ({time.perf_counter() - t0:.0f} s)", flush=True)
    audit_main_data(rows)
    out = pd.DataFrame(rows)
    out.to_csv(config.RESULTS_DIR / "e0_data_audit.csv", index=False)
    with pd.option_context("display.max_rows", None, "display.width", 200):
        print(out.to_string(index=False))
    print(f"done in {(time.perf_counter() - t0) / 60:.1f} min")


if __name__ == "__main__":
    main()
