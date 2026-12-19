"""Dataset loading for Connect Four positions (Kaggle "10M Connect 4 positions & evaluations").

Verified format of the raw CSVs (see CLAUDE.md §12.1):
  * ``pos_01 … pos_42``: cells in row-major order, ``pos_01`` = top-left (same as Kaggle,
    ``index = r*7 + c``, row 0 = top).
  * Cell values: ``+1`` = first player, ``-1`` = second player, ``0`` = empty.
  * ``winner``: a score in [-1, 1] from the FIRST player's point of view (not the side to move).
  * ``last_player``: who made the last move (redundant: derivable from the board).
  * ``is_terminal`` (evaluated file only): 1 if the game is already over.

This module converts boards to the project encoding of CLAUDE.md §6.1
(``np.int8``, shape (6, 7), 0 empty / 1 first player / 2 second player) and builds
mirror-group ids used by GroupKFold so a position and its mirror never end up in
different folds (data leakage, W7).

Run ``python -m c4.data`` once to convert the 10M CSV into fast ``.npy`` files.
"""

from __future__ import annotations

import argparse
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import GroupShuffleSplit

from c4 import config

# --- Files -------------------------------------------------------------------
EVALUATED_CSV: Path = config.RAW_1M_DIR / "C4_dataset_evaluated.csv"  # 10M rows, main data
SCORED_CSV: Path = config.RAW_1M_DIR / "connect4_dataset_scored.csv"  # 1M rows, noisy labels
EVALUATED_CACHE: Path = config.PROCESSED_DIR / "evaluated"

POS_COLS: list[str] = [f"pos_{i:02d}" for i in range(1, config.ROWS * config.COLS + 1)]

# --- Target classes -----------------------------------------------------------
# Decision (CLAUDE.md §12, 7 Dec): BINARY target. win = score > 0 for the side to move.
# LearnedEval returns P(win) - P(loss) = 2 * P(win) - 1.
BIN_LOSS, BIN_WIN = 0, 1
BINARY_CLASSES: tuple[int, ...] = (BIN_LOSS, BIN_WIN)

# Optional 3-class variant (option A, only for extra analysis).
LOSS, DRAW, WIN = -1, 0, 1
CLASSES: tuple[int, ...] = (LOSS, DRAW, WIN)


def binary_target(score_for_mover: np.ndarray) -> np.ndarray:
    """Main target: 1 (win) if the score from the side to move's view is > 0, else 0 (loss)."""
    return (np.asarray(score_for_mover) > 0).astype(np.int8)


@dataclass
class PositionSet:
    """A batch of positions in project encoding.

    boards:      (n, 6, 7) int8, 0 empty / 1 first player / 2 second player
    score:       (n,) float32 in [-1, 1], from the FIRST player's point of view
    is_terminal: (n,) bool, or None if the source file has no such column
    """

    boards: np.ndarray
    score: np.ndarray
    is_terminal: np.ndarray | None

    def __len__(self) -> int:
        return len(self.score)

    def subset(self, idx: np.ndarray) -> "PositionSet":
        term = None if self.is_terminal is None else self.is_terminal[idx]
        return PositionSet(self.boards[idx], self.score[idx], term)


# --- Conversion ---------------------------------------------------------------
def csv_cells_to_boards(cells: np.ndarray) -> np.ndarray:
    """(n, 42) array of {+1, -1, 0} -> (n, 6, 7) int8 boards in project encoding (-1 -> 2)."""
    cells = np.asarray(cells, dtype=np.int8)
    boards = np.where(cells == -1, np.int8(2), cells).astype(np.int8)
    return boards.reshape(-1, config.ROWS, config.COLS)


def side_to_move(boards: np.ndarray) -> np.ndarray:
    """Mark (1 or 2) of the player to move. Player 1 always moves first."""
    b = np.asarray(boards).reshape(-1, config.ROWS * config.COLS)
    n1 = (b == 1).sum(axis=1)
    n2 = (b == 2).sum(axis=1)
    return np.where(n1 == n2, 1, 2).astype(np.int8)


def score_for_mark(score: np.ndarray, mark: np.ndarray | int) -> np.ndarray:
    """Turn a first-player score into the score from `mark`'s point of view."""
    return np.where(np.asarray(mark) == 1, score, -score).astype(np.float32)


def score_to_class(score: np.ndarray, tau: float) -> np.ndarray:
    """Map scores to WIN (> tau), LOSS (< -tau) or DRAW (|score| <= tau).

    tau is a modelling choice (CLAUDE.md §12, open decision): choose it on training data only.
    """
    if not 0 <= tau < 1:
        raise ValueError(f"tau must be in [0, 1), got {tau}")
    score = np.asarray(score)
    return np.where(score > tau, WIN, np.where(score < -tau, LOSS, DRAW)).astype(np.int8)


# --- Mirror groups ------------------------------------------------------------
def canonical_boards(boards: np.ndarray) -> np.ndarray:
    """Vectorised canonical form: the lexicographically smaller of a board and its mirror.

    Matches the definition of ``board.canonical_key`` (CLAUDE.md §6.1: min(board, mirror)),
    but works on millions of boards at once.
    """
    n = len(boards)
    a = np.ascontiguousarray(boards).reshape(n, -1)
    b = np.ascontiguousarray(boards[:, :, ::-1]).reshape(n, -1)
    diff = a != b
    first = diff.argmax(axis=1)  # first cell where board and mirror differ
    rows = np.arange(n)
    a_smaller = ~diff.any(axis=1) | (a[rows, first] < b[rows, first])
    return np.where(a_smaller[:, None], a, b).reshape(boards.shape)


def mirror_group_ids(boards: np.ndarray) -> np.ndarray:
    """Integer group id per board; a board and its mirror image get the same id."""
    canon = np.ascontiguousarray(canonical_boards(boards)).reshape(len(boards), -1)
    as_void = canon.view(np.dtype((np.void, canon.shape[1]))).ravel()
    _, ids = np.unique(as_void, return_inverse=True)
    return ids.astype(np.int64)



def mirror_augment(boards: np.ndarray, *arrays: np.ndarray) -> tuple[np.ndarray, ...]:
    """Data augmentation by left-right symmetry (used by E4).

    A mirrored position has the same value for the side to move, so every non-symmetric board
    gets a mirrored copy with the SAME label. Symmetric boards are not copied (the copy would be
    an exact duplicate), and exact duplicates that appear anyway (e.g. both a position and its
    mirror were already sampled) are dropped, keeping the first occurrence.

    Returns (boards, *arrays, is_copy): the extra arrays (labels, ...) are copied along with
    their boards; is_copy marks the added mirror images.
    """
    boards = np.asarray(boards)
    mirrored = np.ascontiguousarray(boards[:, :, ::-1])
    asym = ~(boards == mirrored).all(axis=(1, 2))
    out_boards = np.concatenate([boards, mirrored[asym]])
    out_arrays = [np.concatenate([np.asarray(a), np.asarray(a)[asym]]) for a in arrays]
    is_copy = np.r_[np.zeros(len(boards), bool), np.ones(int(asym.sum()), bool)]

    flat = np.ascontiguousarray(out_boards).reshape(len(out_boards), -1)
    _, first = np.unique(flat.view(np.dtype((np.void, flat.shape[1]))).ravel(), return_index=True)
    keep = np.sort(first)
    return (out_boards[keep], *[a[keep] for a in out_arrays], is_copy[keep])


# --- The project's single untouched test set ----------------------------------
FINAL_TEST_GROUPS = 200_000  # mirror GROUPS (= 214,876 positions of the 9M non-terminal ones)


def final_split(groups: np.ndarray, test_groups: int = FINAL_TEST_GROUPS,
                seed: int = config.SEED) -> tuple[np.ndarray, np.ndarray]:
    """(pool, test) indices into ALL non-terminal positions of load_evaluated(), split by mirror group.

    This is the one test set the final models and E3 are scored on. It is fixed BEFORE any model
    selection: every experiment that tunes or compares hyperparameters (E2, the validation
    curves of E2c) samples only from `pool`, so neither a test position nor its mirror image can
    influence a hyperparameter choice (W7: the test set is used once, at the end).
    `groups` must be data.mirror_group_ids(load_evaluated().boards).
    """
    split = GroupShuffleSplit(n_splits=1, test_size=test_groups, random_state=seed)
    return next(split.split(np.zeros(len(groups)), groups=groups))

# --- Loading ------------------------------------------------------------------
def load_csv(path: Path | str, nrows: int | None = None) -> PositionSet:
    """Read one of the Kaggle CSVs into a PositionSet (slow for 10M rows: use the cache)."""
    path = Path(path)
    header = pd.read_csv(path, nrows=0).columns
    dtypes = {c: np.int8 for c in POS_COLS}
    dtypes["winner"] = np.float32
    usecols = POS_COLS + ["winner"] + (["is_terminal"] if "is_terminal" in header else [])
    if "is_terminal" in header:
        dtypes["is_terminal"] = np.int8
    df = pd.read_csv(path, nrows=nrows, usecols=usecols, dtype=dtypes)
    boards = csv_cells_to_boards(df[POS_COLS].to_numpy())
    score = df["winner"].to_numpy(dtype=np.float32)
    term = df["is_terminal"].to_numpy().astype(bool) if "is_terminal" in df else None
    return PositionSet(boards, score, term)


def build_cache(csv_path: Path = EVALUATED_CSV, out_dir: Path = EVALUATED_CACHE) -> Path:
    """Convert the CSV once into .npy files that load in seconds (and can be memory-mapped)."""
    out_dir.mkdir(parents=True, exist_ok=True)
    data = load_csv(csv_path)
    np.save(out_dir / "boards.npy", data.boards)
    np.save(out_dir / "score.npy", data.score)
    if data.is_terminal is not None:
        np.save(out_dir / "is_terminal.npy", data.is_terminal)
    return out_dir


def load_evaluated(
    n: int | None = None,
    drop_terminal: bool = True,
    seed: int = config.SEED,
    cache_dir: Path = EVALUATED_CACHE,
) -> PositionSet:
    """Main training data: the 10M evaluated positions, from the .npy cache.

    drop_terminal: eval_fn is only called on non-terminal leaves (CLAUDE.md §6.2), so by
        default finished games are removed: training data should look like what the model
        sees during play.
    n: if given, a random sample of n positions (fixed seed -> same sample every run).
    """
    if not (cache_dir / "boards.npy").exists():
        raise FileNotFoundError(f"No cache in {cache_dir}. Run once:  python -m c4.data")
    boards = np.load(cache_dir / "boards.npy", mmap_mode="r")
    score = np.load(cache_dir / "score.npy", mmap_mode="r")
    term = np.load(cache_dir / "is_terminal.npy", mmap_mode="r")

    idx = np.flatnonzero(~term) if drop_terminal else np.arange(len(score))
    if n is not None and n < len(idx):
        rng = np.random.default_rng(seed)
        idx = np.sort(rng.choice(idx, size=n, replace=False))
    return PositionSet(np.asarray(boards[idx]), np.asarray(score[idx]), np.asarray(term[idx]))


def main() -> None:
    parser = argparse.ArgumentParser(description="Convert the 10M evaluated CSV into .npy files.")
    parser.add_argument("--csv", type=Path, default=EVALUATED_CSV)
    parser.add_argument("--out", type=Path, default=EVALUATED_CACHE)
    args = parser.parse_args()
    t0 = time.perf_counter()
    out = build_cache(args.csv, args.out)
    print(f"Cached {args.csv.name} -> {out} in {time.perf_counter() - t0:.0f} s")


if __name__ == "__main__":
    main()
