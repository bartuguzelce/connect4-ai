"""Project-wide constants and paths.

Every module and experiment imports from here so that the board size,
random seed and file locations are defined in exactly one place.
"""

from pathlib import Path

# --- Reproducibility -------------------------------------------------------
SEED: int = 42

# --- Game rules (Kaggle ConnectX: rows=6, columns=7, inarow=4) --------------
ROWS: int = 6
COLS: int = 7
INAROW: int = 4

# Terminal scores used by search.py: win = +WIN_SCORE - ply, loss = -WIN_SCORE + ply.
WIN_SCORE: int = 1000

# Center-out move ordering for alpha-beta (CLAUDE.md §6.3).
MOVE_ORDER: tuple[int, ...] = (3, 2, 4, 1, 5, 0, 6)

# --- Paths -----------------------------------------------------------------
# src/c4/config.py -> parents[2] is the repository root.
ROOT_DIR: Path = Path(__file__).resolve().parents[2]

DATA_DIR: Path = ROOT_DIR / "data"
RAW_DIR: Path = DATA_DIR / "raw"
PROCESSED_DIR: Path = DATA_DIR / "processed"

# One sub-folder per Kaggle dataset (filled by the download commands in README.md).
RAW_UCI_DIR: Path = RAW_DIR / "uci"
RAW_1M_DIR: Path = RAW_DIR / "1m"

MODELS_DIR: Path = ROOT_DIR / "models"
RESULTS_DIR: Path = ROOT_DIR / "results"
FIGURES_DIR: Path = RESULTS_DIR / "figures"
FIGURE_DPI: int = 300
