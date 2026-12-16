"""Shared Matplotlib style and export settings for project figures."""

from pathlib import Path

import matplotlib as mpl
from matplotlib.figure import Figure

from c4 import config


def apply_style() -> None:
    """Apply the shared style before creating figures."""
    mpl.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 10,
            "axes.titlesize": 12,
            "axes.labelsize": 10,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.grid": True,
            "axes.axisbelow": True,
            "grid.alpha": 0.25,
            "legend.frameon": False,
        }
    )


def save_figure(fig: Figure, filename: str) -> Path:
    """Save a figure in the project figures directory."""
    path = config.FIGURES_DIR / filename
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=config.FIGURE_DPI, bbox_inches="tight")
    return path
