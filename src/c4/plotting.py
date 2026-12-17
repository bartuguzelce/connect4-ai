"""Shared Matplotlib style and export settings for project figures."""

from pathlib import Path

import matplotlib as mpl
from matplotlib.figure import Figure

from c4 import config


# One fixed colour per evaluator, used in every figure, so a reader can follow a model from
# figure to figure ("colour follows the entity"). The eight hues are a categorical palette
# checked for colour-blind separation of neighbouring slots; models beyond eight (random
# forest, dummy) and the Kaggle reference agents get neutral greys. Light hues are below 3:1
# contrast on white, so every figure names its series (legend or direct label).
EVALUATOR_COLORS: dict[str, str] = {
    "mlp": "#257de0",
    "hist_gradient_boosting": "#f47230",
    "logistic_regression": "#00b894",
    "naive_bayes": "#f2a600",
    "heuristic": "#ee7fac",
    "mamdani": "#008a17",
    "sugeno": "#6a4ce2",
    "decision_tree": "#ec4647",
    "random_forest": "#6e6e6e",
    "dummy": "#b4b4b4",
}
NEUTRAL = "#8a8a8a"  # anything that is not an evaluator (references, random / negamax agents)
EVALUATOR_LABELS: dict[str, str] = {
    "mlp": "MLP",
    "hist_gradient_boosting": "Hist. Gradient Boosting",
    "logistic_regression": "Logistic Regression",
    "naive_bayes": "Naive Bayes",
    "heuristic": "Heuristic",
    "mamdani": "Fuzzy Mamdani",
    "sugeno": "Fuzzy Sugeno",
    "decision_tree": "Decision Tree",
    "random_forest": "Random Forest",
    "dummy": "Dummy (majority)",
}


def color(name: str) -> str:
    """Fixed colour of an evaluator / model; neutral grey for anything else."""
    return EVALUATOR_COLORS.get(name, NEUTRAL)


def label(name: str) -> str:
    """Readable name of an evaluator / model."""
    return EVALUATOR_LABELS.get(name, name.replace("_", " "))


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
            "lines.linewidth": 2,
            "lines.markersize": 5,
            "savefig.dpi": config.FIGURE_DPI,
        }
    )


def save_figure(fig: Figure, filename: str) -> Path:
    """Save a figure in the project figures directory."""
    path = config.FIGURES_DIR / filename
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=config.FIGURE_DPI, bbox_inches="tight")
    import matplotlib.pyplot as plt  # closed here so scripts that draw many figures do not leak memory

    plt.close(fig)
    return path
