"""Plot the open-three membership functions used by both fuzzy evaluators."""

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np

from c4 import plotting
from c4.eval.fuzzy import THREAT_LEVELS, _threat_memberships


def main() -> None:
    plotting.apply_style()

    counts = np.linspace(0, 6, 301)
    memberships = [_threat_memberships(count) for count in counts]

    fig, ax = plt.subplots(figsize=(7, 4))
    for level in THREAT_LEVELS:
        ax.plot(counts, [row[level] for row in memberships], label=level.title())

    ax.set(
        title="Open-three threat membership functions",
        xlabel="Number of open threes",
        ylabel="Membership degree",
        ylim=(-0.03, 1.03),
    )
    ax.legend()

    path = plotting.save_figure(fig, "fuzzy_threat_memberships.png")
    plt.close(fig)
    print(f"Saved {path}")


if __name__ == "__main__":
    main()
