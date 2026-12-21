"""E6: compare agent move cost and win rate against the heuristic agent."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

from c4 import config, plotting

MODES = ("depth", "time")


def summarize(output_dir: Path, costs: pd.DataFrame) -> pd.DataFrame:
    tournament = pd.read_csv(output_dir / "e5_tournament.csv")
    head_to_head = tournament[tournament["opponent"] == "heuristic"]
    summaries = []
    for mode in MODES:
        records = head_to_head[head_to_head["mode"] == mode]
        if records.empty:
            continue
        games = pd.read_csv(output_dir / f"e5_{mode}_games.csv")
        moves = pd.read_csv(output_dir / f"e5_{mode}_moves.csv")
        against_heuristic = games[(games["first_agent"] == "heuristic") | (games["second_agent"] == "heuristic")]
        relevant = moves[moves["game_id"].isin(against_heuristic["game_id"])]
        measurements = relevant.groupby("agent", as_index=False).agg(
            moves=("move_ms", "size"), mean_move_ms=("move_ms", "mean"),
            median_move_ms=("move_ms", "median"), mean_search_ms=("search_ms", "mean"),
            mean_depth=("depth", "mean"), mean_nodes=("nodes", "mean"),
        )
        summaries.append(records.merge(measurements, on="agent", validate="one_to_one"))
    if not summaries:
        raise SystemExit("E6 needs E5 games against the heuristic agent.")
    result = pd.concat(summaries, ignore_index=True).merge(costs, on="agent", how="left", validate="many_to_one")
    result["pareto"] = False
    for _, group in result.groupby("mode"):
        for idx, row in group.iterrows():
            faster = group["mean_move_ms"] <= row["mean_move_ms"]
            stronger = group["win_rate"] >= row["win_rate"]
            strict = (group["mean_move_ms"] < row["mean_move_ms"]) | (group["win_rate"] > row["win_rate"])
            result.loc[idx, "pareto"] = not (faster & stronger & strict).any()
    return result


def draw_f6(summary: pd.DataFrame, path: Path) -> None:
    plotting.apply_style()
    modes = [mode for mode in MODES if mode in set(summary["mode"])]
    fig, axes = plt.subplots(1, len(modes), figsize=(7 * len(modes), 4.8), squeeze=False,
                             layout="constrained")
    for mode, ax in zip(modes, axes[0]):
        data = summary[summary["mode"] == mode]
        frontier = data[data["pareto"]].sort_values("mean_move_ms")
        ax.plot(frontier["mean_move_ms"], frontier["win_rate"], color=plotting.NEUTRAL,
                linestyle="--", linewidth=1.2, label="Pareto frontier")
        for row in data.itertuples():
            name = plotting.label(row.agent)
            if pd.notna(row.mean_depth):
                name += f" (depth {row.mean_depth:.1f})"
            ax.errorbar(row.mean_move_ms, row.win_rate,
                        yerr=[[row.win_rate - row.wilson_low], [row.wilson_high - row.win_rate]],
                        fmt="o", label=name, color=plotting.color(row.agent), capsize=2)
        ax.set(xscale="log", xlabel="Mean agent call time per move (ms, log scale)",
               ylabel="Win rate against heuristic", ylim=(-0.03, 1.03), title=f"Equal {mode}")
        ax.yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1))
        ax.legend(loc="best", fontsize=8)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=config.FIGURE_DPI)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--output-dir", type=Path, default=config.RESULTS_DIR, help="E5 input and E6 output folder")
    parser.add_argument("--evaluation-cost", type=Path, default=config.RESULTS_DIR / "e2d_evaluators.csv")
    args = parser.parse_args()
    costs = pd.read_csv(args.evaluation_cost, usecols=["evaluator", "call_us"]).rename(
        columns={"evaluator": "agent", "call_us": "e2d_eval_call_us"}
    )
    summary = summarize(args.output_dir, costs)
    output = args.output_dir / "e6_speed_strength.csv"
    summary.to_csv(output, index=False)
    draw_f6(summary, args.output_dir / "figures" / "f6_speed_strength.png")
    print(f"Saved {len(summary)} rows to {output}")


if __name__ == "__main__":
    main()
