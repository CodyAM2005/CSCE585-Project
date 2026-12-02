"""Plot VLA layer-removal results from the CSV files in ./data.

Usage:
    python plot_results.py            # reads ./data, writes ./figures
    python plot_results.py --data data --out figures

Every CSV of results shares one schema (one row per evaluation):
    drop_position, layers_dropped, dataset, train_steps, task_id, success_rate
Averages are computed here from the raw per-task rows, never stored in the CSVs.
"""
import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
from matplotlib.ticker import PercentFormatter

# Fixed colour per number of dropped layers, so a series keeps its colour in every figure.
COLORS = {0: "#257de0", 1: "#f47230", 3: "#00b894", 12: "#f2a600"}
LABELS = {0: "Default (0 dropped)", 1: "1 layer dropped", 3: "3 layers dropped", 12: "12 layers dropped"}
INK, MUTED, GRID = "#1f1f1f", "#6b6b6b", "#e6e6e6"


def style(ax, title, ylabel="Success rate"):
    ax.set_title(title, loc="left", fontsize=12, color=INK, pad=10)
    ax.set_ylabel(ylabel, color=MUTED)
    ax.grid(axis="y", color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(GRID)
    ax.tick_params(colors=MUTED)


def load(data_dir: Path):
    tasks = pd.read_csv(data_dir / "tasks.csv")
    main = pd.read_csv(data_dir / "layer_drop_success.csv").merge(tasks, on="task_id")
    sweep = pd.read_csv(data_dir / "checkpoint_sweep.csv").merge(tasks, on="task_id")
    half_path = data_dir / "half_dataset_success.csv"
    half = pd.read_csv(half_path) if half_path.exists() else None
    return tasks, main, sweep, half


def summary_table(main: pd.DataFrame) -> pd.DataFrame:
    keys = ["drop_position", "layers_dropped"]
    all_tasks = main.groupby(keys)["success_rate"].mean().rename("avg_all_tasks")
    simple = main[main.is_simple == 1].groupby(keys)["success_rate"].mean().rename("avg_simple_tasks")
    hard = main[main.is_simple == 0].groupby(keys)["success_rate"].mean().rename("avg_hard_tasks")
    return pd.concat([all_tasks, simple, hard], axis=1).reset_index()


def plot_per_task(main, out):
    fig, axes = plt.subplots(2, 1, figsize=(10, 7.5), sharey=True)
    layers = sorted(main.layers_dropped.unique())
    width = 0.8 / len(layers)
    for ax, pos in zip(axes, ["middle", "end"]):
        sub = main[main.drop_position == pos]
        for i, L in enumerate(layers):
            d = sub[sub.layers_dropped == L].sort_values("task_id")
            ax.bar(d.task_id + (i - (len(layers) - 1) / 2) * width, d.success_rate,
                   width=width * 0.9, color=COLORS[L], label=LABELS[L])
        style(ax, f"Per-task success, layers removed from the {pos}")
        ax.set_xticks(range(10))
        ax.set_xlabel("Task", color=MUTED)
        ax.set_ylim(0, 1.05)
    axes[0].legend(frameon=False, ncol=4, loc="lower left", bbox_to_anchor=(0, 1.08))
    fig.tight_layout()
    fig.savefig(out / "per_task_success.png", dpi=200)
    plt.close(fig)


def plot_avg_vs_layers(summary, out):
    fig, axes = plt.subplots(1, 2, figsize=(10, 4), sharey=True)
    for ax, col, title in zip(axes, ["avg_all_tasks", "avg_simple_tasks"],
                              ["Average over all 10 tasks", "Average over simple tasks"]):
        for pos, marker, ls in [("middle", "o", "-"), ("end", "s", "--")]:
            d = summary[summary.drop_position == pos].sort_values("layers_dropped")
            ax.plot(d.layers_dropped, d[col], marker=marker, linestyle=ls, linewidth=2,
                    markersize=8, color=INK if pos == "middle" else MUTED,
                    label=f"Removed from {pos}")
            last = d.iloc[-1]
            ax.annotate(f"{last[col]:.1%}", (last.layers_dropped, last[col]),
                        textcoords="offset points", xytext=(6, 0), va="center",
                        fontsize=9, color=MUTED)
        style(ax, title)
        ax.set_xlabel("Layers dropped", color=MUTED)
        ax.set_xticks(sorted(summary.layers_dropped.unique()))
        ax.yaxis.set_major_formatter(PercentFormatter(1))
    axes[0].legend(frameon=False)
    fig.tight_layout()
    fig.savefig(out / "average_vs_layers_dropped.png", dpi=200)
    plt.close(fig)


def plot_checkpoints(sweep, out):
    all_avg = sweep.groupby("train_steps")["success_rate"].mean()
    simple_avg = sweep[sweep.is_simple == 1].groupby("train_steps")["success_rate"].mean()
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.plot(all_avg.index / 1000, all_avg.values, marker="o", linewidth=2, markersize=8,
            color=COLORS[1], label="All tasks")
    ax.plot(simple_avg.index / 1000, simple_avg.values, marker="s", linestyle="--", linewidth=2,
            markersize=8, color=INK, label="Simple tasks")
    pos = sweep.drop_position.iloc[0]
    style(ax, f"1-layer drop ({pos}) success across training checkpoints")
    ax.set_xlabel("Training steps (thousands)", color=MUTED)
    ax.yaxis.set_major_formatter(PercentFormatter(1))
    ax.legend(frameon=False)
    fig.tight_layout()
    fig.savefig(out / "checkpoint_sweep.png", dpi=200)
    plt.close(fig)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--data", default="data")
    p.add_argument("--out", default="figures")
    args = p.parse_args()
    data_dir, out = Path(args.data), Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    tasks, results, sweep, half = load(data_dir)
    summary = summary_table(results)
    summary.to_csv(out / "summary.csv", index=False)
    print(summary.to_string(index=False, float_format=lambda v: f"{v:.1%}"))
    if half is not None:
        print("\nHalf-dataset averages:")
        print(half.groupby("layers_dropped")["success_rate"].mean().map("{:.1%}".format).to_string())

    plot_per_task(results, out)
    plot_avg_vs_layers(summary, out)
    plot_checkpoints(sweep, out)
    print(f"\nFigures saved to {out.resolve()}")


if __name__ == "__main__":
    main()
