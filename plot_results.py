"""Plot layer-pruning results from data/ into figures/. Usage: uv run plot_results.py"""
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd

ROOT = Path(__file__).parent
OUT = ROOT / "figures"
EPISODES = 50  # evaluation episodes per task
LAYERS = [0, 1, 3, 12]
LABELS = ["Default Model", "1-Layer Drop", "3-Layer Drop", "12-Layer Drop"]
STYLE = dict(color=["tab:orange", "lightgreen", "limegreen", "darkgreen"],
             style=["-", "--", "--", "--"], linewidth=3, grid=True, figsize=(10, 6))


def save_plot(df, filename, **kwargs):
    df.plot(**STYLE, **kwargs).legend(title=None)
    plt.tight_layout()
    plt.savefig(OUT / filename, dpi=200)
    plt.close()


OUT.mkdir(exist_ok=True)
results = pd.read_csv(ROOT / "data" / "layer_drop_success.csv")

for position in ["middle", "end"]:
    # One row per task, one column per number of dropped layers
    rates = results[results.drop_position == position].pivot(
        index="task_id", columns="layers_dropped", values="success_rate")[LAYERS]
    rates.columns = LABELS
    title = f"{position.title()} Layer Pruning: Model Performance"

    # Running total of successes, starting from (0, 0)
    totals = (rates * EPISODES).cumsum()
    totals.index = (totals.index + 1) * EPISODES
    totals.loc[0] = 0
    save_plot(totals.sort_index(), f"{position}_cumulative_success.png", title=title,
              xlabel="Total Episodes", ylabel="Successful Episodes")

    save_plot(rates * 100, f"{position}_per_task_success.png", title=f"{title} Cont.",
              xlabel="Task #", ylabel="Task Success Rate (%)", ylim=(0, 120), xticks=range(10))

    print(f"{title}, average success:\n{rates.mean().map('{:.1%}'.format).to_string()}\n")

# Latency: one bar per model, labeled with its latency and speedup
latency = pd.read_csv(ROOT / "data" / "latency.csv")
ms = latency.median_total_latency_ms
ax = ms.plot.bar(color=STYLE["color"], figsize=(10, 6), rot=0, title="End Layer Pruning: Latency",
                 xlabel="", ylabel="Median Total Latency (ms)", ylim=(0, ms.max() * 1.2))
ax.set_xticklabels(LABELS)
ax.bar_label(ax.containers[0], padding=3,
             labels=[f"{t:.1f} ms\n({s:.2f}x speedup)" for t, s in zip(ms, latency.speedup)])
plt.tight_layout()
plt.savefig(OUT / "end_latency.png", dpi=200)
plt.close()
