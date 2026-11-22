"""Render the three accepted seven-task summary figures from current_baseline.csv.

  * seven_task_success   success rate with Wilson 95% intervals (grouped bars)
  * seven_task_model_ms  synchronized batch1 model time per control step
  * seven_task_batch10   batch10 whole-run wall clock (log axis, dot plot)

The data is the same accepted baseline the quick-start table prints; the CSV is
the table view, and the headline fast_dp series carries direct labels (relief
for its palette slot). Colors are the validated categorical slots 1-3, assigned
by policy identity and reused across all figures.

    python -m reproductions.optimization.plot_summary
"""

import csv
from pathlib import Path

import matplotlib as mpl

from reproductions.optimization.run import ROOT

mpl.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import FixedLocator, NullLocator, PercentFormatter

BASELINE = ROOT / "reports" / "optimization" / "current_baseline.csv"
OUT_DIR = ROOT / "reports" / "optimization" / "figures"
TASK_ORDER = ("pusht", "blockpush", "lift", "can", "square", "tool_hang", "transport")
TASK_LABEL = {"pusht": "Push-T", "blockpush": "BlockPush", "lift": "Lift", "can": "Can",
              "square": "Square", "tool_hang": "ToolHang", "transport": "Transport"}
POLICY_LABEL = {"dp100": "DP-100", "new12": "New12", "fast_dp": "Fast DP"}
COLOR = {"dp100": "#2a78d6", "new12": "#eb6834", "fast_dp": "#1baf7a"}
INK = "#0b0b0b"
MUTED = "#52514e"
GRID = "#e1e0d9"
AXIS = "#c3c2b7"


def load_rows():
    rows = []
    with BASELINE.open(encoding="utf-8", newline="") as stream:
        for source in csv.DictReader(stream):
            rows.append({**source,
                         "success_rate": float(source["success_rate"]),
                         "wilson_low": float(source["wilson_low"]),
                         "wilson_high": float(source["wilson_high"]),
                         "model_ms_per_control": float(source["model_ms_per_control"]),
                         "batch10_seconds": float(source["batch10_seconds"]),
                         "success_count": int(source["success_count"])})
    return rows


def style():
    mpl.rcParams.update({"font.family": "sans-serif", "font.sans-serif": ["Arial", "DejaVu Sans"],
                         "font.size": 9, "pdf.fonttype": 42, "svg.fonttype": "none",
                         "axes.spines.right": False, "axes.spines.top": False, "axes.linewidth": 0.65,
                         "axes.edgecolor": AXIS, "xtick.major.width": 0.65, "ytick.major.width": 0.65,
                         "legend.frameon": False, "axes.labelcolor": INK, "text.color": INK,
                         "xtick.color": MUTED, "ytick.color": MUTED})


def legend_handles():
    from matplotlib.lines import Line2D
    return [Line2D([], [], marker="s", markersize=7, color=COLOR[policy], linestyle="none",
                   label=POLICY_LABEL[policy]) for policy in ("dp100", "new12", "fast_dp")]


def positions():
    # Three series per task group with a 2px-equivalent gap between adjacent bars.
    return {"dp100": -0.27, "new12": 0.0, "fast_dp": 0.27}


def finish(fig, name, title, subtitle, footnote, log_y=False, ylabel=""):
    fig.suptitle(title, x=0.5, y=0.99, fontsize=13, fontweight="bold")
    fig.text(0.5, 0.945, subtitle, ha="center", va="top", color=MUTED, fontsize=9)
    fig.text(0.5, 0.018, footnote, ha="center", color=MUTED, fontsize=7.5)
    axes = fig.axes
    for ax in axes:
        ax.set_axisbelow(True)
        ax.grid(axis="y", alpha=0.43, color=GRID, linewidth=0.5)
        ax.tick_params(length=0)
    fig.supylabel(ylabel, x=0.055, fontsize=9)
    fig.legend(handles=legend_handles(), loc="lower center", bbox_to_anchor=(0.5, 0.02),
               ncols=3, handletextpad=0.45, columnspacing=1.1)
    fig.subplots_adjust(left=0.115, right=0.985, top=0.855, bottom=0.13)
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    for suffix in ("svg", "pdf", "png"):
        path = OUT_DIR / f"{name}.{suffix}"
        fig.savefig(path, dpi=600 if suffix == "png" else None)
        print(f"wrote {path.relative_to(ROOT)}")
    plt.close(fig)


def figure_success(rows):
    fig, ax = plt.subplots(figsize=(9.2, 3.4))
    offset = positions()
    tasks = [task for task in TASK_ORDER if any(row["task"] == task for row in rows)]
    for row in rows:
        task_index = tasks.index(row["task"])
        center = row["success_rate"]
        ax.bar(task_index + offset[row["policy"]], center * 100, width=0.25, color=COLOR[row["policy"]],
               yerr=[[(center - row["wilson_low"]) * 100], [(row["wilson_high"] - center) * 100]],
               error_kw=dict(ecolor=MUTED, elinewidth=0.65, capsize=2, capthick=0.65), zorder=3)
        if row["policy"] == "fast_dp":
            ax.text(task_index + offset["fast_dp"], row["wilson_high"] * 100 + 2.5, f"{row['success_count']}",
                    ha="center", va="bottom", fontsize=8, color=INK)
    ax.set_xticks(range(len(tasks)), [TASK_LABEL[task] for task in tasks])
    ax.set_ylim(0, 112)
    ax.set_yticks([0, 25, 50, 75, 100])
    ax.yaxis.set_major_formatter(PercentFormatter(decimals=0))
    ax.axhline(100, color=AXIS, linewidth=0.5, zorder=2)
    finish(fig, "seven_task_success", "Success rate by task and policy",
           "50 frozen scenes per task per policy (13200000–13200049 for Push-T, BlockPush, Transport; 13300000–13300049 for the rest)",
           "Wilson 95% intervals. Fast DP bars are direct-labeled with successes per 50. Source: current_baseline.csv.",
           ylabel="Success rate")


def figure_model(rows):
    fig, ax = plt.subplots(figsize=(9.2, 3.4))
    offset = positions()
    tasks = [task for task in TASK_ORDER if any(row["task"] == task for row in rows)]
    for row in rows:
        task_index = tasks.index(row["task"])
        value = row["model_ms_per_control"]
        ax.bar(task_index + offset[row["policy"]], value, width=0.25, color=COLOR[row["policy"]], zorder=3)
        if row["policy"] == "fast_dp":
            ax.text(task_index + offset["fast_dp"], value + 1.6, f"{value:.1f}",
                    ha="center", va="bottom", fontsize=8, color=INK)
    ax.set_xticks(range(len(tasks)), [TASK_LABEL[task] for task in tasks])
    ax.set_ylim(0, 72)
    finish(fig, "seven_task_model_ms", "Model time per control step by task and policy",
           "Synchronized batch1 model trace, 160 control steps on a held-out demonstration",
           "Fast DP bars are direct-labeled in ms; all policies share one frozen checkpoint per task. Source: current_baseline.csv.",
           ylabel="Model time per control step (ms)")


def figure_batch10(rows):
    fig, ax = plt.subplots(figsize=(9.2, 3.4))
    offset = positions()
    tasks = [task for task in TASK_ORDER if any(row["task"] == task for row in rows)]
    values_by_task = {}
    for row in rows:
        values_by_task.setdefault(row["task"], {})[row["policy"]] = row["batch10_seconds"]
    for row in rows:
        task_index = tasks.index(row["task"])
        value = row["batch10_seconds"]
        ax.plot(task_index + offset[row["policy"]], value, marker="o", markersize=5.5,
                color=COLOR[row["policy"]], linestyle="none", zorder=3,
                markeredgecolor="#fcfcfb", markeredgewidth=1.0)
        if row["policy"] == "fast_dp":
            others = [v for policy, v in values_by_task[row["task"]].items() if policy != "fast_dp"]
            blocked = any(value <= other <= value * 1.28 for other in others)
            label_y, va = (value * 0.84, "top") if blocked else (value * 1.16, "bottom")
            ax.text(task_index + offset["fast_dp"], label_y, f"{value:.0f}",
                    ha="center", va=va, fontsize=8, color=INK)
    ax.set_yscale("log")
    ax.set_ylim(2.6, 300)
    ax.set_yticks([5, 10, 20, 50, 100, 200])
    ax.yaxis.set_major_locator(FixedLocator([5, 10, 20, 50, 100, 200]))
    ax.yaxis.set_major_formatter(lambda value, _: f"{value:g}")
    ax.yaxis.set_minor_locator(NullLocator())
    ax.set_xticks(range(len(tasks)), [TASK_LABEL[task] for task in tasks])
    finish(fig, "seven_task_batch10", "Whole-batch wall clock by task and policy",
           "Ten-scene batch10 evaluation through completion or horizon, same scenes across policies",
           "Log axis; Fast DP points are direct-labeled in seconds. Transport and ToolHang are 700-step simulation-bound tasks. Source: current_baseline.csv.",
           ylabel="Batch10 wall clock (s, log)")


def main():
    style()
    rows = load_rows()
    figure_success(rows)
    figure_model(rows)
    figure_batch10(rows)


if __name__ == "__main__":
    main()
