"""Plot verified, matched quality–latency cohorts from pareto_comparison.csv."""

import argparse
from collections import defaultdict
import csv
from importlib.util import module_from_spec, spec_from_file_location
import math
from pathlib import Path

import matplotlib as mpl

from reproductions.optimization.run import ROOT, cases

mpl.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import FixedLocator, FuncFormatter, MaxNLocator, NullLocator, PercentFormatter


TASK_LABEL = {"pusht": "Push-T", "blockpush": "BlockPush", "lift": "Lift", "can": "Can",
              "square": "Square", "tool_hang": "ToolHang", "transport": "Transport"}
PHASE_LABEL = {"independent": "Frozen independent evaluation", "dev50": "Development preview",
               "screen": "Development screening preview"}
MARKER = {"A0": "o", "B0": "D", "A1": "x", "A2": "v", "A3": "^", "A4": "s",
          "A5": "P", "A6": ">", "A7": "*"}
COLOR = {"A0": "#455468", "B0": "#9a602b"}


def load_panels(path, phase, tasks, seed_start, episodes):
    cohorts = defaultdict(lambda: defaultdict(list))
    with path.open(encoding="utf-8", newline="") as stream:
        for source in csv.DictReader(stream):
            if (source["phase"] != phase or (tasks and source["task"] not in tasks) or
                    (seed_start is not None and int(source["seed_start"]) != seed_start) or
                    (episodes is not None and int(source["episodes"]) != episodes)):
                continue
            key = tuple(source[field] for field in (
                "seed_start", "episodes", "rollout_batch", "device", "gpu", "torch", "cuda_graph_enabled",
                "checkpoint_sha256", "dataset_sha256", "selection_sha256",
            ))
            row = {**source, **{f: float(source[f]) for f in ("success_rate", "wilson_low", "wilson_high", "model_ms_per_control")}}
            if (not math.isfinite(row["model_ms_per_control"]) or row["model_ms_per_control"] <= 0 or
                    not 0 <= row["wilson_low"] <= row["success_rate"] <= row["wilson_high"] <= 1 or
                    not row["quality_run"] or not row["timing_run"] or (phase == "independent" and not row["selection_sha256"])):
                raise ValueError(f"Invalid plotted evidence for {row['task']} {row['config_id']}")
            cohorts[row["task"]][key].append(row)
    requested = tasks or [task for task in TASK_LABEL if task in cohorts]
    if not requested:
        raise ValueError(f"No matched {phase} quality and timing evidence is available in {path}")
    panels = {}
    for task in requested:
        if len(cohorts[task]) != 1:
            raise ValueError(f"Select a single complete cohort for {task} using --seed-start and --episodes.")
        group, = cohorts[task].values()
        ids = {r["config_id"] for r in group}
        controls = {"A0", "B0"} if phase == "independent" else {"A0"}
        if len(ids) != len(group) or not controls <= ids or not (ids - {"A0", "B0"}):
            raise ValueError(f"{task} does not have unique timed controls and a few-step candidate in the same cohort.")
        panels[task] = group
    if len({(r['device'], r['gpu'], r['torch'], r['cuda_graph_enabled']) for group in panels.values() for r in group}) != 1:
        raise ValueError("Plot panels must share the same device, hardware and execution scope.")
    return panels


def title_for(config, available):
    if config == "A0":
        return "DP-100"
    if config == "B0":
        return "New12"
    spec = available[config]
    schedule = f"DDIM-{spec.nfe}" if spec.scheduler == "ddim" else spec.scheduler
    return f"{config}  {schedule}, C={spec.chunk}"


def check_alignment(fig, axes, output, auditor):
    fig.canvas.draw()
    # Reproducible native layout gate, even without the optional external QA utility.
    widths = [ax.get_position().width * fig.get_figwidth() * 72 for ax in axes]
    heights = [ax.get_position().height * fig.get_figheight() * 72 for ax in axes]
    if max(widths) - min(widths) > 1.5 or max(heights) - min(heights) > 1.5:
        raise RuntimeError("Panel dimensions are misaligned by over 1.5 pt.")
    if auditor:
        spec = spec_from_file_location("audit_panel_alignment", auditor)
        module = module_from_spec(spec)
        spec.loader.exec_module(module)
        module.require_matplotlib_panel_alignment(fig, json_out=f"{output}.alignment.json", strict=True,
                                                   require_panel_labels=len(axes) > 1)


def render(panels, phase, output, alignment_auditor=None):
    available = cases()
    ids = sorted({row["config_id"] for rows in panels.values() for row in rows},
                 key=lambda name: (name not in ("A0", "B0"), name))
    all_points = [row for rows in panels.values() for row in rows]
    lower = min(row["model_ms_per_control"] for row in all_points)
    upper = max(row["model_ms_per_control"] for row in all_points)
    use_log = upper / lower >= 5
    panel_count = len(panels)
    column_count = min(panel_count, 3)
    row_count = (panel_count + column_count - 1) // column_count
    legend_rows = (len(ids) + column_count + 1) // (column_count + 2)
    width = max(4.3, 2.55 * column_count + 0.45)
    height = 2.45 * row_count + 1.41 + 0.18 * legend_rows
    mpl.rcParams.update({"font.family": "sans-serif", "font.sans-serif": ["Arial", "DejaVu Sans"],
                         "font.size": 8.5, "pdf.fonttype": 42, "svg.fonttype": "none",
                         "axes.spines.right": False, "axes.spines.top": False, "axes.linewidth": 0.65,
                         "xtick.major.width": 0.65, "ytick.major.width": 0.65, "legend.frameon": False})
    fig, ax_grid = plt.subplots(row_count, column_count, figsize=(width, height), sharex=True, sharey=True, squeeze=False)
    axes = list(ax_grid.flat)
    fig.subplots_adjust(left=0.62 / width, right=1 - 0.22 / width, top=1 - 0.87 / height,
                        bottom=(1.02 + 0.18 * legend_rows) / height, wspace=0.19, hspace=0.47)
    handles = [Line2D([], [], color=COLOR.get(name, "#177e74"), marker=MARKER.get(name, "h"), markersize=5,
                      linestyle="none", label=title_for(name, available)) for name in ids]
    for index, ((task, rows), ax) in enumerate(zip(panels.items(), axes)):
        ax.patch.set_visible(False)
        if use_log:
            ax.set_xscale("log")
            ticks = [v * 10**power for power in range(-2, 4) for v in (1, 2, 5)]
            ax.xaxis.set_major_locator(FixedLocator([x for x in ticks if lower / 1.35 <= x <= upper * 1.35]))
            ax.xaxis.set_major_formatter(FuncFormatter(lambda value, _: f"{value:g}"))
            ax.xaxis.set_minor_locator(NullLocator())
            ax.tick_params(axis="x", which="minor", bottom=False)
            ax.set_xlim(lower / 1.32, upper * 1.26)
        else:
            padding = max((upper - lower) * 0.10, upper * 0.04)
            ax.set_xlim(max(0, lower - padding), upper + padding)
            ax.xaxis.set_major_locator(MaxNLocator(nbins=4))
        ax.set_ylim(-0.07, 1.08)
        ax.set_yticks([0, 0.25, 0.50, 0.75, 1])
        ax.yaxis.set_major_formatter(PercentFormatter(xmax=1, decimals=0))
        ax.grid(axis="y", alpha=0.43, color="#cbd5e1", linewidth=0.5)
        ax.set_axisbelow(True)
        ax.set_title(f"{TASK_LABEL[task]} · n={rows[0]['episodes']}", fontsize=10, pad=8)
        if len(panels) > 1:
            ax.text(0.02, 1.04, chr(ord("a") + index), fontsize=10, fontweight="bold", transform=ax.transAxes,
                    ha="left", va="top", clip_on=False)
        front = sorted((r for r in rows if r["pareto_optimal"] == "True"), key=lambda r: r["model_ms_per_control"])
        if len(front) > 1:
            ax.plot([r["model_ms_per_control"] for r in front], [r["success_rate"] for r in front], zorder=1,
                    linestyle="--", linewidth=0.65, color="#728091", alpha=0.8)
        for row in rows:
            name, center = row["config_id"], row["success_rate"]
            color = COLOR.get(name, "#177e74")
            ax.errorbar(row["model_ms_per_control"], center,
                        yerr=[[center - row["wilson_low"]], [row["wilson_high"] - center]],
                        fmt=MARKER.get(name, "h"), markersize=5, color=color, ecolor=color, capsize=2,
                        elinewidth=0.65, capthick=0.65, zorder=2 if name not in COLOR else 3)
    for ax in axes[panel_count:]:
        ax.set_visible(False)
    fig.suptitle("Success versus diffusion inference time", x=0.5, y=1 - 0.18 / height, fontsize=13, fontweight="bold")
    fig.text(0.5, 1 - 0.43 / height, PHASE_LABEL[phase], ha="center", va="top", color="#455468", fontsize=9)
    fig.supylabel("Success rate", x=0.11 / width, fontsize=9)
    fig.supxlabel(f"Synchronized batch1 model time per control step (ms){' · log axis' if use_log else ''}",
                  y=(0.55 + 0.19 * legend_rows) / height, fontsize=9)
    fig.legend(handles=handles, loc="lower center", bbox_to_anchor=(0.5, 0.21 / height),
               ncols=min(len(ids), column_count + 2), handletextpad=0.45, columnspacing=0.9)
    fig.text(0.5, 0.12 / height, "Wilson 95% intervals. Dashed lines show the empirical frontier.",
             ha="center", color="#455468", fontsize=7.5)
    output.parent.mkdir(parents=True, exist_ok=True)
    check_alignment(fig, axes[:panel_count], output, alignment_auditor)
    fig.savefig(f"{output}.svg")
    svg_path = Path(f"{output}.svg")
    svg_path.write_text("\n".join(line.rstrip() for line in svg_path.read_text(encoding="utf-8").splitlines()) + "\n",
                        encoding="utf-8")
    fig.savefig(f"{output}.pdf")
    fig.savefig(f"{output}.png", dpi=600)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=ROOT / "reports/optimization/pareto_comparison.csv")
    parser.add_argument("--output", type=Path, default=ROOT / "reports/optimization/pareto_independent")
    parser.add_argument("--phase", choices=PHASE_LABEL, default="independent")
    parser.add_argument("--tasks", choices=TASK_LABEL, nargs="+")
    parser.add_argument("--seed-start", type=int)
    parser.add_argument("--episodes", type=int)
    parser.add_argument("--alignment-auditor", type=Path)
    args = parser.parse_args()
    panels = load_panels(args.input, args.phase, args.tasks, args.seed_start, args.episodes)
    render(panels, args.phase, args.output, args.alignment_auditor)


if __name__ == "__main__":
    main()
