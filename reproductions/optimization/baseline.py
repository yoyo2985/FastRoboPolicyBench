"""Write reports/optimization/current_baseline.csv from the verified run artifacts.

One row per task per accepted policy: the strict DP-100 comparator (A0), the
new12 reference (B0) and the selected fast config from
reproductions/configs/fast_diffusion/<task>.json. Quality comes from the
independent phase (seeds 13200000-13200049) and timing from the timing phase
(10 scenes, batch10 wall clock plus the synchronized model trace). Rerun this
after extending the fast configs to new tasks.
"""

import csv
from pathlib import Path

from reproductions.optimization.run import ROOT, json_from

REPORTS = ROOT / "reports" / "optimization"
CONFIG_DIR = ROOT / "reproductions" / "configs" / "fast_diffusion"

FIELDS = ("task", "config_id", "policy", "success_count", "episodes", "success_rate", "wilson_low",
          "wilson_high", "mean_score", "evaluation_wall_seconds", "batch10_seconds",
          "model_ms_per_control", "model_nfe_per_control")


def load(name):
    with (REPORTS / name).open(encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream))


def row_for(quality, timing):
    return {key: quality.get(key, timing.get(key)) for key in FIELDS}


def main():
    qualities = {(row["task"], row["config_id"]): row for row in load("quality_results.csv")
                 if row["phase"] == "independent"}
    timings = {(row["task"], row["config_id"]): row for row in load("timing_results.csv")}
    rows = []
    for task in ("pusht", "blockpush", "transport", "lift", "can", "square", "tool_hang"):
        config = json_from(CONFIG_DIR / f"{task}.json")
        fast = config["selected_config"]
        for config_id, policy in (("A0", "dp100"), ("B0", "new12"), (fast, "fast_dp")):
            quality = qualities[(task, config_id)]
            timing = timings[(task, config_id)]
            rows.append({**row_for(quality, timing), "policy": policy,
                         "task": task, "config_id": config_id})
    with (REPORTS / "current_baseline.csv").open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=FIELDS)
        writer.writeheader()
        writer.writerows(rows)
    print(f"wrote {REPORTS / 'current_baseline.csv'} ({len(rows)} rows)")


if __name__ == "__main__":
    main()
