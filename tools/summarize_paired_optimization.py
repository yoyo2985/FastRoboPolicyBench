"""Quantify frozen paired success differences and the original engineering targets."""
import csv
import json
import math
from pathlib import Path

import numpy as np


def main():
    root = Path(__file__).resolve().parents[1]
    reports = root / "reports/optimization"
    with (reports / "paired_flips.csv").open(encoding="utf-8", newline="") as stream:
        comparisons = list(csv.DictReader(stream))
    with (reports / "timing_results.csv").open(encoding="utf-8", newline="") as stream:
        timing = {(row["task"], row["config_id"]): row for row in csv.DictReader(stream)}
    results = []
    for row in comparisons:
        if row["phase"] != "independent" or row["from_config"] != "A0":
            continue
        first = json.loads((root / row["from_run"] / "episodes.json").read_bytes())
        second = json.loads((root / row["to_run"] / "episodes.json").read_bytes())
        assert [r["seed"] for r in first] == [r["seed"] for r in second]
        delta = np.array([int(b["success"]) - int(a["success"]) for a, b in zip(first, second, strict=True)])
        rng = np.random.default_rng(42)
        distribution = delta[rng.integers(0, len(delta), (100000, len(delta)))].mean(axis=1)
        low, high = np.quantile(distribution, [0.025, 0.975]) * 100
        gain, loss = int(row["gain"]), int(row["loss"])
        discordant = gain + loss
        p = min(1.0, 2 * sum(math.comb(discordant, i) for i in range(min(gain, loss) + 1)) /
                2 ** discordant) if discordant else 1.0
        base, candidate = timing[row["task"], "A0"], timing[row["task"], row["to_config"]]
        model_reduction = 1 - float(candidate["model_ms_per_control"]) / float(base["model_ms_per_control"])
        wall_reduction = 1 - float(candidate["batch10_seconds"]) / float(base["batch10_seconds"])
        results.append({"task": row["task"], "config_id": row["to_config"], "paired_n": len(delta),
                        "gain": gain, "loss": loss, "delta_pp": delta.mean() * 100,
                        "paired_bootstrap_95_low_pp": low, "paired_bootstrap_95_high_pp": high,
                        "mcnemar_exact_two_sided_p_unadjusted": p,
                        "model_time_reduction_percent": 100 * model_reduction,
                        "batch10_time_reduction_percent": 100 * wall_reduction,
                        "point_estimate_within_minus_5_pp": delta.mean() >= -0.05,
                        "model_reduction_at_least_50_percent": model_reduction >= 0.5,
                        "batch10_reduction_at_least_30_percent": wall_reduction >= 0.3})
    with (reports / "paired_uncertainty.csv").open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=results[0].keys())
        writer.writeheader()
        writer.writerows(results)
    for row in results:
        print(f"{row['task']} {row['config_id']}: {row['delta_pp']:+.1f} pp, paired bootstrap "
              f"[{row['paired_bootstrap_95_low_pp']:.1f}, {row['paired_bootstrap_95_high_pp']:.1f}] pp, "
              f"exact McNemar p={row['mcnemar_exact_two_sided_p_unadjusted']:.4f}")


if __name__ == "__main__":
    main()
