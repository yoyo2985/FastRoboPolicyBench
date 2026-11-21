"""Generate or refresh per-task fast-policy config files from the verified receipts.

The choice table records the configs accepted after the independent validation
(seeds 13200000-13200049, tags independent_20261121a / timing_20261121a). The
weight and dataset paths plus hashes are pulled from the frozen receipts so the
configs cannot drift from the verified assets. Add rows here when new tasks are
accepted (see docs/optimization/07_seven_task_extension.md).
"""

import json
from pathlib import Path

from reproductions.optimization.run import ROOT, json_from

CONFIG_DIR = ROOT / "reproductions" / "configs" / "fast_diffusion"
WEIGHTS = ROOT / "reports" / "public_baseline_receipts_20261120.json"
DATASETS = ROOT / "reports" / "dataset_inventory_20261120.json"

# task -> (selected config id, nfe, action chunk, rollout batch, selection basis)
CHOICES = {
    "pusht": ("A3", 20, 8, 10,
              "independent_20261121a: A3 29/50 vs A0 31/50, Wilson overlap; batch10 4.8 s vs 19.9 s"),
    "blockpush": ("A7", 10, 4, 10,
                  "independent_20261121a: A7 13/50 vs A0 6/50, Wilson overlap; batch10 17.2 s vs 35.7 s"),
    "transport": ("A3", 20, 8, 2,
                  "independent_20261121a: A3 43/50 vs A0 44/50, Wilson overlap; batch10 180.0 s vs 208.1 s"),
    "lift": ("A4", 10, 8, 10,
             "independent_4tasks_20261121a: A4 50/50 vs A0 50/50, Wilson overlap; A3 50/50 also retained"),
    "can": ("A4", 10, 8, 10,
            "independent_4tasks_20261121a: A4 49/50 vs A0 48/50, Wilson overlap; A3 49/50 also retained"),
    "square": ("A4", 10, 8, 10,
               "independent_4tasks_20261121a: A4 49/50 vs A0 49/50, Wilson overlap; A3 48/50 kept as reference"),
    "tool_hang": ("A3", 20, 8, 2,
                  "independent_4tasks_20261121a: A3 26/50 vs A0 26/50, Wilson overlap; dev group showed -8 pp"),
}


def build(task):
    selected, nfe, chunk, batch, basis = CHOICES[task]
    weights = {item["task"]: item for item in json_from(WEIGHTS)}
    datasets = {item["task"]: item for item in json_from(DATASETS)}
    weight, dataset = weights[task], datasets[task]
    config = {
        "task": task,
        "policy": "fast_dp",
        "selected_config": selected,
        "scheduler": "ddim",
        "nfe": nfe,
        "action_chunk": chunk,
        "rollout_batch": batch,
        "default_episodes": 50,
        "default_seed_start": 13_200_000,
        "selection_basis": basis,
        "weight": weight["weight"],
        "weight_sha256": weight["sha256"],
        "dataset": dataset["path"].replace("\\", "/"),
        "dataset_sha256": dataset["sha256"],
    }
    return config


def main():
    CONFIG_DIR.mkdir(parents=True, exist_ok=True)
    for task in CHOICES:
        path = CONFIG_DIR / f"{task}.json"
        path.write_text(json.dumps(build(task), ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        print(f"wrote {path.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
