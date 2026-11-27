"""Repeat the Push-T simulator branch-restoration probe over dev seeds."""
import argparse
import json
from pathlib import Path

from reproductions.acceleration_methods.diagnose_mpc_branches import run


def exact(result):
    return (result["obs_max_abs"] < 1e-6 and result["reward_max_abs"] < 1e-6
            and result["done_equal"] and result["contact_counts_equal"])


def main():
    parser = argparse.ArgumentParser(__doc__)
    parser.add_argument("--seed-start", type=int, default=28112700)
    parser.add_argument("--episodes", type=int, default=10)
    parser.add_argument("--steps", type=int, default=60)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    rows = []
    for seed in range(args.seed_start, args.seed_start + args.episodes):
        row = run(seed, args.steps)
        row["free_snapshot_exact"] = exact(row["branch_state_restore"])
        row["active_contact_fresh_exact"] = exact(row["live_contact_branch"]["fresh_instance_replay"])
        rows.append(row)
        print(json.dumps({"seed": seed, "free_snapshot_exact": row["free_snapshot_exact"],
                          "active_contact_fresh_exact": row["active_contact_fresh_exact"],
                          "contact_seen_in_horizon": row["contact_seen_in_non_contact_branch_horizon"],
                          "active_contact_obs_error": row["live_contact_branch"]["fresh_instance_replay"]["obs_max_abs"]}),
              flush=True)

    result = {
        "status": "VERIFIED" if all(row["free_snapshot_exact"] for row in rows) else "FAILED",
        "scope": "simulator branch replay only; previously observed development seeds; not a policy evaluation",
        "seed_start": args.seed_start,
        "seed_end": args.seed_start + args.episodes - 1,
        "episodes": args.episodes,
        "steps_per_branch": args.steps,
        "free_snapshot_exact_count": sum(row["free_snapshot_exact"] for row in rows),
        "free_snapshot_contact_horizon_count": sum(row["contact_seen_in_non_contact_branch_horizon"] for row in rows),
        "live_contact_fresh_exact_count": sum(row["active_contact_fresh_exact"] for row in rows),
        "max_live_contact_observation_error": max(row["live_contact_branch"]["fresh_instance_replay"]["obs_max_abs"] for row in rows),
        "episodes_detail": rows,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({key: value for key, value in result.items() if key != "episodes_detail"}, indent=2))


if __name__ == "__main__":
    main()
