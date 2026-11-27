"""Replay saved Push-T action traces to check deterministic state reconstruction."""
import argparse
import json
from pathlib import Path

import numpy as np

from reproductions.acceleration_methods.diagnose_mpc_branches import make_env_at


def main():
    parser = argparse.ArgumentParser(__doc__)
    parser.add_argument("--trajectories", type=Path, required=True)
    parser.add_argument("--seed-start", type=int, required=True)
    parser.add_argument("--episodes", type=int, default=10)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    rows = []
    with np.load(args.trajectories, allow_pickle=False) as source:
        for slot in range(args.episodes):
            seed = args.seed_start + slot
            expected_states = source[f"{slot}_states"]
            actions = source[f"{slot}_actions"]
            expected_rewards = source[f"{slot}_rewards"]
            expected_done = source[f"{slot}_terminations"].astype(bool)
            env = make_env_at()
            env.seed(seed)
            states = [np.asarray(env.reset()).copy()]
            rewards, dones, contacts = [], [], []
            for action in actions:
                obs, reward, done, info = env.step(np.asarray(action, dtype=np.float32))
                states.append(np.asarray(obs).copy())
                rewards.append(float(reward))
                dones.append(bool(done))
                contacts.append(int(info.get("n_contacts", 0)))
                if done:
                    break
            env.close()
            states = np.asarray(states)
            rewards = np.asarray(rewards)
            dones = np.asarray(dones)
            expected_states = expected_states[:len(states)]
            expected_rewards = expected_rewards[:len(rewards)]
            expected_done = expected_done[:len(dones)]
            row = {
                "seed": seed,
                "steps": len(actions),
                "state_max_abs": float(np.max(np.abs(states - expected_states))),
                "state_bytewise_equal": bool(np.array_equal(states, expected_states)),
                "reward_max_abs": float(np.max(np.abs(rewards - expected_rewards))) if len(rewards) else 0.0,
                "done_equal": bool(np.array_equal(dones, expected_done)),
                "contact_count": int(sum(contacts)),
            }
            row["verified"] = row["state_max_abs"] <= 1e-9 and row["reward_max_abs"] <= 1e-12 and row["done_equal"]
            rows.append(row)
            print(json.dumps(row), flush=True)

    result = {
        "status": "VERIFIED" if all(row["verified"] for row in rows) else "FAILED",
        "scope": "deterministic replay of recorded New12 development actions; no policy calls or independent test",
        "source_trajectory_sha256": __import__("hashlib").sha256(args.trajectories.read_bytes()).hexdigest(),
        "seed_start": args.seed_start,
        "seed_end": args.seed_start + args.episodes - 1,
        "episodes": args.episodes,
        "state_tolerance": 1e-9,
        "reward_tolerance": 1e-12,
        "numerically_matched_replay_count": sum(row["verified"] for row in rows),
        "rows": rows,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({key: value for key, value in result.items() if key != "rows"}, indent=2))


if __name__ == "__main__":
    main()
