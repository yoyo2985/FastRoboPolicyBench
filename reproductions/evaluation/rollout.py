"""Single-environment interface for CPS state rollouts."""
from typing import Protocol

import numpy as np


class StatePolicy(Protocol):
    def reset(self, batch_size: int, seed: int): ...

    def predict(self, obs: np.ndarray) -> np.ndarray: ...

    def get_stats(self) -> dict: ...


def episode_score(task, rewards):
    if len(rewards) == 0:
        raise ValueError("An episode must contain rewards")
    if task == "blockpush":
        score = float(np.unique(rewards).sum())
        return score, score > 0.9
    if task in {"pusht", "lift", "can", "square", "tool_hang", "transport"}:
        score = float(max(rewards))
        return score, score >= 1.0
    raise ValueError(f"Unknown CPS task: {task}")


def rollout_episode(task, env, policy: StatePolicy, *, max_steps, scene_seed, inference_seed,
                    observation=lambda x: x, action=lambda x: x, after_step=None):
    """Use the original CPS Gym-style four-value step API."""
    if max_steps < 1:
        raise ValueError("Episode limit must be positive")
    env.seed(scene_seed)
    obs = env.reset()
    policy.reset(batch_size=1, seed=inference_seed)
    observe = getattr(policy, "observe", None)
    rewards = []
    first_success_step = None
    done = False
    while len(rewards) < max_steps and not done:
        plan = np.asarray(policy.predict(observation(obs)))
        if plan.ndim != 2 or not len(plan) or not np.isfinite(plan).all():
            raise ValueError("Policy must return a non-empty finite (steps, action_dim) array")
        for item in plan[:max_steps - len(rewards)]:
            obs, reward, done, _ = env.step(action(item))
            rewards.append(float(reward))
            if observe is not None:
                observe(observation(obs))
            if first_success_step is None and episode_score(task, rewards)[1]:
                first_success_step = len(rewards)
            if after_step is not None:
                after_step()
            if done:
                break
    score, success = episode_score(task, rewards)
    return {
        "seed": scene_seed, "success": success, "score": score, "steps": len(rewards),
        "first_success_step": first_success_step, "rewards": rewards, "policy": policy.get_stats(),
    }
