"""Causal STEP windows using executed actions, never a future demonstration prefix.

At control time t, obs ends at t, history ends at t-1, and the full DP
trajectory starts at t-(n_obs_steps-1). Padded targets carry an explicit mask.
Inputs are physical units; the training entry must use the teacher normalizer.
"""
import numpy as np


class StepWindows:
    def __init__(self, episodes, horizon=16, n_obs_steps=2, history=8):
        if min(horizon, n_obs_steps, history) < 1 or horizon < n_obs_steps:
            raise ValueError('Invalid STEP horizons')
        self.episodes = list(episodes)
        self.horizon, self.n_obs_steps, self.history = horizon, n_obs_steps, history
        self.index = []
        for i, episode in enumerate(self.episodes):
            if len(episode.obs) != len(episode.action) or not len(episode.obs):
                raise ValueError('Episodes must be nonempty and aligned')
            self.index.extend((i, t) for t in range(len(episode.obs)))

    def __len__(self):
        return len(self.index)

    def __getitem__(self, index):
        i, t = self.index[index]
        episode = self.episodes[i]
        observation_index = np.arange(t - self.n_obs_steps + 1, t + 1)
        history_index = np.arange(t - self.history, t)
        target_index = np.arange(t - self.n_obs_steps + 1,
                                 t - self.n_obs_steps + 1 + self.horizon)
        last = len(episode.action) - 1
        previous = episode.action[np.clip(history_index, 0, last)].copy()
        previous[history_index < 0] = 0
        return dict(obs=episode.obs[np.clip(observation_index, 0, last)].copy(),
                    prev_action=previous, history_valid=history_index >= 0,
                    action=episode.action[np.clip(target_index, 0, last)].copy(),
                    target_valid=(target_index >= 0) & (target_index <= last),
                    episode_id=episode.episode_id, control_time=t)
