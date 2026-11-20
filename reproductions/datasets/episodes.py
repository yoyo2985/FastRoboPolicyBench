"""Episode-aligned demonstrations for state policies."""

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import zarr


PUSHT_SOURCE = "https://diffusion-policy.cs.columbia.edu/data/training/pusht.zip"
PUSHT_ZARR = "pusht/pusht_cchi_v7_replay.zarr"
PUSHT_ACTION_BOUNDS = (0.0, 512.0)


@dataclass(frozen=True)
class Episode:
    episode_id: int
    task: str
    obs: np.ndarray
    action: np.ndarray
    source: str
    reward: np.ndarray | None = None
    done: np.ndarray | None = None


def load_pusht(archive: Path) -> list[Episode]:
    with zarr.ZipStore(str(archive), mode="r") as store:
        replay = zarr.open_group(store, mode="r", path=PUSHT_ZARR)
        keypoints = replay["data/keypoint"][:]
        state = replay["data/state"][:]
        action = replay["data/action"][:]
        ends = replay["meta/episode_ends"][:]
    n = len(action)
    if (keypoints.shape, state.shape, action.shape) != ((n, 9, 2), (n, 5), (n, 2)):
        raise ValueError("Unexpected Push-T replay array shapes")
    boundaries = np.r_[0, ends]
    if ends.ndim != 1 or n == 0 or boundaries[-1] != n or np.any(np.diff(boundaries) <= 0):
        raise ValueError("Invalid Push-T episode boundaries")
    obs = np.concatenate((keypoints.reshape(n, 18), state[:, :2]), axis=1)
    low, high = PUSHT_ACTION_BOUNDS
    if not np.isfinite(obs).all() or not np.isfinite(action).all():
        raise ValueError("Demonstrations contain non-finite values")
    if np.any((action < low) | (action > high)):
        raise ValueError("Push-T demonstration exceeds environment bounds")
    return [
        Episode(i, "pusht", obs[start:end], action[start:end], PUSHT_SOURCE)
        for i, (start, end) in enumerate(zip(boundaries[:-1], boundaries[1:]))
    ]


def episode_split(episodes: list[Episode], seed: int, val_ratio: float):
    if len(episodes) < 2 or not 0 < val_ratio < 1:
        raise ValueError("A train/validation split needs at least two episodes and 0 < val_ratio < 1")
    count = min(len(episodes) - 1, max(1, round(len(episodes) * val_ratio)))
    valid = set(np.random.default_rng(seed).choice(len(episodes), count, replace=False))
    return (
        [episode for i, episode in enumerate(episodes) if i not in valid],
        [episode for i, episode in enumerate(episodes) if i in valid],
    )


@dataclass(frozen=True)
class Normalization:
    obs_mean: np.ndarray
    obs_scale: np.ndarray
    action_center: np.ndarray
    action_scale: np.ndarray

    @classmethod
    def fit(cls, episodes: list[Episode]):
        obs = np.concatenate([episode.obs for episode in episodes])
        action = np.concatenate([episode.action for episode in episodes])
        low, high = action.min(axis=0), action.max(axis=0)
        return cls(obs.mean(axis=0), np.maximum(obs.std(axis=0), 1e-6),
                   (low + high) / 2, np.where(high > low, (high - low) / 2, 1))

    def encode_obs(self, obs):
        return (obs - self.obs_mean) / self.obs_scale

    def encode_action(self, action):
        return (action - self.action_center) / self.action_scale

    def decode_action(self, action):
        return action * self.action_scale + self.action_center

    def as_dict(self):
        return {key: value.tolist() for key, value in vars(self).items()}


class SequenceWindows:
    def __init__(self, episodes: list[Episode], length: int, normalization: Normalization):
        if length < 1:
            raise ValueError("Window length must be positive")
        self.episodes = {episode.episode_id: episode for episode in episodes}
        self.length = length
        self.norm = normalization
        self.windows = [
            (episode.episode_id, start)
            for episode in episodes
            for start in range(len(episode.obs) - length + 1)
        ]

    def __len__(self):
        return len(self.windows)

    def __getitem__(self, index):
        episode_id, start = self.windows[index]
        episode = self.episodes[episode_id]
        span = slice(start, start + self.length)
        return {
            "obs": {"state": self.norm.encode_obs(episode.obs[span])},
            "actions": self.norm.encode_action(episode.action[span]),
        }
