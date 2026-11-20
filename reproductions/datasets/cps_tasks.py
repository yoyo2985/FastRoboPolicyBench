"""Frozen CPS task interfaces and official state demonstration readers."""
from dataclasses import dataclass
import json

import numpy as np
from scipy.spatial.transform import Rotation
import zarr

from reproductions.datasets.episodes import Episode, PUSHT_ACTION_BOUNDS, load_pusht


@dataclass(frozen=True)
class Task:
    obs_dim: int
    action_dim: int
    max_steps: int
    future: int
    arms: int = 0
    bounds: tuple | None = None

    @property
    def observation_keys(self):
        return ["object"] + [f"robot{i}_{key}" for i in range(self.arms)
                             for key in ("eef_pos", "eef_quat", "gripper_qpos")]


TASKS = {
    "pusht": Task(20, 2, 300, 15, bounds=PUSHT_ACTION_BOUNDS),
    "blockpush": Task(16, 2, 350, 11),
    "lift": Task(19, 10, 400, 15, 1),
    "can": Task(23, 10, 400, 15, 1),
    "square": Task(23, 10, 400, 15, 1),
    "tool_hang": Task(53, 10, 700, 15, 1),
    "transport": Task(59, 20, 700, 15, 2),
}
ROBO_SOURCE = "https://diffusion-policy.cs.columbia.edu/data/training/robomimic_lowdim.zip"
BLOCK_SOURCE = "https://diffusion-policy.cs.columbia.edu/data/training/block_pushing.zip"


def encode_absolute_action(raw, arms):
    joints = np.asarray(raw).reshape(-1, arms, 7)
    matrix = Rotation.from_rotvec(joints[..., 3:6].reshape(-1, 3)).as_matrix()
    # PyTorch3D's rotation_6d uses the first two rows (not columns).
    rotation = matrix[:, :2, :].reshape(-1, arms, 6)
    return np.concatenate((joints[..., :3], rotation, joints[..., 6:7]), axis=-1).reshape(-1, arms * 10)


def decode_absolute_action(action, arms):
    pose = np.asarray(action).reshape(-1, arms, 10)
    x = pose[..., 3:6]
    y = pose[..., 6:9]
    x = x / np.maximum(np.linalg.norm(x, axis=-1, keepdims=True), 1e-12)
    y = y - (x * y).sum(axis=-1, keepdims=True) * x
    y = y / np.maximum(np.linalg.norm(y, axis=-1, keepdims=True), 1e-12)
    z = np.cross(x, y)
    mat = np.stack([x, y, z], axis=-2).reshape(-1, 3, 3)
    rotvec = Rotation.from_matrix(mat).as_rotvec().reshape(-1, arms, 3)
    decoded = np.concatenate((pose[..., :3], rotvec, pose[..., 9:10]), axis=-1)
    return decoded.reshape(*action.shape[:-1], arms * 7).astype(np.float32)


def load_blockpush(path):
    with zarr.ZipStore(str(path), mode="r") as store:
        root = zarr.open_group(store, mode="r", path="block_pushing/multimodal_push_seed_abs.zarr")
        obs, action, ends = (root[k][:] for k in ("data/obs", "data/action", "meta/episode_ends"))
    ticks = np.r_[0, ends]
    if ticks[-1] != len(obs) or np.any(np.diff(ticks) <= 0) or len(obs) != len(action):
        raise ValueError("Invalid BlockPush episode boundaries")
    return [Episode(i, "blockpush", obs[a:b].astype(np.float32), action[a:b].astype(np.float32), BLOCK_SOURCE)
            for i, (a, b) in enumerate(zip(ticks[:-1], ticks[1:]))]


def robo_metadata(path):
    import h5py

    with h5py.File(path, "r") as file:
        return json.loads(file["data"].attrs["env_args"])


def load_robomimic(path, task):
    import h5py

    config = TASKS[task]
    episodes = []
    if not path.name.endswith("_ph_low_dim_abs.hdf5"):
        raise ValueError("Expected Diffusion Policy's verified low_dim_abs.hdf5 asset")
    with h5py.File(path, "r") as file:
        demos = file["data"]
        for i in range(len(demos)):
            demo = demos[f"demo_{i}"]
            obs = np.concatenate([demo["obs"][k][:] for k in config.observation_keys], axis=-1)
            action = encode_absolute_action(demo["actions"][:], config.arms)
            episodes.append(Episode(i, task, obs.astype(np.float32), action.astype(np.float32), ROBO_SOURCE,
                                    demo["rewards"][:], demo["dones"][:]))
    return episodes


def load_task(path, task):
    if task == "pusht":
        return load_pusht(path)
    episodes = load_blockpush(path) if task == "blockpush" else load_robomimic(path, task)
    config = TASKS[task]
    for episode in episodes:
        if (episode.obs.shape != (len(episode.action), config.obs_dim)
                or episode.action.shape[1:] != (config.action_dim,) or not len(episode.obs)
                or not np.isfinite(episode.obs).all() or not np.isfinite(episode.action).all()):
            raise ValueError(f"Invalid {task} demonstration {episode.episode_id}")
    return episodes
