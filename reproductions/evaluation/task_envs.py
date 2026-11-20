"""Expose the historical state and absolute-action interfaces on Windows."""
import os
from pathlib import Path

import numpy as np

from reproductions.datasets.cps_tasks import TASKS, robo_metadata


class RoboSuiteStateEnv:
    """Use native MuJoCo when the historical mujoco_py binding is unavailable."""

    def __init__(self, task, dataset):
        if os.name == "nt" and os.environ.get("MUJOCO_GL", "egl").lower() in {"egl", "osmesa", "glx"}:
            os.environ["MUJOCO_GL"] = "glfw"
        import robosuite

        metadata = robo_metadata(dataset)
        options = metadata["env_kwargs"]
        options["controller_configs"]["control_delta"] = False
        options.update(has_renderer=False, has_offscreen_renderer=False, ignore_done=True,
                       use_object_obs=True, use_camera_obs=False, camera_depths=False)
        self.env = robosuite.make(metadata["env_name"], **options)
        self.keys = ["object-state", *TASKS[task].observation_keys[1:]]

    def seed(self, seed):
        np.random.seed(seed)

    def flatten(self, observation):
        return np.concatenate([observation[key] for key in self.keys]).astype(np.float32)

    def reset(self):
        self.env.reset()
        return self.flatten(self.env._get_observations(force_update=True))

    def step(self, action):
        obs, reward, done, info = self.env.step(action)
        return self.flatten(obs), reward, done, info

    def close(self):
        self.env.close()


class BlockPushStateEnv:
    def __init__(self):
        project_dlls = Path("local/cps_repro/pybullet/Library/bin")
        self.dlls = os.add_dll_directory(str(project_dlls.resolve())) if os.name == "nt" and project_dlls.is_dir() else None
        from gym.envs import registration
        from gym.spaces import flatten

        # Only the module's legacy registration side effect needs the old
        # registry API. Construct the actual upstream environment directly.
        class LegacyRegistry(dict):
            @property
            def env_specs(self):
                return self

        registry = registration.registry
        if not hasattr(registry, "env_specs"):
            registration.registry = LegacyRegistry(registry)
        try:
            from diffusion_policy.env.block_pushing.block_pushing_multimodal import BlockPushMultimodal
        finally:
            registration.registry = registry
        self.env = BlockPushMultimodal(control_frequency=10, shared_memory=False, seed=0, abs_action=True)
        self.flatten = flatten

    def seed(self, seed):
        self.env.seed(seed)

    def flat(self, obs):
        return self.flatten(self.env.observation_space, obs).astype(np.float32)

    def reset(self):
        return self.flat(self.env.reset())

    def step(self, action):
        obs, reward, done, info = self.env.step(action)
        return self.flat(obs), reward, done, info

    def close(self):
        self.env.close()
        if self.dlls is not None:
            self.dlls.close()
