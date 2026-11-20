"""CPS state tensors to native ACT inputs and chunks."""
from importlib import metadata, util
from importlib.machinery import ModuleSpec
from pathlib import Path
import sys
from types import ModuleType

import numpy as np
import torch

from lerobot.configs.types import FeatureType, PolicyFeature
from lerobot.utils.constants import ACTION, OBS_ENV_STATE, OBS_STATE

from reproductions.datasets.cps_tasks import TASKS


def create_act(settings, device):
    # LeRobot 0.4.3 eagerly imports unrelated policies in this package's
    # initializer. Load ACT and its actual submodules without that registry.
    if metadata.version("lerobot") != "0.4.3":
        raise RuntimeError("This adapter requires the LeRobot 0.4.3 release")
    if "lerobot.policies" not in sys.modules:
        spec = util.find_spec("lerobot")
        package = ModuleType("lerobot.policies")
        package.__path__ = [str(Path(next(iter(spec.submodule_search_locations))) / "policies")]
        package.__package__ = "lerobot.policies"
        package.__spec__ = ModuleSpec(package.__name__, loader=None, is_package=True)
        package.__spec__.submodule_search_locations = package.__path__
        sys.modules[package.__name__] = package

    from lerobot.policies.act.configuration_act import ACTConfig
    from lerobot.policies.act.modeling_act import ACTPolicy

    task_name = settings.get("task", "pusht")
    task = TASKS[task_name]
    robot_dim = {"pusht": 2, "blockpush": 4}.get(task_name, 9 * task.arms)
    features = {OBS_ENV_STATE: PolicyFeature(FeatureType.ENV, (task.obs_dim - robot_dim,))}
    if robot_dim:
        features[OBS_STATE] = PolicyFeature(FeatureType.STATE, (robot_dim,))
    config = ACTConfig(
        input_features=features,
        output_features={ACTION: PolicyFeature(FeatureType.ACTION, (task.action_dim,))},
        n_obs_steps=1, n_action_steps=settings["n_action_steps"], chunk_size=settings["chunk_size"],
        temporal_ensemble_coeff=None, use_vae=True,
        dim_model=settings["dim_model"], dim_feedforward=settings["dim_feedforward"],
        optimizer_lr=settings["learning_rate"], device=str(device),
    )
    policy = ACTPolicy(config).to(device)
    policy.cps_task_name = task_name
    return policy


def act_inputs(observation, policy):
    if policy.cps_task_name == "blockpush":
        # Six block entries, four end-effector position/goal entries, six target entries.
        return {OBS_ENV_STATE: torch.cat([observation[..., :6], observation[..., 10:]], dim=-1),
                OBS_STATE: observation[..., 6:10]}
    env_dim = policy.config.env_state_feature.shape[0]
    result = {OBS_ENV_STATE: observation[..., :env_dim]}
    if policy.config.robot_state_feature is not None:
        result[OBS_STATE] = observation[..., env_dim:]
    return result


class PushTACTPolicy:
    def __init__(self, policy, norm, device, task="pusht"):
        self.policy = policy
        self.norm = norm
        self.device = device
        self.task = TASKS[task]

    def reset(self, batch_size, seed):
        self.batch_size = batch_size
        self.policy.reset()
        self.forward_calls = 0

    @torch.no_grad()
    def predict(self, obs):
        single = obs.ndim == 1
        states = np.atleast_2d(obs)
        if states.shape != (self.batch_size, self.task.obs_dim):
            raise ValueError("Unexpected ACT input shape")
        encoded = torch.from_numpy(self.norm.encode_obs(states)).to(self.device)
        chunk = self.policy.predict_action_chunk(act_inputs(encoded, self.policy))
        if chunk.shape != (self.batch_size, self.policy.config.chunk_size, self.task.action_dim):
            raise ValueError("Unexpected ACT output shape")
        self.forward_calls += 1
        decoded = self.norm.decode_action(chunk[:, :self.policy.config.n_action_steps].cpu().numpy())
        if self.task.bounds is not None:
            decoded = decoded.clip(*self.task.bounds)
        return decoded[0] if single else decoded

    def get_stats(self):
        return {"model_forward_calls": self.forward_calls, "nfe": 0,
                "action_chunk": self.policy.config.n_action_steps}
