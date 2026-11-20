"""Frozen DP plans with a small observation-conditioned residual action network."""
import torch
from torch import nn


def make_model():
    return nn.Sequential(nn.Linear(117, 256), nn.SiLU(), nn.Linear(256, 256),
                         nn.SiLU(), nn.Linear(256, 2))


def affine_from(policy):
    return {f'{key}_{term}': policy.normalizer.params_dict[key][term].detach().clone()
            for key in ['obs', 'action'] for term in ['scale', 'offset']}


def features(current_obs, anchor_obs, action_plan, observation_plan, ages, affine):
    """All arguments are policy-visible raw observations/predictions, not simulator truth."""
    batch = len(current_obs)
    if isinstance(ages, int):
        ages = torch.full((batch,), ages, dtype=torch.long, device=current_obs.device)
    idx = (ages[:, None] + 1 + torch.arange(8, device=ages.device)[None]).clamp(max=15)
    planned = torch.gather(action_plan, 1, idx[..., None].expand(-1, -1, 2))
    current_prediction = observation_plan[torch.arange(batch, device=ages.device), (ages + 1).clamp(max=15)]
    now = current_obs * affine['obs_scale'] + affine['obs_offset']
    anchor = anchor_obs * affine['obs_scale'] + affine['obs_offset']
    actions = planned * affine['action_scale'] + affine['action_offset']
    mismatch = (current_obs[:, -1] - current_prediction) * affine['obs_scale']
    x = torch.cat([now.flatten(1), anchor.flatten(1), actions.flatten(1),
                   mismatch, ages[:, None].float() / 16.0], dim=1)
    assert x.shape[1] == 117
    return x, planned[:, 0]


class CachedCorrectedPolicy:
    """Correct the next action against the unchanged cached DP plan, not cumulatively."""
    def __init__(self, dp, payload, refresh=16, gain=.5, residual_limit=.2):
        self.dp = dp
        self.model = dp.model
        self.refresh = refresh
        self.gain = gain
        self.residual_limit = residual_limit
        self.corrector = make_model().to(dp.device).eval()
        self.corrector.load_state_dict(payload['state_dict'])
        self.affine = {k: v.to(dp.device) for k, v in payload['affine'].items()}
        self.mean = payload['feature_mean'].to(dp.device)
        self.scale = payload['feature_scale'].to(dp.device)
        self.reset()

    @property
    def device(self): return self.dp.device

    @property
    def dtype(self): return self.dp.dtype

    def reset(self):
        self.dp.reset()
        self.age = self.refresh
        self.action_plan = self.observation_plan = self.anchor_obs = None
        self.refresh_count = self.correction_count = 0

    def predict_action(self, obs_dict):
        if self.age >= self.refresh:
            result = self.dp.predict_action(obs_dict)
            self.action_plan = result['action_pred'].detach()
            self.observation_plan = result['obs_pred'].detach()
            self.anchor_obs = obs_dict['obs'].detach().clone()
            self.age = 0
            self.refresh_count += 1
        action = self.action_plan[:, min(self.age + 1, 15)].clone()
        if self.age > 0 and self.gain != 0:
            x, same_action = features(obs_dict['obs'], self.anchor_obs, self.action_plan,
                                      self.observation_plan, self.age, self.affine)
            delta = self.corrector((x - self.mean) / self.scale)
            delta = delta.clamp(-self.residual_limit, self.residual_limit) * self.gain
            action = action + delta / self.affine['action_scale']
            self.correction_count += 1
        self.age += 1
        return {'action': action[:, None]}
