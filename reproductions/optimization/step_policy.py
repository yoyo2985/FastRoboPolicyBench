"""Minimal official STEP lowdim adaptation with executed-action history.

Uses the archived EMA U-Net and normalizer, official STEP Transformer and
warm-start sampler. This is an explicit history-protocol adaptation, not a
claim that the released combined pipeline matches this protocol.
"""
import importlib.util
import hashlib
from pathlib import Path
import subprocess

import torch
from reproductions.adapters.baselines import load_baseline
from reproductions.adapters.fast_diffusion import configure_ddim
from reproductions.optimization.step_smoke import STEP_COMMIT


def official_symbol(root, relative, name):
    spec = importlib.util.spec_from_file_location('_frpb_step_' + name, root / relative)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return getattr(module, name)


class ExecutedHistoryPolicy:
    def __init__(self, predictor, diffusion, chunk, direct=False):
        self.predictor, self.diffusion, self.chunk = predictor, diffusion, chunk
        self.history = None
        self.direct = direct

    def reset(self):
        self.history = None

    @torch.no_grad()
    def predict_action(self, inputs):
        dp = self.diffusion
        obs = dp.normalizer['obs'].normalize(inputs['obs'])[:, :dp.n_obs_steps]
        if self.history is None:
            self.history = torch.zeros(obs.shape[0], self.predictor.prev_action_horizon,
                                       dp.action_dim, device=obs.device, dtype=obs.dtype)
        initialization = self.predictor(self.history, obs)
        physical = dp.normalizer['action'].unnormalize(initialization)
        if self.direct:
            start = dp.n_obs_steps - int(dp.oa_step_convention)
            result = {'action_pred': physical, 'action': physical[:, start:start+self.chunk]}
        else:
            result = dp.predict_action(inputs, init_action=physical)
        executed = dp.normalizer['action'].normalize(result['action'])
        self.history = torch.cat((self.history, executed), dim=1)[:, -self.predictor.prev_action_horizon:].detach()
        return result


def install_low_noise_schedule(scheduler):
    """Use a 10-step DDIM grid's final 2/4 transitions, with its stride intact."""
    original = scheduler.set_timesteps
    def set_timesteps(calls, *args, **kwargs):
        if calls not in (2,4) or scheduler.config.num_train_timesteps != 100:
            raise ValueError('Audited only for 100-step training and 2/4 calls')
        original(10, *args, **kwargs)
        scheduler.timesteps = scheduler.timesteps[-calls:]
    scheduler.set_timesteps = set_timesteps


def load_step(teacher, student, upstream, device, steps=2, chunk=2, allow_smoke=False, direct=False, low_noise=False):
    root = Path(upstream).resolve()
    revision = subprocess.check_output(['git', '-c', f'safe.directory={root.as_posix()}',
                                       '-C', str(root), 'rev-parse', 'HEAD'], text=True).strip()
    if revision != STEP_COMMIT:
        raise ValueError('Unreviewed STEP source')
    with torch.serialization.safe_globals([torch.torch_version.TorchVersion]):
        trained = torch.load(student, map_location='cpu', weights_only=True)
    with Path(teacher).open('rb') as stream:
        actual_teacher = hashlib.file_digest(stream, 'sha256').hexdigest()
    if actual_teacher != trained['metadata']['teacher_sha256']:
        raise ValueError('Student was trained with a different teacher normalizer')
    if trained['metadata']['scope'] == 'functional_real_data_smoke' and not allow_smoke:
        raise ValueError('Functional smoke checkpoint is not an evaluated trained policy')
    adapter = load_baseline(Path(teacher), torch.device('cpu'), 'pusht', 'dp')
    dp = adapter.dp
    execution = configure_ddim(dp, 'pusht', steps, chunk)
    if low_noise:
        install_low_noise_schedule(dp.noise_scheduler)
        dp.noise_scheduler.set_timesteps(steps)
        execution['nominal_full_range_timesteps'] = execution['timesteps']
        execution['timesteps'] = dp.noise_scheduler.timesteps.tolist()
        execution['noise_ablation'] = dict(grid_steps=10,timesteps=dp.noise_scheduler.timesteps.tolist(),
                                          network_calls=steps, transition_stride=10)
    predictor_class = official_symbol(root, 'diffusion_policy/model/action_predictor/action_predictor_transformer.py',
                                      'ActionPredictorTransformer')
    enhanced_class = official_symbol(root, 'diffusion_policy/policy/enhanced_diffusion_unet_lowdim_policy.py',
                                     'EnhancedDiffusionUnetLowdimPolicy')
    enhanced = enhanced_class(model=dp.model, noise_scheduler=dp.noise_scheduler, horizon=dp.horizon,
                              obs_dim=dp.obs_dim, action_dim=dp.action_dim, n_action_steps=chunk,
                              n_obs_steps=dp.n_obs_steps, num_inference_steps=steps, init_trajectory_steps=steps,
                              obs_as_local_cond=dp.obs_as_local_cond, obs_as_global_cond=dp.obs_as_global_cond,
                              pred_action_steps_only=dp.pred_action_steps_only,
                              oa_step_convention=dp.oa_step_convention, **dp.kwargs)
    enhanced.normalizer.load_state_dict(dp.normalizer.state_dict(), strict=True)
    enhanced.to(device).eval()
    settings = trained['metadata']['arguments']
    predictor = predictor_class(2, 20, dp.horizon, dp.n_obs_steps, settings.get('history', 8),
                                d_model=settings.get('model_width', 256),
                                n_layers=settings.get('blocks', 4)).to(device)
    predictor.load_state_dict(trained['model'], strict=True)
    predictor.eval()
    predictor.register_forward_hook(adapter.count_model)
    adapter.policy = ExecutedHistoryPolicy(predictor, enhanced, chunk, direct)
    adapter.dp, adapter.device, adapter.chunk, adapter.method = enhanced, device, chunk, 'step'
    adapter.execution = dict(execution, step_commit=revision, history_protocol='executed_actions',
                             perturbation=False, smoke_checkpoint=allow_smoke, direct_predictor=direct)
    return adapter
