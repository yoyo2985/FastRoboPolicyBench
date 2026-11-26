"""Pinned author MIP loss/sampler; project normalization and causal interface."""
from collections import deque
import hashlib
from pathlib import Path
import subprocess
import sys

import numpy as np
import torch

MIP_COMMIT = '9f28318b6f913dda9a63aa65cdab2f1bf4c2a0e4'


def sha256(path):
    with Path(path).open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def author_modules(root):
    root = Path(root).resolve()
    revision = subprocess.check_output(
        ['git', '-c', 'safe.directory=*', '-C', str(root), 'rev-parse', 'HEAD'], text=True).strip()
    if revision != MIP_COMMIT:
        raise ValueError(f'Unreviewed MIP revision: {revision}')
    # Verify core worktree files against the locked commit, not just HEAD.
    for relative in ('mip/losses.py', 'mip/samplers.py', 'mip/networks/chiunet.py',
                     'mip/encoders.py', 'mip/flow_map.py', 'mip/network_utils.py'):
        expected = subprocess.check_output(
            ['git', '-c', 'safe.directory=*', '-C', str(root), 'show', f'{MIP_COMMIT}:{relative}'])
        if (root / relative).read_bytes().replace(b'\r\n', b'\n') != expected.replace(b'\r\n', b'\n'):
            raise ValueError(f'Modified author source: {relative}')
    sys.path.insert(0, str(root))
    from mip.config import OptimizationConfig
    from mip.encoders import MLPEncoder
    from mip.flow_map import FlowMap
    from mip.losses import mip_loss
    from mip.networks.chiunet import ChiUNet
    from mip.samplers import mip_sampler
    return OptimizationConfig, MLPEncoder, FlowMap, mip_loss, ChiUNet, mip_sampler


def build(root, device):
    Config, Encoder, Flow, loss, Net, sampler = author_modules(root)
    config = Config(loss_type='mip', loss_scale=.1, lr=1e-4, weight_decay=1e-5,
                    batch_size=64, gradient_steps=3000, t_two_step=.9, grad_clip_norm=10.,
                    use_compile=False, use_cudagraphs=False, sample_mode='zero', device=str(device))
    net = Net(act_dim=2, Ta=16, obs_dim=256, To=2, model_dim=128, emb_dim=256,
              kernel_size=5, dim_mult=[1, 2, 2], cond_predict_scale=True,
              obs_as_global_cond=True)
    encoder = Encoder(obs_dim=20, emb_dim=256, To=2, hidden_dims=[256, 256], dropout=0.)
    return Flow(net).to(device), encoder.to(device), config, loss, sampler


class MIPPolicy:
    """No DP object or teacher is loaded during inference."""
    def __init__(self, flow, encoder, config, sampler, normalizer, device, chunk=8):
        if chunk not in (2, 8):
            raise ValueError('Audited chunks are 2 and 8')
        self.flow, self.encoder = flow.eval(), encoder.eval()
        self.config, self.sampler, self.norm = config, sampler, normalizer
        self.device, self.chunk = torch.device(device), chunk
        self.history = deque(maxlen=2)
        self.flow.net.register_forward_hook(self._count)
        self.reset(1, 42)

    def _count(self, *args):
        self.nfe += 1

    def reset(self, batch_size, seed):
        self.history.clear()
        self.nfe = self.decisions = 0
        self.batch_size = batch_size
        self.last_plan = None

    def observe(self, obs):
        self.history.append(np.asarray(obs, dtype=np.float32).copy())

    @torch.no_grad()
    def predict(self, obs):
        obs = np.asarray(obs, dtype=np.float32)
        if obs.shape != (self.batch_size, 20) or not np.isfinite(obs).all():
            raise ValueError('Expected finite batch of 20D observations')
        if not self.history:
            self.observe(obs)
        # History contains every executed control state, including the latest.
        frames = [self.history[0], self.history[-1]]
        inputs = torch.from_numpy(np.stack(frames, axis=1)).to(self.device)
        inputs = inputs * self.norm['obs.scale'] + self.norm['obs.offset']
        zeros = torch.zeros((self.batch_size, 16, 2), device=self.device)
        before = self.nfe
        normalized = self.sampler(self.config, self.flow, self.encoder, zeros, inputs)
        if self.nfe - before != 2:
            raise RuntimeError('MIP must make exactly two action-network forwards')
        physical = (normalized - self.norm['action.offset']) / self.norm['action.scale']
        if not torch.isfinite(physical).all():
            raise ValueError('Nonfinite MIP plan')
        self.last_plan = physical.detach().cpu().numpy()
        self.decisions += 1
        return self.last_plan[:, 1:1+self.chunk].copy()

    def get_stats(self):
        return dict(model_forward_calls=self.nfe, nfe=self.nfe, predictor_calls=self.decisions,
                    encoder_calls=self.decisions, teacher_calls=0, original_dp_unet_calls=0)


def load_mip(path, upstream, device, chunk=8):
    # Only locally trained, provenance-checked checkpoints are accepted here.
    saved = torch.load(path, map_location='cpu', weights_only=False)
    if saved['manifest']['mip_commit'] != MIP_COMMIT:
        raise ValueError('Checkpoint author commit mismatch')
    flow, encoder, config, _, sampler = build(upstream, device)
    flow.load_state_dict(saved['ema_flow'], strict=True)
    encoder.load_state_dict(saved['ema_encoder'], strict=True)
    norm = {k: v.to(device) for k, v in saved['normalizer'].items()}
    return MIPPolicy(flow, encoder, config, sampler, norm, device, chunk)
