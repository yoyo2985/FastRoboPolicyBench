"""Evaluate one frozen paper-matrix cell without task-specific tuning.

The pinned reproduce-branch policy is used with a documented state gripper
factor correction. Infrastructure fixes and the correction are recorded.
No training-set episodes or videos are made.
"""
import argparse
import contextlib
from datetime import datetime, timezone
import gc
import hashlib
import io
import json
import os
from pathlib import Path
import random
import sys
import time
from paper_alignment_protocol import requires_gripper_correction, correction_record

os.environ.setdefault('WANDB_MODE', 'offline')
os.environ.setdefault('MUJOCO_GL', 'osmesa')
os.environ.setdefault('MUJOCO_PY_FORCE_CPU', '1')
os.environ.setdefault('OMP_NUM_THREADS', '2')
os.environ.setdefault('LP_NUM_THREADS', '2')
ROOT = Path(__file__).resolve().parents[1]
OFFICIAL = ROOT / 'third_party/rti-dp-paper'

def fix_execution_errors():
    changes = []
    # `type` is a local str in this upstream constructor. Fix only the print.
    path = OFFICIAL / 'diffusion_policy/policy/diffusion_unet_hybrid_image_policy.py'
    data = path.read_text()
    before = 'print("noise scheduler type: ", type(noise_scheduler))'
    after = 'print("noise scheduler type: ", noise_scheduler.__class__.__name__)'
    if before in data: path.write_text(data.replace(before, after))
    changes.append({'file': str(path.relative_to(OFFICIAL)), 'before': before, 'after': after})
    # Upstream prints train metrics even when only test scenes are requested.
    for name in ['robomimic_lowdim_runner', 'robomimic_image_runner',
                 'pusht_keypoints_runner', 'pusht_image_runner']:
        path = OFFICIAL / f'diffusion_policy/env_runner/{name}.py'
        data = path.read_text()
        for key in ['train/mean_score', 'train/mean_max_score']:
            before = "{log_data['" + key + "']:.5f}"
            after = "{log_data.get('" + key + "', float('nan')):.5f}"
            if before in data: data = data.replace(before, after)
        # The lowdim runner prints mean_max_score although it only emits mean_score.
        if name == 'robomimic_lowdim_runner':
            data = data.replace("log_data['test/mean_max_score']", "log_data['test/mean_score']")
        path.write_text(data)
        changes.append({'file': str(path.relative_to(OFFICIAL)), 'change': 'Repair final logging of absent train metrics only; reward computation and all episode aggregation unchanged.'})
    return changes

class MeasuredPolicy:
    def __init__(self, policy, rti, remove_dp_profiler=False, execution_record=None,
                 cuda_graph_record=None):
        self.policy, self.rti = policy, rti
        self.calls, self.first_obs = [], None
        self.initial = True
        self.remove_dp_profiler = remove_dp_profiler
        self.execution_record = execution_record
        self.cuda_graph_record = cuda_graph_record
    @property
    def device(self): return self.policy.device
    @property
    def dtype(self): return self.policy.dtype
    def reset(self):
        self.policy.reset()
        if self.rti:
            self.policy.initial_guess = True
            self.policy.guess = None
        self.initial = True
    def predict_action(self, obs):
        import torch
        if self.remove_dp_profiler:
            from dp_rollout_execution import verify_and_remove_profiler
            proof = verify_and_remove_profiler(self.policy, obs)
            self.execution_record.write_text(json.dumps(proof, indent=2))
            self.remove_dp_profiler = False
        if self.cuda_graph_record is not None:
            from cuda_graph_execution import verify_and_install_graph
            proof = verify_and_install_graph(self.policy, obs, self.rti)
            self.cuda_graph_record.write_text(json.dumps(proof, indent=2))
            self.cuda_graph_record = None
        if self.first_obs is None: self.first_obs = {k: v[:1].clone() for k, v in obs.items()}
        nfe = [0]
        hook = self.policy.model.register_forward_hook(lambda *args: nfe.__setitem__(0, nfe[0] + 1))
        torch.cuda.synchronize()
        start = time.perf_counter()
        result = self.policy.predict_action(obs)
        torch.cuda.synchronize()
        elapsed = (time.perf_counter() - start) * 1000
        hook.remove()
        self.calls.append({'ms': elapsed, 'nfe': nfe[0], 'batch': len(next(iter(obs.values()))),
                           'action_steps': result['action'].shape[1], 'initial': self.initial})
        self.initial = False
        return result

def build_policy(job, source):
    import dill
    import hydra
    from omegaconf import OmegaConf
    import torch
    payload = torch.load(source['checkpoint_target'], map_location='cpu', pickle_module=dill, mmap=True)
    cfg = payload['cfg']
    OmegaConf.set_struct(cfg, False)
    original = OmegaConf.to_container(cfg, resolve=True)
    official_yaml = None
    if job['method'].startswith('rti'):
        short = 'th' if job['task'] == 'tool_hang' else job['task']
        branch = 'scale' if job['method'] == 'rti_scale' else 'clip'
        if job['observation'] == 'image':
            name = f'eval_diffusion_rti_hybrid_{short}' + ('' if short == 'pusht' else '_image_' + branch) + '.yaml'
        else:
            name = f'eval_diffusion_rti_lowdim_{short}' + ('' if short in ['pusht', 'blockpush'] else '_' + branch) + '.yaml'
        official_yaml = OFFICIAL / 'diffusion_policy/config/rti' / name
        target = OmegaConf.load(official_yaml)
        cfg.n_action_steps = target.n_action_steps
        cfg.policy.n_action_steps = target.n_action_steps + cfg.get('n_latency_steps', 0)
        cfg.task.env_runner.n_action_steps = target.n_action_steps
        cfg.policy._target_ = target.policy._target_
        cfg.policy.noise_scheduler = target.policy.noise_scheduler
        cfg.policy.steps = target.policy.steps
        cfg.policy.has_discrete_action = target.policy.discrete_action.has_discrete_action
        if cfg.policy.has_discrete_action:
            cfg.policy.scale = target.policy.discrete_action.scale
            cfg.policy.factor = target.policy.discrete_action.factor
            if requires_gripper_correction(job):
                assert float(cfg.policy.factor) == 1.0, 'Re-audit if the pinned upstream configuration changes'
                cfg.policy.factor = 10.0
        if 'variance_type' in cfg.policy: del cfg.policy['variance_type']
    pcfg = OmegaConf.create(OmegaConf.to_container(cfg.policy, resolve=True))
    policy = hydra.utils.instantiate(pcfg)
    assert cfg.training.use_ema, 'Export must match the upstream workspace EMA selection'
    policy.load_state_dict(payload['state_dicts']['ema_model'], strict=True)
    del payload
    gc.collect()
    return policy, cfg, original, official_yaml

def main():
    p = argparse.ArgumentParser()
    p.add_argument('--job', required=True)
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--batch-size', type=int)
    p.add_argument('--smoke', action='store_true', help='Two scenes only; never counted as complete matrix evidence.')
    a = p.parse_args()
    manifest_path = ROOT / 'records/paper_alignment/manifest.json'
    manifest = json.loads(manifest_path.read_text())
    job = next(x for x in manifest['jobs'] if x['id'] == a.job)
    source = next(x for x in manifest['sources'] if x['id'] == job['source_id'])
    assert job['method'] in ['dp', 'rti_clip', 'rti_scale', 'sdp']
    fixes = fix_execution_errors()
    sys.path.insert(0, str(OFFICIAL))
    if job['method'] == 'sdp':
        sys.path.insert(0, str(ROOT / 'third_party/streaming-diffusion-policy'))
    import dill
    import hydra
    import numpy as np
    from omegaconf import OmegaConf
    import torch
    OmegaConf.register_new_resolver('eval', eval, replace=True)
    torch.set_num_threads(4)
    a.output.mkdir(parents=True, exist_ok=False)
    (a.output / 'evaluator_source.py').write_bytes(Path(__file__).read_bytes())
    (a.output / 'protocol_source.py').write_bytes((ROOT / 'scripts/paper_alignment_protocol.py').read_bytes())
    (a.output / 'execution_optimization_source.py').write_bytes((ROOT / 'scripts/dp_rollout_execution.py').read_bytes())
    (a.output / 'cuda_graph_source.py').write_bytes((ROOT / 'scripts/cuda_graph_execution.py').read_bytes())
    os.chdir(a.output)
    policy, cfg, original, reference = build_policy(job, source)
    corrections = [correction_record()] if requires_gripper_correction(job) else []
    track = 'paper_reproduction_corrected_gripper' if corrections else 'official_yaml'
    rcfg = OmegaConf.create(OmegaConf.to_container(cfg.task.env_runner, resolve=True))
    original_runner = OmegaConf.to_container(rcfg, resolve=True)
    # Fifty is the frozen paper evaluation size even if a released checkpoint
    # stores a smaller online-training monitor count. Record both explicitly.
    episodes = 2 if a.smoke else 50
    rcfg.n_test = episodes
    rcfg.n_train = 0
    rcfg.n_train_vis = 0
    rcfg.n_test_vis = 0
    settings_path = ROOT / 'records/paper_alignment/execution_settings.json'
    settings = json.loads(settings_path.read_text()) if settings_path.exists() else {}
    default_batch = settings.get('task_batches', {}).get(job['task'], {}).get(
        job['observation'], settings.get('default_batches', {}).get(job['observation'],
                                                                   5 if job['observation'] == 'image' else 10))
    batch_memory_guard = None
    if job['observation'] == 'image' and job['task'] in ['lift', 'can', 'square', 'tool_hang', 'transport'] and default_batch > 5:
        import psutil
        available_gb = psutil.virtual_memory().available / 1024**3
        threshold = settings.get('large_robomimic_batch_min_available_gb', 11)
        batch_memory_guard = {'available_gb': available_gb, 'minimum_for_large_batch_gb': threshold,
                              'requested_default_batch': default_batch, 'fallback_batch': 5}
        if available_gb < threshold: default_batch = 5
    rcfg.n_envs = min(a.batch_size or default_batch, episodes)
    enable_graph = settings.get('cuda_graph', False)
    rcfg.tqdm_interval_sec = 15
    if job['task'] in ['lift', 'can', 'square', 'tool_hang', 'transport']:
        suffix = 'image_env' if job['observation'] == 'image' else 'low_dim_abs'
        rcfg.dataset_path = f'/mnt/d/CPS-runtime/datasets/multibench/{job["task"]}_ph_{suffix}.hdf5'
        assert Path(rcfg.dataset_path).exists(), rcfg.dataset_path
    seed = int(cfg.training.seed)
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    receipt = json.loads(Path(source['checkpoint_target']).with_suffix('.download.json').read_text())
    metadata = {'job': job, 'source': source, 'started_utc': datetime.now(timezone.utc).isoformat(),
                'checkpoint_sha256': receipt['sha256'], 'official_config_file': str(reference) if reference else None,
                'official_config_sha256': hashlib.sha256(reference.read_bytes()).hexdigest() if reference else None,
                'policy': OmegaConf.to_container(cfg.policy, resolve=True), 'original_runner': original_runner,
                'runner': OmegaConf.to_container(rcfg, resolve=True), 'inference_rng_seed': seed,
                'original_training_seed': cfg.training.seed, 'episodes': episodes, 'smoke_only': a.smoke,
                'infrastructure_fixes': fixes + [{'change': 'Reset RTI initial_guess and guess between independent rollout batches, to prevent cross-episode state leakage.'}],
                'torch': torch.__version__, 'gpu': torch.cuda.get_device_name(),
                'manifest_sha256': hashlib.sha256(manifest_path.read_bytes()).hexdigest(),
                'script_sha256': hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                'execution_settings': settings,
                'batch_memory_guard': batch_memory_guard,
                'cuda_graph_requested': enable_graph,
                'no_policy_parameter_overrides': not corrections, 'no_episode_horizon_override': True,
                'configuration_corrections': corrections,
                'track': track,
                'videos_enabled': False, 'observation_renderer': 'Original resolution and camera settings; no visual-mesh or resolution patch.',
                'execution_optimization': 'State DP debug profiling removed only after exact output and RNG-consumption parity on the actual first observation; denoising code unchanged.' if job['method'] == 'dp' and job['observation'] == 'state' else None,
                'timing_note': 'Synchronized CUDA prediction; rollout batching differs from A100. Separate controlled batch-one latency comparison still required.'}
    if job['task'] in ['lift', 'can', 'square', 'tool_hang', 'transport']:
        provenance = Path(rcfg.dataset_path).with_suffix('.source.json')
        if provenance.exists(): metadata['environment_metadata_source'] = json.loads(provenance.read_text())
    (a.output / 'metadata.json').write_text(json.dumps(metadata, indent=2))
    (a.output / 'checkpoint_config.json').write_text(json.dumps(original, indent=2))
    measured = MeasuredPolicy(policy.cuda().eval(), job['method'].startswith('rti'),
                              remove_dp_profiler=job['method'] == 'dp' and job['observation'] == 'state',
                              execution_record=a.output / 'dp_execution_parity.json',
                              cuda_graph_record=a.output / 'cuda_graph_parity.json' if enable_graph else None)
    runner = hydra.utils.instantiate(rcfg, output_dir=str(a.output))
    started = time.perf_counter()
    try:
        with (a.output / 'upstream_stdout.log').open('w') as log, contextlib.redirect_stdout(log), torch.no_grad():
            logs = runner.run(measured)
    finally:
        runner.env.close()
    wall = time.perf_counter() - started
    logs = {k: float(v) if isinstance(v, np.generic) else v for k, v in logs.items()}
    scene_values = {k: float(v) for k, v in logs.items() if k.startswith('test/sim_max_reward_')}
    assert len(scene_values) == episodes, (len(scene_values), episodes)
    actual_seeds = sorted(int(k.rsplit('_', 1)[1]) for k in scene_values)
    assert actual_seeds == list(range(rcfg.test_start_seed, rcfg.test_start_seed + episodes))
    assert np.isclose(np.mean(list(scene_values.values())), logs['test/mean_score'])
    summary = {'job_id': job['id'], 'task': job['task'], 'observation': job['observation'],
               'method': job['method'], 'train_seed_index': job['train_seed_index'],
               'n': episodes, 'mean_score': float(logs['test/mean_score']),
               'p1': logs.get('test/p1'), 'p2': logs.get('test/p2'),
               'success_rate': None if job['task'] == 'pusht' else logs.get('test/p2', logs['test/mean_score']),
               'wall_seconds': wall, 'seed_start': rcfg.test_start_seed, 'max_steps': rcfg.max_steps,
               'gripper_factor': cfg.policy.get('factor'), 'official_runner_time_seconds': logs.get('inference_time'),
               'complete_paper_cell_checkpoint': not a.smoke and episodes == 50,
               'completed_utc': datetime.now(timezone.utc).isoformat()}
    (a.output / 'eval_log.json').write_text(json.dumps(logs, indent=2))
    (a.output / 'calls.json').write_text(json.dumps(measured.calls, indent=2))
    np.savez_compressed(a.output / 'first_observation.npz', **{k: v.detach().cpu().numpy() for k, v in measured.first_obs.items()})
    summary['track'] = track
    # A valid full result is only committed after count/seed/metric validation.
    (a.output / 'summary.json').write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2), flush=True)

if __name__ == '__main__': main()
