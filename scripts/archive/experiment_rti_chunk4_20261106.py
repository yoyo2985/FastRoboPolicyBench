"""Push-T state: RTI action chunk 4, three public checkpoints x fifty scenes.

Only execution horizon and the matching warm-start shift change. No training.
The official one-step shift is composed with an extra (chunk - 1) shift,
preserving the original sampler, including its RNG consumption.
"""
import argparse
import contextlib
import csv
from datetime import datetime, timezone
import gc
import hashlib
import io
import json
import os
from pathlib import Path
import random
import subprocess
import sys
import time
import types

import evaluate_paper_alignment as base
sys.path.insert(0, str(base.OFFICIAL))
import hydra
import numpy as np
from omegaconf import OmegaConf
import torch

ROOT = Path('/mnt/d/CPS-runtime/runs/rti_chunk4_pusht_state_20261106')
CHUNK8 = Path('/mnt/d/CPS-runtime/runs/rti_chunk8_pusht_state_20261106')
FROZEN = Path('/mnt/d/CPS-runtime/exports/RTI-DP_Reproduction_20261029_124703/02_RAW_RESULTS')
OmegaConf.register_new_resolver('eval', eval, replace=True)
torch.set_num_threads(4)


def dump(path, value):
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False))


def shifted_tail(guess, steps):
    return torch.cat([guess[:, steps:, :], guess[:, -1:, :].expand(-1, steps, -1)], dim=1)


def install_chunking(policy, chunk):
    assert policy.n_action_steps == 1
    assert policy.horizon == 16 and not policy.pred_action_steps_only
    sampler = policy.rti_sample
    policy.n_action_steps = chunk

    def aligned_sample(self, *args, **kwargs):
        if chunk > 1:
            self.guess = shifted_tail(self.guess, chunk - 1)
        return sampler(*args, **kwargs)

    policy.rti_sample = types.MethodType(aligned_sample, policy)
    # Check exact alignment, including final-action padding, not just output shape.
    probe = torch.arange(16 * 22).reshape(1, 16, 22)
    assert torch.equal(shifted_tail(shifted_tail(probe, chunk - 1), 1), shifted_tail(probe, chunk))


def manifest_job(index, method='rti_clip'):
    manifest = json.loads((base.ROOT / 'records/paper_alignment/manifest.json').read_text())
    job = next(j for j in manifest['jobs'] if j['id'] == f'pusht_state_{method}_train{index}')
    source = next(s for s in manifest['sources'] if s['id'] == job['source_id'])
    return job, source


def load(index, variant):
    method = 'dp' if variant == 'dp' else 'rti_clip'
    job, source = manifest_job(index, method)
    with contextlib.redirect_stdout(io.StringIO()):
        policy, cfg, _, _ = base.build_policy(job, source)
    baseline_dir = FROZEN / job['id']
    metadata = json.loads((baseline_dir / 'metadata.json').read_text())
    assert OmegaConf.to_container(cfg.policy, resolve=True) == metadata['policy']
    if variant.startswith('rti_chunk'):
        chunk = int(variant.removeprefix('rti_chunk'))
        assert chunk in [4, 8]
        install_chunking(policy, chunk)
        cfg.n_action_steps = chunk
        cfg.policy.n_action_steps = chunk
        cfg.task.env_runner.n_action_steps = chunk
    return policy, cfg, metadata, baseline_dir


def rollout(index):
    out = ROOT / f'train{index}'
    out.mkdir(parents=True, exist_ok=False)
    os.chdir(out)
    (out / 'experiment_source.py').write_bytes(Path(__file__).read_bytes())
    policy, cfg, old, baseline_dir = load(index, 'rti_chunk4')
    rcfg = OmegaConf.create(old['runner'])
    rcfg.n_action_steps = 4
    assert rcfg.n_test == rcfg.n_envs == 50 and rcfg.max_steps == 300
    assert rcfg.n_train == rcfg.n_train_vis == rcfg.n_test_vis == 0
    seed = old['inference_rng_seed']
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    dump(out / 'metadata.json', {
        'experiment': 'RTI chunk=4, warm-start shift=4',
        'task': 'pusht', 'observation': 'state', 'train_seed_index': index,
        'checkpoint': old['source']['checkpoint_target'],
        'checkpoint_sha256': old['checkpoint_sha256'], 'inference_rng_seed': seed,
        'runner': OmegaConf.to_container(rcfg, resolve=True),
        'policy': OmegaConf.to_container(cfg.policy, resolve=True),
        'baseline': str(baseline_dir), 'training': False,
        'changes': ['Execute 4 actions before receiving new observations.',
                    'Shift cached action/observation trajectory by 4; repeat final entry to fill tail.'],
        'unchanged': ['Public EMA weights', 'Initial full 100-step sample',
                      'Subsequent denoising timesteps [2,1,0]', 'Horizon 16',
                      'Observation history 2', 'Physics and reward', '150 frozen scene seeds'],
        'torch': torch.__version__, 'gpu': torch.cuda.get_device_name(),
        'started_utc': datetime.now(timezone.utc).isoformat(),
        'script_sha256': hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
    })
    measured = base.MeasuredPolicy(policy.cuda().eval(), True,
                                  cuda_graph_record=out / 'cuda_graph_parity.json')
    runner = hydra.utils.instantiate(rcfg, output_dir=str(out))
    start = time.perf_counter()
    try:
        with (out / 'upstream_stdout.log').open('w') as log, contextlib.redirect_stdout(log), torch.no_grad():
            logs = runner.run(measured)
            rewards = runner.env.call('get_attr', 'reward')
    finally:
        runner.env.close()
    elapsed = time.perf_counter() - start
    logs = {k: float(v) if isinstance(v, np.generic) else v for k, v in logs.items()}
    scores = {int(k.rsplit('_', 1)[1]): float(v) for k, v in logs.items() if k.startswith('test/sim_max_reward_')}
    expected = list(range(rcfg.test_start_seed, rcfg.test_start_seed + 50))
    assert sorted(scores) == expected and len(rewards) == 50
    assert np.isclose(np.mean(list(scores.values())), logs['test/mean_score'])
    assert measured.calls[0]['nfe'] == 100 and measured.calls[0]['initial']
    assert all(c['nfe'] == 3 and not c['initial'] for c in measured.calls[1:])
    assert all(c['action_steps'] == 4 and c['batch'] == 50 for c in measured.calls)
    with np.load(baseline_dir / 'first_observation.npz') as cached:
        for k in cached.files:
            assert np.array_equal(cached[k], measured.first_obs[k].cpu().numpy()), k
    details = []
    for scene, history in zip(expected, rewards):
        assert 0 < len(history) <= 300 and float(max(history)) == scores[scene]
        success_indices = np.flatnonzero(np.asarray(history) >= 1.0)
        details.append({'seed': scene, 'score': scores[scene], 'success': bool(len(success_indices)),
                        'steps': len(history), 'first_success_step': int(success_indices[0] + 1) if len(success_indices) else None,
                        'reward_history': list(map(float, history))})
    dump(out / 'episode_details.json', details)
    dump(out / 'eval_log.json', logs)
    dump(out / 'calls.json', measured.calls)
    result = {'variant': 'rti_chunk4', 'train_seed_index': index, 'n': 50,
              'mean_score': float(np.mean(list(scores.values()))),
              'successes': sum(r['success'] for r in details),
              'success_rate': float(np.mean([r['success'] for r in details])),
              'wall_seconds_batch50': elapsed, 'prediction_calls_batch50': len(measured.calls),
              'denoiser_forward_calls_batch50': sum(c['nfe'] for c in measured.calls),
              'same_initial_observation_as_baseline': True, 'complete': True}
    dump(out / 'summary.json', result)
    print(json.dumps(result), flush=True)


def timing(index):
    out = ROOT / f'timing_train{index}'
    out.mkdir(parents=True, exist_ok=False)
    os.chdir(out)
    with np.load(FROZEN / f'pusht_state_dp_train{index}' / 'first_observation.npz') as cached:
        obs = {k: torch.from_numpy(cached[k]).cuda() for k in cached.files}
    policies = {}
    for name in ['dp', 'rti_clip', 'rti_chunk4', 'rti_chunk8']:
        p, _, _, _ = load(index, name)
        policies[name] = base.MeasuredPolicy(p.cuda().eval(), name != 'dp')
        del p
        gc.collect()
    from dp_rollout_execution import verify_and_remove_profiler
    dump(out / 'dp_sampler_parity.json', verify_and_remove_profiler(policies['dp'].policy, obs))
    order = list(policies)
    initial = {}
    with torch.no_grad():
        for name, p in policies.items():
            torch.manual_seed(42 + index)
            p.reset(); p.predict_action(obs)
            initial[name] = p.calls[-1]
        for _ in range(2):
            for name, p in policies.items():
                for _ in range(8 // policies[name].policy.n_action_steps): p.predict_action(obs)
        for p in policies.values(): p.calls = []
        for cycle in range(8):
            sequence = order[cycle % len(order):] + order[:cycle % len(order)]
            for name in sequence:
                for _ in range(8 // policies[name].policy.n_action_steps):
                    policies[name].predict_action(obs)
                    policies[name].calls[-1]['cycle'] = cycle
    rows = []
    for name, p in policies.items():
        total_actions = sum(c['action_steps'] for c in p.calls)
        assert total_actions == 64
        rows.append({'variant': name, 'prediction_ms': float(np.mean([c['ms'] for c in p.calls])),
                     'amortized_ms_per_action': sum(c['ms'] for c in p.calls) / total_actions,
                     'nfe_per_action': sum(c['nfe'] for c in p.calls) / total_actions,
                     'initial_full_prediction': initial[name], 'calls': p.calls})
    dump(out / 'timing.json', {'train_seed_index': index, 'batch_size': 1,
                              'protocol': 'FP32 eager inference, CUDA synchronized, fixed actual starting observation, two warmup cycles, eight rotating measured cycles each covering eight actions. Initialization separately recorded. Excludes physics and rendering; amortized cost is not observation-to-action latency.',
                              'gpu': torch.cuda.get_device_name(), 'results': rows})
    print(json.dumps({r['variant']: [r['prediction_ms'], r['amortized_ms_per_action']] for r in rows}), flush=True)


def aggregate():
    checkpoint_rows = []; episode_rows = []
    for index in range(3):
        for variant in ['dp', 'rti_clip', 'rti_chunk4', 'rti_chunk8']:
            if variant == 'rti_chunk4':
                d = ROOT / f'train{index}'
            elif variant == 'rti_chunk8':
                d = CHUNK8 / f'train{index}'
            else:
                d = FROZEN / f'pusht_state_{variant}_train{index}'
            log = json.loads((d / 'eval_log.json').read_text())
            scores = {int(k.rsplit('_', 1)[1]): v for k, v in log.items() if k.startswith('test/sim_max_reward_')}
            assert len(scores) == 50
            checkpoint_rows.append({'variant': variant, 'train_seed_index': index, 'episodes': 50,
                                    'mean_score': float(np.mean(list(scores.values()))),
                                    'successes': sum(v >= 1.0 for v in scores.values()),
                                    'success_rate': float(np.mean([v >= 1.0 for v in scores.values()]))})
            episode_rows.extend({'variant': variant, 'train_seed_index': index, 'seed': k, 'score': v, 'success': v >= 1.0} for k, v in sorted(scores.items()))
    rows = []
    for name in ['dp', 'rti_clip', 'rti_chunk4', 'rti_chunk8']:
        ck = [r for r in checkpoint_rows if r['variant'] == name]
        tt = []
        for index in range(3):
            t = json.loads((ROOT / f'timing_train{index}/timing.json').read_text())
            tt.append(next(r for r in t['results'] if r['variant'] == name))
        rows.append({'variant': name, 'action_chunk': {'dp': 8, 'rti_clip': 1, 'rti_chunk4': 4, 'rti_chunk8': 8}[name],
                     'n': 150, 'mean_score': float(np.mean([r['mean_score'] for r in ck])),
                     'score_std_across_3_weights': float(np.std([r['mean_score'] for r in ck], ddof=1)),
                     'successes': sum(r['successes'] for r in ck),
                     'success_rate': sum(r['successes'] for r in ck) / 150,
                     'prediction_ms': float(np.mean([r['prediction_ms'] for r in tt])),
                     'amortized_ms_per_action': float(np.mean([r['amortized_ms_per_action'] for r in tt])),
                     'nfe_per_action': tt[0]['nfe_per_action']})
    paired = {}
    for baseline in ['dp', 'rti_clip', 'rti_chunk8']:
        ref = {(r['train_seed_index'], r['seed']): r for r in episode_rows if r['variant'] == baseline}
        candidate = {(r['train_seed_index'], r['seed']): r for r in episode_rows if r['variant'] == 'rti_chunk4'}
        assert ref.keys() == candidate.keys() and len(ref) == 150
        paired[baseline] = {'new_successes': sum(candidate[k]['success'] and not ref[k]['success'] for k in ref),
                            'lost_successes': sum(ref[k]['success'] and not candidate[k]['success'] for k in ref)}
    result = {'task': 'pusht', 'observation': 'state', 'rows': rows, 'by_checkpoint': checkpoint_rows,
              'paired_success_changes': paired,
              'metric': 'Paper metric: mean maximum normalized overlap reward. Additional binary success: maximum reward >=1 (95% target coverage).',
              'baseline_source': str(FROZEN), 'chunk8_source': str(CHUNK8),
              'timing_all_four_methods_remeasured_in_this_run': True,
              'new_rollouts': 150, 'no_training': True,
              'completed_utc': datetime.now(timezone.utc).isoformat()}
    dump(ROOT / 'comparison.json', result)
    for name, records in [('comparison.csv', rows), ('checkpoint_results.csv', checkpoint_rows), ('all_episodes.csv', episode_rows)]:
        with (ROOT / name).open('w', newline='', encoding='utf-8-sig') as f:
            writer = csv.DictWriter(f, fieldnames=list(records[0])); writer.writeheader(); writer.writerows(records)
    print(json.dumps(result, indent=2), flush=True)


def main():
    p = argparse.ArgumentParser()
    p.add_argument('mode', choices=['all', 'rollout', 'timing', 'aggregate'])
    p.add_argument('--index', type=int, choices=[0, 1, 2])
    a = p.parse_args()
    if a.mode == 'all':
        ROOT.mkdir(parents=True, exist_ok=False)
        dump(ROOT / 'protocol.json', {'task': 'pusht_state', 'candidate': 'RTI clip chunk4 shift4',
             'checkpoint_indices': [0, 1, 2], 'episodes_per_checkpoint': 50,
             'baselines': ['DP-100 chunk8', 'RTI clip chunk1', 'RTI clip chunk8 shift8'],
             'reuse_baseline_episodes': True, 'new_training': False,
             'no_selection_after_results': True,
             'scene_seed_ranges': [[4300000,4300049], [4400000,4400049], [4500000,4500049]]})
        for mode in ['rollout', 'timing']:
            for index in range(3):
                print(f'START {mode} train{index}', flush=True)
                subprocess.run([sys.executable, str(Path(__file__).resolve()), mode, '--index', str(index)], check=True)
        aggregate()
    elif a.mode == 'rollout': rollout(a.index)
    elif a.mode == 'timing': timing(a.index)
    else: aggregate()


if __name__ == '__main__': main()
