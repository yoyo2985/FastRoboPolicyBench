"""Frozen batch10 Push-T evaluator plus separate behavior-checked media capture."""
import argparse
import csv
import hashlib
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch

from reproductions.adapters.mip_policy import load_mip, sha256
from reproductions.evaluation.pusht import make_env, TimedPolicy, evaluate, seed_inference


class RecordedEnv:
    def __init__(self, env, video=None, cover=None):
        self.env, self.video, self.cover = env, video, cover
        self.states, self.actions, self.rewards, self.terminations = [], [], [], []
    def seed(self, seed):
        return self.env.seed(seed)
    def reset(self):
        obs = self.env.reset(); self.states.append(np.asarray(obs).copy())
        return obs
    def step(self, action):
        obs, reward, done, info = self.env.step(action)
        self.states.append(np.asarray(obs).copy()); self.actions.append(np.asarray(action).copy())
        self.rewards.append(reward); self.terminations.append(done)
        if self.video is not None:
            frame = self.env.render(mode='rgb_array')
            self.video.append_data(frame)
            if len(self.actions) == 1 and self.cover is not None:
                import imageio.v2 as imageio
                imageio.imwrite(self.cover, frame)
        return obs, reward, done, info
    def close(self):
        self.env.close()
        if self.video is not None:
            self.video.close()


def trace_digest(data):
    digest = hashlib.sha256()
    for key, value in sorted(data.items()):
        digest.update(key.encode()); digest.update(value.tobytes())
    return digest.hexdigest()


def audit_media(root):
    """Exact control behavior; explicitly report sub-picounit scoring roundoff."""
    root = Path(root)
    first = np.load(root/'statistics/trajectories.npz')
    second = np.load(root/'media/trajectories.npz')
    details = []
    for key in first.files:
        a, b = first[key], second[key]
        same_shape = a.shape == b.shape
        exact = same_shape and np.array_equal(a, b)
        difference = float(np.max(np.abs(a.astype(float)-b.astype(float)))) if same_shape and a.size else 0.
        # Control states/actions/done must match exactly. Only reward scoring
        # permits 1e-12 roundoff. This never changes the success criterion.
        accepted = exact or (same_shape and key.endswith('_rewards') and difference <= 1e-12)
        details.append(dict(key=key, exact=exact, max_abs_difference=difference, accepted=accepted))
    rows_a = json.loads((root/'statistics/episodes.json').read_text())
    rows_b = json.loads((root/'media/episodes.json').read_text())
    episode_match = len(rows_a) == len(rows_b) and all(
        x['seed']==y['seed'] and x['success']==y['success'] and x['steps']==y['steps']
        and abs(x['score']-y['score']) <= 1e-12 for x,y in zip(rows_a,rows_b))
    matching = set(first.files)==set(second.files) and all(x['accepted'] for x in details) and episode_match
    report = dict(status='VERIFIED' if matching else 'FAILED', behavior_equal=matching,
                  scope='exact states/actions/done; rewards and scores atol1e-12 rtol0; identical successes/steps',
                  bytewise_equal=all(x['exact'] for x in details), episode_outcomes_equal=episode_match,
                  fields=details, success_threshold_unchanged=True)
    (root/'media_parity_numerical.json').write_text(json.dumps(report, indent=2))
    if (root/'media_index.json').exists():
        media = json.loads((root/'media_index.json').read_text())
        for row in media:
            row['behavior_equal_to_statistics'] = matching
            row['verification'] = 'media_parity_numerical.json; original bytewise audit retained'
        (root/'media_index_verified.json').write_text(json.dumps(media, indent=2))
    return report


def main():
    p = argparse.ArgumentParser(__doc__)
    for key in ('checkpoint', 'upstream', 'output'):
        p.add_argument('--'+key, type=Path, required=True)
    p.add_argument('--chunk', type=int, choices=(2, 8), default=8)
    p.add_argument('--media', action='store_true')
    a = p.parse_args()
    a.output.mkdir(parents=True, exist_ok=False)
    torch.set_num_threads(4)
    device = torch.device('cuda')
    snapshots, summaries, media_index = [], [], []
    video_slots = {0, 1, 2}
    for phase in ('statistics', 'media') if a.media else ('statistics',):
        directory = a.output/phase; directory.mkdir()
        seed_inference(42)
        policy = load_mip(a.checkpoint, a.upstream, device, a.chunk)
        records = []
        original = policy.predict
        def predict(obs):
            actions = original(obs)
            # Capture only the already-computed arrays. No extra model/RNG calls.
            records.append(dict(observation=np.asarray(obs).copy(), plan=policy.last_plan.copy(),
                                actions=actions.copy(), stats=policy.get_stats()))
            return actions
        policy.predict = predict
        envs = []
        try:
            for slot in range(10):
                video = None
                cover = None
                if phase == 'media' and slot in video_slots:
                    import imageio.v2 as imageio
                    path = directory/f'seed_{13600000+slot}.mp4'
                    cover = directory/f'seed_{13600000+slot}_cover.png'
                    video = imageio.get_writer(path, format='FFMPEG', fps=10, codec='libx264')
                    media_index.append(dict(seed=13600000+slot, slot=slot, batch=10,
                                            chunk=a.chunk, nfe=2, fps=10, path=str(path), cover=str(cover),
                                            checkpoint_sha256=sha256(a.checkpoint), scope='development_batch10'))
                envs.append(RecordedEnv(make_env(), video, cover))
            args = SimpleNamespace(task='pusht', method='mip', checkpoint=a.checkpoint,
                                   inference_seed=42, seed_start=13600000, episodes=10,
                                   rollout_batch=10, batch10=False, output=directory)
            evaluate(envs, TimedPolicy(policy, device), args, device)
            data = {f'{slot}_{key}': np.asarray(getattr(env, key)) for slot,env in enumerate(envs)
                    for key in ('states', 'actions', 'rewards', 'terminations')}
            np.savez_compressed(directory/'trajectories.npz', **data)
            np.savez_compressed(directory/'decisions.npz',
                                observations=np.stack([x['observation'] for x in records]),
                                plans=np.stack([x['plan'] for x in records]),
                                actions=np.stack([x['actions'] for x in records]),
                                control_times=np.arange(len(records))*a.chunk,
                                episode_seeds=np.arange(13600000, 13600010))
            snapshots.append(trace_digest(data))
            summary = json.loads((directory/'summary.json').read_text())
            summary.update(online_teacher_calls=0, original_dp_unet_calls=0, nfe_per_decision=2,
                           encoder_forwards_per_decision=1, action_chunk=a.chunk,
                           scope='observed_development_only', video_enabled=phase=='media',
                           trace_sha256=snapshots[-1], checkpoint_step=torch.load(
                               a.checkpoint, map_location='cpu', weights_only=False)['step'])
            (directory/'summary.json').write_text(json.dumps(summary, indent=2))
            summaries.append(summary)
            if phase == 'statistics':
                rows = json.loads((directory/'episodes.json').read_text())
                # Select media only after all quality statistics are saved.
                # Preserve at least one success and one failure when present.
                selected = [next((i for i,r in enumerate(rows) if r['success']), None),
                            next((i for i,r in enumerate(rows) if not r['success']), None),
                            min(range(len(rows)), key=lambda i: rows[i]['score'])]
                video_slots = set(i for i in selected if i is not None)
                for i in range(10):
                    if len(video_slots) == 3:
                        break
                    video_slots.add(i)
        finally:
            for env in envs:
                env.close()
    if a.media:
        matching = snapshots[0] == snapshots[1]
        parity = dict(status='VERIFIED' if matching else 'FAILED',
                      scope='full batch10 state/action/reward/done exact byte equality; excludes timing',
                      statistics_trace_sha256=snapshots[0], media_trace_sha256=snapshots[1],
                      behavior_equal=matching)
        (a.output/'media_parity.json').write_text(json.dumps(parity, indent=2))
        for row in media_index:
            row['sha256'] = sha256(row['path'])
            row['behavior_equal_to_statistics'] = matching
        (a.output/'media_index.json').write_text(json.dumps(media_index, indent=2))
        numerical = audit_media(a.output)
        if not numerical['behavior_equal']:
            raise RuntimeError('Video changed control behavior; retain diagnostic as FAILED')
    print(json.dumps(summaries[0], indent=2))


if __name__ == '__main__':
    main()
