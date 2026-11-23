"""Evaluate STEP using the frozen evaluator; separate new output paths."""
import argparse
from contextlib import ExitStack
import json
import hashlib
import subprocess
from pathlib import Path
import torch
from reproductions.evaluation.pusht import evaluate, make_env, TimedPolicy
from reproductions.optimization.step_policy import load_step


def main():
    p = argparse.ArgumentParser(__doc__)
    for key in ('teacher', 'student', 'upstream', 'output'):
        p.add_argument('--' + key, type=Path, required=True)
    p.add_argument('--device', default='cuda')
    p.add_argument('--steps', type=int, choices=(2, 4), default=2)
    p.add_argument('--chunk', type=int, choices=(2, 4, 8), default=2)
    p.add_argument('--episodes', type=int, default=10)
    p.add_argument('--rollout-batch', type=int, default=10)
    p.add_argument('--seed-start', type=int, default=13000000, help='Development scenarios only')
    p.add_argument('--functional-smoke', action='store_true')
    p.add_argument('--direct', action='store_true')
    p.add_argument('--low-noise', action='store_true')
    a = p.parse_args()
    if a.output.exists():
        raise FileExistsError(a.output)
    if min(a.episodes, a.rollout_batch) < 1:
        p.error('Positive episode and batch counts required')
    if a.functional_smoke and (a.episodes != 1 or a.rollout_batch != 1):
        p.error('Smoke checkpoint allowed only for one functional episode')
    torch.set_num_threads(4)
    device = torch.device(a.device)
    policy = load_step(a.teacher, a.student, a.upstream, device, a.steps, a.chunk, a.functional_smoke, a.direct,a.low_noise)
    a.output.mkdir(parents=True, exist_ok=False)
    manifest = dict(status='RUNNING',
                    git_commit=subprocess.check_output(['git', 'rev-parse', 'HEAD'], text=True).strip(),
                    arguments={k: str(v) if isinstance(v, Path) else v for k, v in vars(a).items()},
                    execution=policy.execution,
                    scope='functional_smoke' if a.functional_smoke else 'development_evaluation')
    manifest['source_hashes'] = {str(path): hashlib.sha256(path.read_bytes()).hexdigest()
                               for path in (Path(__file__), Path('reproductions/optimization/step_policy.py'))}
    (a.output / 'launch.json').write_text(json.dumps(manifest, indent=2))
    a.task, a.method, a.checkpoint, a.inference_seed, a.batch10 = 'pusht', 'step', a.student, 42, False
    try:
        with ExitStack() as stack:
            envs = []
            for _ in range(a.rollout_batch):
                env = make_env()
                stack.callback(env.close)
                envs.append(env)
            evaluate(envs[0] if a.rollout_batch == 1 else envs, TimedPolicy(policy, device), a, device)
    except Exception as error:
        manifest.update(status='FAILED', error=repr(error))
        (a.output / 'launch.json').write_text(json.dumps(manifest, indent=2))
        raise
    path = a.output / 'summary.json'
    summary = json.loads(path.read_text())
    summary.update(scope='functional_smoke' if a.functional_smoke else 'development_evaluation',
                   execution=policy.execution, quality_claim=False)
    path.write_text(json.dumps(summary, indent=2))
    manifest['status'] = 'VERIFIED'
    (a.output / 'launch.json').write_text(json.dumps(manifest, indent=2))


if __name__ == '__main__':
    main()
