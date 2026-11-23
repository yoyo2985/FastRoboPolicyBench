"""Evaluate STEP using the frozen evaluator; separate new output paths."""
import argparse
from contextlib import ExitStack
import json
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
    a = p.parse_args()
    if a.output.exists():
        raise FileExistsError(a.output)
    if min(a.episodes, a.rollout_batch) < 1:
        p.error('Positive episode and batch counts required')
    if a.functional_smoke and (a.episodes != 1 or a.rollout_batch != 1):
        p.error('Smoke checkpoint allowed only for one functional episode')
    torch.set_num_threads(4)
    device = torch.device(a.device)
    policy = load_step(a.teacher, a.student, a.upstream, device, a.steps, a.chunk, a.functional_smoke)
    a.output.mkdir(parents=True, exist_ok=False)
    a.task, a.method, a.checkpoint, a.inference_seed, a.batch10 = 'pusht', 'step', a.student, 42, False
    with ExitStack() as stack:
        envs = [make_env() for _ in range(a.rollout_batch)]
        for env in envs:
            stack.callback(env.close)
        evaluate(envs[0] if a.rollout_batch == 1 else envs, TimedPolicy(policy, device), a, device)
    path = a.output / 'summary.json'
    summary = json.loads(path.read_text())
    summary.update(scope='functional_smoke' if a.functional_smoke else 'development_evaluation',
                   execution=policy.execution, quality_claim=False)
    path.write_text(json.dumps(summary, indent=2))


if __name__ == '__main__':
    main()
